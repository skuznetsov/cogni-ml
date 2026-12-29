// One full-vocabulary, 3072-wide packed Q6_K projection. Each SIMD
// shares four float4 activation loads across its output rows. Maintain
// the native lane order, accumulation order and final simd_sum.
static inline float4 dory2_q6_head_dot4(
    uint a, uint b, uint h, float4 y0, float4 y1, float4 y2, float4 y3)
{
    const char4 q0 = q56k_center4((a & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4u));
    const char4 q1 = q56k_center4((b & 0x0f0f0f0fu) | ((h & 0x0c0c0c0cu) << 2u));
    const char4 q2 = q56k_center4(((a >> 4u) & 0x0f0f0f0fu) | (h & 0x30303030u));
    const char4 q3 = q56k_center4(((b >> 4u) & 0x0f0f0f0fu) | ((h & 0xc0c0c0c0u) >> 2u));
    float4 sums = 0.f;
    FOR_UNROLL for (short l = 0; l < 4; ++l) {
        sums[0] += y0[l] * float(q0[l]);
        sums[1] += y1[l] * float(q1[l]);
        sums[2] += y2[l] * float(q2[l]);
        sums[3] += y3[l] * float(q3[l]);
    }
    return sums;
}

kernel void dory2_q6_head(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const float*   x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const uint first_row = (tgpig.x * 2u + uint(sgitg)) * uint(DORY2_Q6_HEAD_ROWS);
    if (in_dim != 3072u || out_dim != 131072u || batch != 1u || first_row >= out_dim) return;

    const ushort tid = tiisg >> 1u;
    const ushort ix  = tiisg & 1u;
    const ushort ip  = tid >> 3u;
    const ushort il  = tid & 7u;
    const ushort l0  = il << 2u;

    const uint y_offset   = 128u * uint(ip) + uint(l0);
    const uint q_offset_l =  64u * uint(ip) + uint(l0);
    const uint q_offset_h =  32u * uint(ip) + uint(l0);
    const ushort sc_shift = (l0 >> 4u) << 3u;

    device const uint8_t* base = w_raw + first_row * 2520u + uint(ix) * 210u;
    float sumf[DORY2_Q6_HEAD_ROWS] = {0.f};

    for (uint step = 0u; step < 6u; ++step) {
        const uint i = uint(ix) + 2u * step;
        device const float4* yv = reinterpret_cast<device const float4*>(x + i * 256u + y_offset);
        const float4 y0 = yv[0];
        const float4 y1 = yv[8];
        const float4 y2 = yv[16];
        const float4 y3 = yv[24];

        FOR_UNROLL for (short row = 0; row < DORY2_Q6_HEAD_ROWS; ++row) {
            device const block_q6_K_56* blk =
                reinterpret_cast<device const block_q6_K_56*>(base + step * 420u + uint(row) * 2520u);
            device const uint8_t* q1 = blk->ql + q_offset_l;
            const uint a = q56k_fast_load4(q1);
            const uint b = q56k_fast_load4(q1 + 32u);
            const uint h = q56k_fast_load4(blk->qh + q_offset_h);
            const ushort4 words = ushort4(*reinterpret_cast<device const packed_ushort4*>(blk->scales + 8u * uint(ip)));
            const char4 sc = as_type<char4>(uchar4(words >> ushort4(sc_shift)));
            const half d = blk->d;
            const float4 sums = dory2_q6_head_dot4(a, b, h, y0, y1, y2, y3);
            sumf[row] += d * (sums[0] * sc[0] + sums[1] * sc[1] +
                              sums[2] * sc[2] + sums[3] * sc[3]);
        }
    }

    FOR_UNROLL for (short row = 0; row < DORY2_Q6_HEAD_ROWS; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            output[first_row + uint(row)] = tot;
        }
    }
}
