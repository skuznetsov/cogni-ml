// Matrix-local FP16 scale/minimum pairs, followed by one selector byte per
// 32 values and then packed pairs of 32-value groups. The physical shape is
// [12288, 3072], with 12 blocks of 256 values per output row.
//
// q4k_dot_packed and FOR_UNROLL come from shared/gemm_q4k.metal. Four octets
// visit four blocks per wave. Each SIMD group computes two output rows.
// Keep the reduction identical for single-token, prefill and verifier calls.
kernel void dory2_lut8_up_relu2(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    constexpr uint blocks_per_row = 12u;
    constexpr uint block_count = 12288u * blocks_per_row;
    const uint first_row = (group.y * 2u + uint(simd)) * 2u;
    const uint ix = uint(lane) / 8u;
    const uint iq = (uint(lane) % 8u) / 4u;
    const uint ir = uint(lane) % 4u;
    device const float* y4 = input + ulong(group.x) * 3072u + ix * 256u + 64u * iq + 8u * ir;
    device const half2* table = reinterpret_cast<device const half2*>(weights);
    device const uchar* selectors = weights + 1024u;
    device const uchar* codes = selectors + block_count * 8u;
    float yl[16], yh[16];
    float sums[2] = {0.f, 0.f};
    for (uint wave = 0u; wave < 3u; ++wave) {
        float4 sumy = float4(0.f);
        FOR_UNROLL for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }
        for (short row = 0; row < 2; ++row) {
            const uint block = (first_row + uint(row)) * blocks_per_row + wave * 4u + ix;
            device const uchar* meta = selectors + block * 8u;
            const uchar2 lo = *reinterpret_cast<device const uchar2*>(meta + 2u * iq);
            const uchar2 hi = *reinterpret_cast<device const uchar2*>(meta + 4u + 2u * iq);
            const float2 a = float2(table[lo.x]), b = float2(table[lo.y]);
            const float2 c = float2(table[hi.x]), d = float2(table[hi.y]);
            device const uchar* qcodes = codes + block * 128u;
            const uint2 q1 = *reinterpret_cast<device const uint2*>(qcodes + (uint(lane) % 8u) * 8u);
            const uint2 q2 = *reinterpret_cast<device const uint2*>(qcodes + 64u + (uint(lane) % 8u) * 8u);
            const float4 acc1 = q4k_dot_packed(q1, yl);
            const float4 acc2 = q4k_dot_packed(q2, yh);
            sums[row] += (acc1[0] + acc1[1] * (1.f/256.f)) * a.x +
                         (acc1[2] + acc1[3] * (1.f/256.f)) * b.x * (1.f/16.f) +
                         (acc2[0] + acc2[1] * (1.f/256.f)) * c.x +
                         (acc2[2] + acc2[3] * (1.f/256.f)) * d.x * (1.f/16.f) -
                         dot(sumy, float4(a.y, b.y, c.y, d.y));
        }
        y4 += 1024u;
    }
    for (short row = 0; row < 2; ++row) {
        const float sum = simd_sum(sums[row]);
        if (lane == 0u) {
            const float v = max(sum, 0.f);
            output[ulong(group.x) * 12288u + first_row + uint(row)] = v * v;
        }
    }
}
