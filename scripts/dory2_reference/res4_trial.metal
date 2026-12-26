// RES4 has seven FP16 vectors followed by low/high nibbles. Code zero is
// identity, 1..7 are positive vectors, 8..14 negative, and 15 is reserved.
kernel void res4_prepare(
    device const float4* x [[buffer(1)]],
    device const half4* vectors [[buffer(6)]],
    device float* table [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
    const uint g = tid / 8u, r = tid % 8u;
    if (r == 7u) {
        table[g * 16u] = table[g * 16u + 15u] = 0.0f;
        return;
    }
    float result = 0.f;
    FOR_UNROLL for (int i=0; i<4; ++i)
        result += dot(x[g*4u+i], float4(vectors[r*4u+i]));
    table[g*16u + 1u + r] = result;
    table[g*16u + 8u + r] = -result;
}

// The native portion follows dory2_q4_fixed<false,12288> in
// gdp_q4_decode.metal, including its packed multiply and SIMD reduction.
static inline void res4_rows(device const uchar* weights, device const float* x,
                             device float* out, device const uchar* blob,
                             device const float* table, uint group, ushort lane, ushort simd) {
    constexpr uint Width = 12288u;
    constexpr uint row_bytes = (Width / 256u) * 144u;
    const uint first_row = (group * 2u + uint(simd)) * 2u;
    const uint ix = uint(lane) / 8u;
    const uint iq = (uint(lane) % 8u) / 4u;
    const uint ir = uint(lane) % 4u;
    device const float* y4 = x + ix * 256u + 64u * iq + 8u * ir;
    float yl[16], yh[16];
    float sumf[2] = {0.f, 0.f};
    float sumr[2] = {0.f, 0.f};
    for (uint wave = 0u; wave < Width / 1024u; ++wave) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        FOR_UNROLL for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }
        for (short row = 0; row < 2; ++row) {
            device const uchar* p = weights + (first_row + uint(row)) * row_bytes
                                    + (wave * 4u + ix) * 144u;
            const uint4 header = *reinterpret_cast<device const uint4*>(p);
            const half2 dh = as_type<half2>(header.x);
            const uint shift = 16u * iq;
            const ushort a = ushort(header.y >> shift);
            const ushort b = ushort(header.z >> shift);
            const ushort c = ushort(header.w >> shift);
            const ushort kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
            ushort sc16[4];
            thread const uchar* sc8 = (thread const uchar*)sc16;
            sc16[0] = a & kmask1;
            sc16[1] = b & kmask1;
            sc16[2] = (c & kmask2) | ((a & kmask3) >> 2);
            sc16[3] = ((c >> 4) & kmask2) | ((b & kmask3) >> 2);
            const uint2 q1 = *reinterpret_cast<device const uint2*>(p + 16u + (uint(lane) % 8u) * 8u);
            const uint2 q2 = *reinterpret_cast<device const uint2*>(p + 80u + (uint(lane) % 8u) * 8u);
            const float4 acc1 = q4k_dot_packed(q1, yl);
            const float4 acc2 = q4k_dot_packed(q2, yh);
            sumf[row] += dh[0] * ((acc1[0] + (1.f/256.f) * acc1[1]) * sc8[0] +
                                  (acc1[2] + (1.f/256.f) * acc1[3]) * sc8[1] * (1.f/16.f) +
                                  (acc2[0] + (1.f/256.f) * acc2[1]) * sc8[4] +
                                  (acc2[2] + (1.f/256.f) * acc2[3]) * sc8[5] * (1.f/16.f)) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                  sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            // One complete 32-value scale group per lane. Reuse the
            // two dots across every output row for this input.
            const uint sub = (ir & 1u) + (ir >> 1u) * 4u;
            const uint pair = wave * 32u + ix * 8u + iq * 2u + sub;
            const uint packed = blob[224u + (first_row + uint(row))*384u + pair];
            device const float* t = table + pair * 32u;
            const float delta = t[packed & 15u] + t[16u + (packed >> 4u)];
            sumr[row] += float(dh[0]) * float(sc8[sub]) * delta;
        }
        y4 += 1024u;
    }
    for (short row = 0; row < 2; ++row) {
        const float sum = simd_sum(sumf[row] + sumr[row]);
        if (lane == 0u) out[first_row + uint(row)] = sum;
    }
}
// Buffer 6 contains the RES4 blob in lut8_res4.py's packed format.
kernel void res4_corrected(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    device const uchar* blob [[buffer(6)]],
    device const float* table [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    if (in_dim != 12288u || out_dim != 3072u || batch != 1u) return;
    res4_rows(weights, x, out, blob, table, group.y, lane, simd);
}
