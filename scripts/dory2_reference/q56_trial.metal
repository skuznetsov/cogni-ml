// Dory2 FFN down: four 256-value blocks per SIMD iteration, eight lanes per block.
// The Q5 and Q6 streams are individually row-major. The trailing byte table
// gives the original column block for each stream entry in each row.
#include <metal_stdlib>
using namespace metal;

static inline float dory2_q56_q5(device const uchar* b, device const float* x, uint sub) {
    const uint iq = sub / 4u;
    const uint ir = sub % 4u;
    const uint l0 = 8u * ir;
    const uint qoff = 32u * iq + l0;
    const uint yoff = 64u * iq + l0;
    const uchar hm1 = uchar(1u << (2u * iq));
    const uchar hm2 = uchar(hm1 << 1u);
    const uchar hm3 = uchar(hm1 << 4u);
    const uchar hm4 = uchar(hm2 << 4u);

    // Each lane owns eight consecutive values from each of four 32-value
    // groups. The gather base and all offsets preserve float4 alignment.
    device const float4* y = reinterpret_cast<device const float4*>(x + yoff);
    const float4 v[8] = {y[0], y[1], y[8], y[9], y[32], y[33], y[40], y[41]};
    float4 sumy = {0.f, 0.f, 0.f, 0.f};
    float4 acc1 = {0.f, 0.f, 0.f, 0.f};
    float4 acc2 = {0.f, 0.f, 0.f, 0.f};

    // These three packed loads are 8-byte aligned in a 176-byte Q5 block.
    const uint2 high_bits = *reinterpret_cast<device const uint2*>(b + 16u + l0);
    const uint2 low0_bits = *reinterpret_cast<device const uint2*>(b + 48u + qoff);
    const uint2 low1_bits = *reinterpret_cast<device const uint2*>(b + 112u + qoff);
    #pragma clang loop unroll(full)
    for (uint l = 0u; l < 8u; ++l) {
        const uint shift = (l & 3u) * 8u;
        const uint h = high_bits[l >> 2u] >> shift;
        const uint lo = low0_bits[l >> 2u] >> shift;
        const uint hi = low1_bits[l >> 2u] >> shift;
        const uint vi = l >> 2u;
        const uint vi2 = l & 3u;
        const float y0 = v[vi][vi2];
        const float y1 = v[2u + vi][vi2];
        const float y2 = v[4u + vi][vi2];
        const float y3 = v[6u + vi][vi2];
        sumy[0] += y0; sumy[1] += y1; sumy[2] += y2; sumy[3] += y3;
        acc1[0] += y0 * float(lo & 0x0fu);
        acc1[1] += y1 * float(lo & 0xf0u);
        acc1[2] += y2 * float(hi & 0x0fu);
        acc1[3] += y3 * float(hi & 0xf0u);
        acc2[0] += (h & hm1) ? y0 : 0.f;
        acc2[1] += (h & hm2) ? y1 : 0.f;
        acc2[2] += (h & hm3) ? y2 : 0.f;
        acc2[3] += (h & hm4) ? y3 : 0.f;
    }

    // GGML stores the eight 6-bit scales and minima in twelve bytes.
    device const ushort* a = reinterpret_cast<device const ushort*>(b + 4u) + iq;
    ushort sc16[4];
    thread const uchar* sc = reinterpret_cast<thread const uchar*>(sc16);
    sc16[0] = a[0] & 0x3f3fu;
    sc16[1] = a[2] & 0x3f3fu;
    sc16[2] = (a[4] & 0x0f0fu) | ((a[0] & 0xc0c0u) >> 2u);
    sc16[3] = ((a[4] >> 4u) & 0x0f0fu) | ((a[2] & 0xc0c0u) >> 2u);
    device const half* d = reinterpret_cast<device const half*>(b);
    return float(d[0]) * (sc[0] * (acc1[0] + 16.f * acc2[0]) +
                          sc[1] * (acc1[1] / 16.f + 16.f * acc2[1]) +
                          sc[4] * (acc1[2] + 16.f * acc2[2]) +
                          sc[5] * (acc1[3] / 16.f + 16.f * acc2[3])) -
           float(d[1]) * (sumy[0] * sc[2] + sumy[1] * sc[3] +
                          sumy[2] * sc[6] + sumy[3] * sc[7]);
}

static inline float dory2_q56_q6(device const uchar* b, device const float* x, uint sub) {
    const uint ip = sub / 4u;
    const uint l0 = 8u * (sub % 4u);
    const uint yoff = 128u * ip + l0;
    const uint loff = 64u * ip + l0;
    const uint hoff = 32u * ip + l0;
    const uint is = 8u * ip + l0 / 16u;
    device const float4* y = reinterpret_cast<device const float4*>(x + yoff);
    const float4 v[8] = {y[0], y[1], y[8], y[9], y[16], y[17], y[24], y[25]};

    // A 210-byte Q6 block is halfword aligned. packed_ushort4 preserves
    // that alignment while loading eight bytes for each lane.
    const uint2 q1 = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(b + loff)));
    const uint2 q2 = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(b + loff + 32u)));
    const uint2 qh = as_type<uint2>(ushort4(*reinterpret_cast<device const packed_ushort4*>(b + 128u + hoff)));
    const ushort4 scword = ushort4(*reinterpret_cast<device const packed_ushort4*>(b + 192u + 8u * ip));
    const uint shift_sc = (l0 / 16u) * 8u;
    const float4 sc = {float(char(scword[0] >> shift_sc)),
                       float(char(scword[1] >> shift_sc)),
                       float(char(scword[2] >> shift_sc)),
                       float(char(scword[3] >> shift_sc))};
    float4 sums = {0.f, 0.f, 0.f, 0.f};
    #pragma clang loop unroll(full)
    for (uint l = 0u; l < 8u; ++l) {
        const uint shift = (l & 3u) * 8u;
        const uint lo0 = q1[l >> 2u] >> shift;
        const uint lo1 = q2[l >> 2u] >> shift;
        const uint h = qh[l >> 2u] >> shift;
        const uint vi = l >> 2u;
        const uint vi2 = l & 3u;
        sums[0] += v[vi][vi2] * float(int((lo0 & 15u) | ((h & 3u) << 4u)) - 32);
        sums[1] += v[2u + vi][vi2] * float(int((lo1 & 15u) | ((h & 12u) << 2u)) - 32);
        sums[2] += v[4u + vi][vi2] * float(int(((lo0 >> 4u) & 15u) | (h & 48u)) - 32);
        sums[3] += v[6u + vi][vi2] * float(int(((lo1 >> 4u) & 15u) | ((h & 192u) >> 2u)) - 32);
    }
    device const half* d = reinterpret_cast<device const half*>(b + 208u);
    return float(*d) * (sums[0] * sc[0] + sums[1] * sc[1] +
                        sums[2] * sc[2] + sums[3] * sc[3]);
}

static inline float dory2_q56_lane(device const uchar* w, device const float* x,
                                   uint row, uint n5, uint lane) {
    const uint n6 = 48u - n5;
    const uint sub = lane & 7u;
    const uint block_in_wave = lane >> 3u;
    device const uchar* q5 = w + row * n5 * 176u;
    device const uchar* q6 = w + 3072u * n5 * 176u + row * n6 * 210u;
    device const uchar* ids = w + 3072u * (n5 * 176u + n6 * 210u) + row * 48u;
    float sum = 0.f;
    // n5 and n6 are multiples of four. Both loops are SIMD-uniform.
    for (uint wave = 0u; wave < n5; wave += 4u) {
        const uint i = wave + block_in_wave;
        sum += dory2_q56_q5(q5 + i * 176u, x + uint(ids[i]) * 256u, sub);
    }
    for (uint wave = 0u; wave < n6; wave += 4u) {
        const uint i = wave + block_in_wave;
        sum += dory2_q56_q6(q6 + i * 210u, x + uint(ids[n5 + i]) * 256u, sub);
    }
    return sum;
}

// Dispatch 1536 threadgroups of 64 threads. Each of the two SIMD groups
// produces one row. Buffer 3 is a matrix-wide n5 in {0, 4, ..., 48}.
kernel void dory2_q56_down(
    device const uchar* w [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n5 [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 2u + uint(simd);
    if (row >= 3072u || n5 > 48u || (n5 & 3u) != 0u) return;
    const float total = simd_sum(dory2_q56_lane(w, x, row, n5, uint(lane)));
    if (lane == 0u) out[row] = total;
}
