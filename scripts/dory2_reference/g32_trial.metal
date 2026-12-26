// Dory2 FFN up with inline native Q4_K and group-wise Gaussian P4.
// Each row contains twelve 144-byte blocks. The first halfword's sign bit
// enables the per-group tag. In a tagged block, scale codes below eight
// select Gaussian P4 with scale d * (64 * scale_code + min_code).
#include <metal_stdlib>
using namespace metal;

// These are the positive Gaussian centroids in the codec's code order.
// Codes 8..15 are the sign-reflected reverse of codes 0..7.
constant uint dory2_g32_centroid_bits[8] = {
    0x3da18fb8u, 0x3e747262u, 0x3ecf6ceau, 0x3f158a3au,
    0x3f491a06u, 0x3f8408fbu, 0x3fb45dcfu, 0x4007469au
};

// Decode FP16 bits in integer arithmetic so subnormal headers survive
// devices or compiler modes that flush half arithmetic to zero.
static inline float dory2_g32_half(ushort bits) {
    const uint raw = uint(bits);
    const uint sign = (raw & 0x8000u) << 16u;
    const uint exponent = (raw >> 10u) & 31u;
    const uint mantissa = raw & 1023u;
    if (exponent == 0u) {
        if (mantissa == 0u) return as_type<float>(sign);
        const uint highest = 31u - clz(mantissa);
        return as_type<float>(sign | ((103u + highest) << 23u) |
                              ((mantissa - (1u << highest)) << (23u - highest)));
    }
    if (exponent == 31u)
        return as_type<float>(sign | 0x7f800000u | (mantissa << 13u));
    return as_type<float>(sign | ((exponent + 112u) << 23u) | (mantissa << 13u));
}

static inline float dory2_g32_centroid(uint code) {
    const uint index = (code & 8u) ? (15u - code) : code;
    return as_type<float>(dory2_g32_centroid_bits[index] | ((code & 8u) << 28u));
}

// Packed native Q4_K dot. Each word holds four packed bytes. The masks
// retain the high-nibble shifts, which the caller compensates after the dot.
static inline float4 dory2_g32_q4_dot(uint2 bits, thread const float* y) {
    const ushort4 a = as_type<ushort4>(bits & 0x000f000fu);
    const ushort4 b = as_type<ushort4>(bits & 0x0f000f00u);
    const ushort4 c = as_type<ushort4>(bits & 0x00f000f0u);
    const ushort4 d = as_type<ushort4>(bits & 0xf000f000u);
    float4 acc = float4(0.f);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        acc[0] += y[2u*i] * float(a[i]);
        acc[1] += y[2u*i + 1u] * float(b[i]);
        acc[2] += y[2u*i + 8u] * float(c[i]);
        acc[3] += y[2u*i + 9u] * float(d[i]);
    }
    return acc;
}

static inline float4 dory2_g32_four_centroids(uchar4 codes) {
    return float4(dory2_g32_centroid(uint(codes[0])),
                  dory2_g32_centroid(uint(codes[1])),
                  dory2_g32_centroid(uint(codes[2])),
                  dory2_g32_centroid(uint(codes[3])));
}

// Eight consecutive values of a 32-value group. A group may use the
// Gaussian codebook only when the block is tagged and its scale code is < 8.
static inline float dory2_g32_group_dot(uint2 bits, uint shift, thread const float* y,
                                       uint sc, uint mn, bool tagged, float d, float dm) {
    const uchar4 a = as_type<uchar4>((bits[0] >> shift) & 0x0f0f0f0fu);
    const uchar4 b = as_type<uchar4>((bits[1] >> shift) & 0x0f0f0f0fu);
    const float4 x0 = float4(y[0], y[1], y[2], y[3]);
    const float4 x1 = float4(y[4], y[5], y[6], y[7]);
    if (tagged && sc < 8u) {
        const float scale = d * float(64u * sc + mn);
        return scale * (dot(dory2_g32_four_centroids(a), x0) +
                        dot(dory2_g32_four_centroids(b), x1));
    }
    const float qdot = dot(float4(a), x0) + dot(float4(b), x1);
    const float xsum = dot(float4(1.f), x0) + dot(float4(1.f), x1);
    return (d * float(sc)) * qdot - (dm * float(mn)) * xsum;
}

// One SIMD group covers one row. Four octets process four blocks per wave;
// the input and packed byte loads are aligned to 8 and 16 bytes respectively.
static inline float dory2_g32_lane(device const uchar* row,
                                    device const float* x, uint lane) {
    const uint ix = lane / 8u;
    const uint iq = (lane & 7u) / 4u;
    const uint ir = lane & 3u;
    float sum = 0.f;
    #pragma clang loop unroll(disable)
    for (uint wave = 0u; wave < 3u; ++wave) {
        device const float* y = x + wave * 1024u + ix * 256u + 64u * iq + 8u * ir;
        float yl[16], yh[16];
        float4 sumy = float4(0.f);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            yl[i] = y[i];             sumy[0] += yl[i];
            yl[i + 8u] = y[i + 32u]; sumy[1] += yl[i + 8u];
            yh[i] = y[i + 128u];      sumy[2] += yh[i];
            yh[i + 8u] = y[i + 160u]; sumy[3] += yh[i + 8u];
        }
        device const uchar* block = row + (wave * 4u + ix) * 144u;
        const uint4 header = *reinterpret_cast<device const uint4*>(block);
        const bool tagged = (header.x & 0x8000u) != 0u;
        const float d = dory2_g32_half(ushort(header.x & 0x7fffu));
        const float dm = dory2_g32_half(ushort(header.x >> 16u));
        const uint shift = 16u * iq;
        const ushort a = ushort(header.y >> shift);
        const ushort b = ushort(header.z >> shift);
        const ushort c = ushort(header.w >> shift);
        ushort sc16[4];
        thread const uchar* sc = reinterpret_cast<thread const uchar*>(sc16);
        sc16[0] = a & 0x3f3fu;
        sc16[1] = b & 0x3f3fu;
        sc16[2] = (c & 0x0f0fu) | ((a & 0xc0c0u) >> 2u);
        sc16[3] = ((c >> 4u) & 0x0f0fu) | ((b & 0xc0c0u) >> 2u);
        const uint2 q0 = *reinterpret_cast<device const uint2*>(block + 16u + 8u * (lane & 7u));
        const uint2 q1 = *reinterpret_cast<device const uint2*>(block + 80u + 8u * (lane & 7u));
        // Uniform fast path preserves the native packed Q4_K computation.
        if (simd_all(!tagged)) {
            const float4 p0 = dory2_g32_q4_dot(q0, yl);
            const float4 p1 = dory2_g32_q4_dot(q1, yh);
            sum += d * ((p0[0] + (1.f/256.f) * p0[1]) * float(sc[0]) +
                        (p0[2] + (1.f/256.f) * p0[3]) * float(sc[1]) * (1.f/16.f) +
                        (p1[0] + (1.f/256.f) * p1[1]) * float(sc[4]) +
                        (p1[2] + (1.f/256.f) * p1[3]) * float(sc[5]) * (1.f/16.f)) -
                   dm * (sumy[0] * float(sc[2]) + sumy[1] * float(sc[3]) +
                         sumy[2] * float(sc[6]) + sumy[3] * float(sc[7]));
        } else {
            sum += dory2_g32_group_dot(q0, 0u, yl,      uint(sc[0]), uint(sc[2]), tagged, d, dm);
            sum += dory2_g32_group_dot(q0, 4u, yl + 8u, uint(sc[1]), uint(sc[3]), tagged, d, dm);
            sum += dory2_g32_group_dot(q1, 0u, yh,      uint(sc[4]), uint(sc[6]), tagged, d, dm);
            sum += dory2_g32_group_dot(q1, 4u, yh + 8u, uint(sc[5]), uint(sc[7]), tagged, d, dm);
        }
    }
    return sum;
}

// Dispatch threadgroups {N,6144,1}, threads {64,1,1}. Each SIMD group
// produces one row of output [N,12288] from input [N,3072].
kernel void dory2_g32_up(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint token = group.x;
    const uint row = group.y * 2u + uint(simd);
    const float partial = dory2_g32_lane(weights + size_t(row) * 1728u,
                                         input + size_t(token) * 3072u, uint(lane));
    const float total = simd_sum(partial);
    if (lane == 0u) {
        const float v = max(total, 0.f);
        output[size_t(token) * 12288u + row] = v * v;
    }
}
