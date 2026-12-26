// Split G32 row: twelve scale pairs, 96 original group IDs, 96 descriptors,
// then 96 packed 32-value groups. Linear groups precede Gaussian groups.
// Concatenate after g32_trial.metal for the half and centroid helpers.

static inline float dory2_g32_split_linear(device const uchar* row,
                                           device const float* x,
                                           uint group, uint part) {
    const uint id = uint(row[48u + group]);
    const uint desc = uint(*reinterpret_cast<device const ushort*>(row + 144u + 2u * group));
    const uint sc = desc & 63u;
    const uint mn = (desc >> 6u) & 63u;
    const uint header = *reinterpret_cast<device const uint*>(row + 4u * (id / 8u));
    const float d = dory2_g32_half(ushort(header & 0x7fffu));
    const float dm = dory2_g32_half(ushort(header >> 16u));
    const uint2 q = *reinterpret_cast<device const uint2*>(row + 336u + 16u * group + 8u * part);
    const uchar4 lo0 = as_type<uchar4>(q.x & 0x0f0f0f0fu);
    const uchar4 lo1 = as_type<uchar4>(q.y & 0x0f0f0f0fu);
    const uchar4 hi0 = as_type<uchar4>((q.x >> 4u) & 0x0f0f0f0fu);
    const uchar4 hi1 = as_type<uchar4>((q.y >> 4u) & 0x0f0f0f0fu);
    device const float* y = x + 32u * id + 8u * part;
    const float4 y0 = *reinterpret_cast<device const float4*>(y);
    const float4 y1 = *reinterpret_cast<device const float4*>(y + 4u);
    const float4 y2 = *reinterpret_cast<device const float4*>(y + 16u);
    const float4 y3 = *reinterpret_cast<device const float4*>(y + 20u);
    const float qdot = (dot(float4(lo0), y0) + dot(float4(lo1), y1)) +
                       (dot(float4(hi0), y2) + dot(float4(hi1), y3));
    const float xsum = (dot(float4(1.f), y0) + dot(float4(1.f), y1)) +
                       (dot(float4(1.f), y2) + dot(float4(1.f), y3));
    return (d * float(sc)) * qdot - (dm * float(mn)) * xsum;
}

static inline float dory2_g32_split_gaussian(device const uchar* row,
                                             device const float* x,
                                             uint group, uint part) {
    const uint id = uint(row[48u + group]);
    const uint desc = uint(*reinterpret_cast<device const ushort*>(row + 144u + 2u * group));
    const uint sc = desc & 63u;
    const uint mn = (desc >> 6u) & 63u;
    const uint header = *reinterpret_cast<device const uint*>(row + 4u * (id / 8u));
    const float d = dory2_g32_half(ushort(header & 0x7fffu));
    const uint2 q = *reinterpret_cast<device const uint2*>(row + 336u + 16u * group + 8u * part);
    const uchar4 lo0 = as_type<uchar4>(q.x & 0x0f0f0f0fu);
    const uchar4 lo1 = as_type<uchar4>(q.y & 0x0f0f0f0fu);
    const uchar4 hi0 = as_type<uchar4>((q.x >> 4u) & 0x0f0f0f0fu);
    const uchar4 hi1 = as_type<uchar4>((q.y >> 4u) & 0x0f0f0f0fu);
    device const float* y = x + 32u * id + 8u * part;
    const float4 y0 = *reinterpret_cast<device const float4*>(y);
    const float4 y1 = *reinterpret_cast<device const float4*>(y + 4u);
    const float4 y2 = *reinterpret_cast<device const float4*>(y + 16u);
    const float4 y3 = *reinterpret_cast<device const float4*>(y + 20u);
    const float qdot = (dot(dory2_g32_four_centroids(lo0), y0) +
                        dot(dory2_g32_four_centroids(lo1), y1)) +
                       (dot(dory2_g32_four_centroids(hi0), y2) +
                        dot(dory2_g32_four_centroids(hi1), y3));
    return (d * float(64u * sc + mn)) * qdot;
}

// Two lanes cover each group, sixteen groups per full iteration. The loop
// limits and codec are uniform across the SIMD group. Tail lanes read a
// valid group, then discard the contribution if their slot is out of range.
static inline float dory2_g32_split_lane(device const uchar* row,
                                         device const float* x, uint lane) {
    const uint desc0 = uint(*reinterpret_cast<device const ushort*>(row + 144u));
    const uint desc1 = uint(*reinterpret_cast<device const ushort*>(row + 146u));
    const uint linear_count = (desc0 >> 12u) | ((desc1 >> 12u) << 4u);
    const uint slot = lane / 2u;
    const uint part = lane & 1u;
    float sum = 0.f;

    const uint linear_full = linear_count & ~15u;
    #pragma clang loop unroll(disable)
    for (uint base = 0u; base < linear_full; base += 16u)
        sum += dory2_g32_split_linear(row, x, base + slot, part);
    if (linear_full != linear_count) {
        const uint index = linear_full + slot;
        const float value = dory2_g32_split_linear(row, x, min(index, linear_count - 1u), part);
        sum += index < linear_count ? value : 0.f;
    }

    uint gaussian_base = linear_count;
    #pragma clang loop unroll(disable)
    for (; gaussian_base + 16u <= 96u; gaussian_base += 16u)
        sum += dory2_g32_split_gaussian(row, x, gaussian_base + slot, part);
    if (gaussian_base != 96u) {
        const uint index = gaussian_base + slot;
        const float value = dory2_g32_split_gaussian(row, x, min(index, 95u), part);
        sum += index < 96u ? value : 0.f;
    }
    return sum;
}

// Dispatch {N,6144,1} threadgroups of {64,1,1} threads.
kernel void dory2_g32_split_up(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint token = group.x;
    const uint row = group.y * 2u + uint(simd);
    const float partial = dory2_g32_split_lane(weights + size_t(row) * 1872u,
                                               input + size_t(token) * 3072u, uint(lane));
    const float total = simd_sum(partial);
    if (lane == 0u) {
        const float v = max(total, 0.f);
        output[size_t(token) * 12288u + row] = v * v;
    }
}
