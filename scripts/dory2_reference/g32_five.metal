// Append after g32_trial.metal and g32_compact.metal.
// The 80..95 case has five full linear waves and at most one tail per codec.
static inline float dory2_g32_five_lane(
    device const uchar* row, device const float* x, threadgroup const uint* ids,
    uint lane, uint linear_count, float2 scales) {
    if (linear_count < 80u || linear_count > 95u)
        return dory2_g32_compact_lane(row, x, ids, lane, linear_count, scales);

    const uint slot = lane / 2u, part = lane & 1u;
    float sum = 0.f;
    #pragma clang loop unroll(disable)
    for (uint base = 0u; base < 80u; base += 16u)
        sum += dory2_g32_compact_linear(row, x, ids, base + slot, part, scales);

    // Decode in physical stream order. Move only the completed Gaussian
    // result so that the original lanes still add both terms in order.
    const uint g = 80u + slot;
    const uint r = linear_count - 80u;
    const float a = dory2_g32_compact_linear(row, x, ids, g, part, scales);
    const float b = dory2_g32_compact_gaussian(row, x, ids, g, part, scales);
    const float shifted = simd_shuffle(b, ushort((lane + 2u * r) & 31u));
    if (r != 0u) sum += slot < r ? a : 0.f;
    sum += slot + r < 16u ? shifted : 0.f;
    return sum;
}

#ifdef DORY2_G32_U16
kernel void dory2_g32_u16_up(
#elif defined(DORY2_G32_TABLE)
kernel void dory2_g32_table_up(
#else
kernel void dory2_g32_five_up(
#endif
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint ids[2][96];
    const uint token = group.x, row_index = group.y * 2u + uint(simd);
    device const uchar* row = weights + size_t(row_index) * 1744u;
    const uint linear_count = uint(row[60]);
    dory2_g32_compact_scatter(row, ids[simd], uint(lane), linear_count);
    const uint header = reinterpret_cast<device const uint*>(row)[min(uint(lane), 11u)];
    const float2 scales = float2(dory2_g32_half(ushort(header & 0x7fffu)),
                                 dory2_g32_half(ushort(header >> 16u)));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float partial = dory2_g32_five_lane(
        row, input + size_t(token) * 3072u, ids[simd], uint(lane), linear_count, scales);
    const float total = simd_sum(partial);
    if (lane == 0u) {
        const float v = max(total, 0.f);
        output[size_t(token) * 12288u + row_index] = v * v;
    }
}
