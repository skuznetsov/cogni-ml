// P8 decode. One 512-thread group owns one query head. Each SIMD group
// folds one partition, then the first SIMD group merges the 16 results.
kernel void dory2_attention_gqa_fold_merge(device const float4 *blocks [[buffer(0)]],
                                           device float4 *out [[buffer(1)]],
                                           constant uint &pos [[buffer(2)]],
                                           uint h [[threadgroup_position_in_grid]],
                                           uint part [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 folded[dory2_attention_parts * dory2_attention_part_stride];
    const uint base = (h * dory2_attention_parts + part) * dory2_attention_part_stride;
    const uint stride = 24u * dory2_attention_parts * dory2_attention_part_stride;
    const uint count = pos + 1u;
    const uint keys = count * (part + 1u) / dory2_attention_parts - count * part / dory2_attention_parts;
    const uint nblocks = (keys + 255u) / 256u;
    const float4 first = blocks[base + 32u];
    Dory2AttentionState sum = {blocks[base + lane], first.x, first.y};
    for (uint b = 1u; b < nblocks; b += 4u) {
        // Four lanes compute the rescaling factors concurrently. Each needs
        // the maximum *before* its block. Never read an absent tail block.
        const uint take = min(4u, nblocks - b);
        const float2 stats = lane < take ? blocks[base + (b + lane) * stride + 32u].xy
                                         : float2(-INFINITY, 0.0f);
        const float p0 = max(sum.peak, simd_broadcast(stats.x, 0u));
        const float p1 = max(p0, simd_broadcast(stats.x, 1u));
        const float p2 = max(p1, simd_broadcast(stats.x, 2u));
        const float before = lane == 0u ? sum.peak : lane == 1u ? p0 : lane == 2u ? p1 : p2;
        const bool rises = stats.x > before;
        const float factor = precise::exp(-abs(stats.x - before));
        const float2 weights = rises ? float2(factor, 1.0f) : float2(1.0f, factor);
        sum.peak = max(p2, simd_broadcast(stats.x, 3u));

        // Keep the serial FP32 numerator and denominator update order.
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (j < take) {
                const float2 w = simd_broadcast(weights, j);
                sum.acc = sum.acc * w.x + blocks[base + (b + j) * stride + lane] * w.y;
                sum.denom = sum.denom * w.x + simd_broadcast(stats.y, j) * w.y;
            }
        }
    }
    const uint offset = part * dory2_attention_part_stride;
    folded[offset + lane] = sum.acc;
    if (lane == 0u) folded[offset + 32u] = float4(sum.peak, sum.denom, 0.0f, 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0u) return;

    const bool valid = lane < dory2_attention_parts;
    const float2 stats = valid ? folded[lane * dory2_attention_part_stride + 32u].xy : float2(-INFINITY, 0.0f);
    const float peak = simd_max(stats.x);
    const float weight = valid ? precise::exp(stats.x - peak) : 0.0f;
    const float w = weight / simd_sum(weight * stats.y);
    float4 acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < dory2_attention_parts; ++i)
        acc += folded[i * dory2_attention_part_stride + lane] * simd_broadcast(w, i);
    out[h * 32u + lane] = acc;
}
