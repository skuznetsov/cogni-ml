// Concatenate after decoder.metal. One SIMD group handles three query heads
// sharing a KV head. Each lane owns four channels for all three heads.
struct Dory2GqaAttentionState {
    Dory2AttentionState head0;
    Dory2AttentionState head1;
    Dory2AttentionState head2;
};

// Load each K/V pair once and retain it for the three independent softmaxes.
// The four-key lookahead matches the load depth of dory2_attention_range.
static inline Dory2GqaAttentionState dory2_gqa_attention_range(
    float4 query0, float4 query1, float4 query2, device const half4 *cache,
    uint head, uint begin, uint end) {
    Dory2GqaAttentionState state = {
        {float4(0.0f), -INFINITY, 0.0f},
        {float4(0.0f), -INFINITY, 0.0f},
        {float4(0.0f), -INFINITY, 0.0f}
    };
    uint t = begin;
    for (; t + 4u <= end; t += 4u) {
        float scores0[4], scores1[4], scores2[4];
        float4 values[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint base = (t + i) * 512u + head;
            const float4 key = float4(cache[base]);
            scores0[i] = simd_sum(dot(query0, key)) * 0.08838834764831845f;
            scores1[i] = simd_sum(dot(query1, key)) * 0.08838834764831845f;
            scores2[i] = simd_sum(dot(query2, key)) * 0.08838834764831845f;
            values[i] = float4(cache[base + 256u]);
        }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            dory2_attention_step(scores0[i], values[i], state.head0.peak, state.head0.denom, state.head0.acc);
            dory2_attention_step(scores1[i], values[i], state.head1.peak, state.head1.denom, state.head1.acc);
            dory2_attention_step(scores2[i], values[i], state.head2.peak, state.head2.denom, state.head2.acc);
        }
    }
    for (; t < end; ++t) {
        const uint base = t * 512u + head;
        const float4 key = float4(cache[base]);
        const float4 value = float4(cache[base + 256u]);
        const float score0 = simd_sum(dot(query0, key)) * 0.08838834764831845f;
        const float score1 = simd_sum(dot(query1, key)) * 0.08838834764831845f;
        const float score2 = simd_sum(dot(query2, key)) * 0.08838834764831845f;
        dory2_attention_step(score0, value, state.head0.peak, state.head0.denom, state.head0.acc);
        dory2_attention_step(score1, value, state.head1.peak, state.head1.denom, state.head1.acc);
        dory2_attention_step(score2, value, state.head2.peak, state.head2.denom, state.head2.acc);
    }
    return state;
}

// Dispatch one SIMD32 threadgroup per KV head, partition, and 256-key block.
// Write the same per-query-head partials for each independent block.
kernel void dory2_attention_gqa_split(device const float4 *q [[buffer(0)]],
                                      device const half4 *cache [[buffer(1)]],
                                      device float4 *partials [[buffer(2)]],
                                      constant uint &pos [[buffer(3)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint kv_head = group.x, part = group.y, block = group.z;
    const uint count = pos + 1u;
    const uint begin = count * part / dory2_attention_parts + block * 256u;
    const uint end = min(begin + 256u, count * (part + 1u) / dory2_attention_parts);
    if (begin >= end) return;
    const uint h = kv_head * 3u;
    const uint qbase = h * 32u + lane;
    const auto state = dory2_gqa_attention_range(q[qbase], q[qbase + 32u], q[qbase + 64u],
                                                  cache, kv_head * 32u + lane, begin, end);
    const uint offset0 = ((block * 24u + h) * dory2_attention_parts + part) * dory2_attention_part_stride;
    const uint offset1 = offset0 + dory2_attention_parts * dory2_attention_part_stride;
    const uint offset2 = offset1 + dory2_attention_parts * dory2_attention_part_stride;
    partials[offset0 + lane] = state.head0.acc;
    partials[offset1 + lane] = state.head1.acc;
    partials[offset2 + lane] = state.head2.acc;
    if (lane == 0u) {
        partials[offset0 + 32u] = float4(state.head0.peak, state.head0.denom, 0.0f, 0.0f);
        partials[offset1 + 32u] = float4(state.head1.peak, state.head1.denom, 0.0f, 0.0f);
        partials[offset2 + 32u] = float4(state.head2.peak, state.head2.denom, 0.0f, 0.0f);
    }
}

// Merge consecutive 256-key blocks in the same order as dory2_attention_blocks.
kernel void dory2_attention_gqa_fold(device const float4 *blocks [[buffer(0)]],
                                     device float4 *partials [[buffer(1)]],
                                     constant uint &pos [[buffer(2)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint part = group.y;
    const uint base = (group.x * dory2_attention_parts + part) * dory2_attention_part_stride;
    const uint stride = 24u * dory2_attention_parts * dory2_attention_part_stride;
    const uint count = pos + 1u;
    const uint keys = count * (part + 1u) / dory2_attention_parts - count * part / dory2_attention_parts;
    const float4 stats = blocks[base + 32u];
    Dory2AttentionState sum = {blocks[base + lane], stats.x, stats.y};
    for (uint b = 1u; b * 256u < keys; ++b) {
        const uint i = base + b * stride;
        const float4 pair = blocks[i + 32u];
        const Dory2AttentionState block = {blocks[i + lane], pair.x, pair.y};
        sum = dory2_attention_merge_block(sum, block);
    }
    partials[base + lane] = sum.acc;
    if (lane == 0u) partials[base + 32u] = float4(sum.peak, sum.denom, 0.0f, 0.0f);
}
