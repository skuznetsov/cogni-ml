// Causal calibration only. Store one online-softmax state per 32-row page
// for the original, baseline and upgraded KV. A fourth state holds the
// exclusive suffix, avoiding subtraction of nearly equal softmax masses.
static inline void dory2_page_save(device float4 *dst, uint lane, Dory2AttentionState s) {
    dst[lane] = s.acc;
    if (lane == 0u) dst[32] = float4(s.peak, s.denom, 0.0f, 0.0f);
}

static inline Dory2AttentionState dory2_page_load(device const float4 *src, uint lane) {
    return {src[lane], src[32].x, src[32].y};
}

kernel void dory2_page_states(device const float4 *queries [[buffer(0)]],
                              device const half4 *original [[buffer(1)]],
                              device const half4 *base [[buffer(2)]],
                              device const half4 *wide [[buffer(3)]],
                              device float4 *states [[buffer(4)]],
                              constant uint &cold_pages [[buffer(5)]],
                              constant uint &first_visible [[buffer(6)]],
                              constant uint &pages [[buffer(7)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint page = group.x, qh = group.y;
    const uint begin = page * 32u, end = min(begin + 32u, first_visible + qh / 24u);
    if (begin >= end) return;
    const float4 query = queries[qh * 32u + lane];
    const uint head = ((qh % 24u) / 3u) * 32u + lane;
    device float4 *dst = states + (qh * pages + page) * 132u;
    Dory2AttentionState ref = dory2_attention_range(query, original, head, begin, end);
    dory2_page_save(dst, lane, ref);
    if (page < cold_pages) {
        dory2_page_save(dst + 33, lane, dory2_attention_range(query, base, head, begin, end));
        dory2_page_save(dst + 66, lane, dory2_attention_range(query, wide, head, begin, end));
    } else {
        dory2_page_save(dst + 33, lane, ref);
    }
}

kernel void dory2_page_gains(device float4 *states [[buffer(0)]],
                             device float *gains [[buffer(1)]],
                             constant uint &cold_pages [[buffer(2)]],
                             constant uint &first_visible [[buffer(3)]],
                             constant uint &pages [[buffer(4)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint qh = group.x;
    const uint count = (first_visible + qh / 24u + 31u) / 32u;
    device float4 *start = states + qh * pages * 132u;
    const Dory2AttentionState empty = {float4(0.0f), -INFINITY, 0.0f};
    Dory2AttentionState ref = empty, right = empty;
    for (uint i = count; i > 0u; --i) {
        device float4 *p = start + (i - 1u) * 132u;
        if (i <= cold_pages) dory2_page_save(p + 99, lane, right);
        ref = dory2_attention_merge_block(dory2_page_load(p, lane), ref);
        right = dory2_attention_merge_block(dory2_page_load(p + 33, lane), right);
    }
    simdgroup_barrier(mem_flags::mem_device);
    const float4 target = ref.acc / ref.denom;
    Dory2AttentionState left = empty;
    for (uint i = 0u; i < cold_pages; ++i) {
        device const float4 *p = start + i * 132u;
        const Dory2AttentionState suffix = dory2_page_load(p + 99, lane);
        const Dory2AttentionState upgrade = dory2_attention_merge_block(left, dory2_page_load(p + 66, lane));
        left = dory2_attention_merge_block(left, dory2_page_load(p + 33, lane));
        // Use identical merge order for the two alternatives at this page.
        const Dory2AttentionState a = dory2_attention_merge_block(left, suffix);
        const Dory2AttentionState b = dory2_attention_merge_block(upgrade, suffix);
        const float4 da = a.acc / a.denom - target;
        const float4 db = b.acc / b.denom - target;
        const float gain = simd_sum(dot(da, da) - dot(db, db));
        if (lane == 0u) gains[qh * cold_pages + i] = gain;
    }
}
