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

static inline bool dory2_p8_finite_half4(ushort4 bits) {
    return (bits.x & 0x7c00u) != 0x7c00u &&
           (bits.y & 0x7c00u) != 0x7c00u &&
           (bits.z & 0x7c00u) != 0x7c00u &&
           (bits.w & 0x7c00u) != 0x7c00u;
}

// One threadgroup reduces one 32-row page to {K energy, V energy, K gain,
// V gain}. The four FP32 values are the only GPU readback per page; callers
// normalize page gains against K and V totals independently in Float64.
kernel void dory2_p8_reconstruction_pages(device const half4 *original [[buffer(0)]],
                                          device const half4 *base [[buffer(1)]],
                                          device const half4 *wide [[buffer(2)]],
                                          device float4 *page_stats [[buffer(3)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint page = group.x;
    threadgroup float4 simd_stats[4];
    threadgroup uint simd_invalid[4];
    float4 local = float4(0.0f);
    uint invalid = 0u;

    for (uint i = tid; i < 16384u; i += 128u) {
        const uint row_in_page = i / 512u;
        const uint index = (page * 32u + row_in_page) * 512u + (i % 512u);
        const half4 ref_half = original[index];
        const half4 base_half = base[index];
        const half4 wide_half = wide[index];
        if (!dory2_p8_finite_half4(as_type<ushort4>(ref_half)) ||
            !dory2_p8_finite_half4(as_type<ushort4>(base_half)) ||
            !dory2_p8_finite_half4(as_type<ushort4>(wide_half))) {
            invalid = 1u;
            continue;
        }
        if (page == 0u && row_in_page == 0u) continue;

        const float4 ref = float4(ref_half);
        const float4 compact = float4(base_half);
        const float4 expanded = float4(wide_half);
        const float4 base_delta = ref - compact;
        const float4 wide_delta = ref - expanded;
        const float base_error = dot(base_delta, base_delta);
        const float wide_error = dot(wide_delta, wide_delta);
        if ((i % 512u) < 256u) {
            local.x += dot(ref, ref);
            local.z += base_error - wide_error;
        } else {
            local.y += dot(ref, ref);
            local.w += base_error - wide_error;
        }
    }

    const float4 reduced = simd_sum(local);
    const uint bad = simd_sum(invalid);
    if (lane == 0u) {
        simd_stats[simd] = reduced;
        simd_invalid[simd] = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float4 total = float4(0.0f);
        uint invalid_count = 0u;
        for (uint i = 0u; i < 4u; ++i) {
            total += simd_stats[i];
            invalid_count += simd_invalid[i];
        }
        page_stats[page] = invalid_count == 0u ? total : float4(as_type<float>(0x7fc00000u));
    }
}

static inline bool dory2_p8_finite_float4(float4 value) {
    const uint4 bits = as_type<uint4>(value);
    return (bits.x & 0x7f800000u) != 0x7f800000u &&
           (bits.y & 0x7f800000u) != 0x7f800000u &&
           (bits.z & 0x7f800000u) != 0x7f800000u &&
           (bits.w & 0x7f800000u) != 0x7f800000u;
}

// One SIMDgroup computes the causal softmax normalization for one query head.
// Values are deliberately not loaded: only original FP16 keys define weights.
kernel void dory2_p8_projected_k_normalization(device const float4 *queries [[buffer(0)]],
                                               device const half4 *original [[buffer(1)]],
                                               device float2 *normalization [[buffer(2)]],
                                               constant uint &first_visible [[buffer(3)]],
                                               uint qh [[threadgroup_position_in_grid]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    const uint query_row = qh / 24u;
    const uint query_head = qh % 24u;
    const uint kv_head = query_head / 3u;
    const uint visible = first_visible + query_row + 1u;
    const float4 query = queries[query_row * 768u + query_head * 32u + lane];
    uint invalid = dory2_p8_finite_float4(query) ? 0u : 1u;
    float peak = -INFINITY;
    float denom = 0.0f;

    for (uint row = 0u; row < visible; ++row) {
        const half4 key_half = original[row * 512u + kv_head * 32u + lane];
        if (!dory2_p8_finite_half4(as_type<ushort4>(key_half))) invalid = 1u;
        float score = simd_sum(dot(query, float4(key_half))) * 0.08838834764831845f;
        if (!dory2_p8_finite_float4(float4(score))) {
            invalid = 1u;
            score = 0.0f;
        }
        const float next_peak = max(peak, score);
        denom = denom * precise::exp(peak - next_peak) + precise::exp(score - next_peak);
        peak = next_peak;
    }

    const uint bad = simd_sum(invalid);
    if (lane == 0u) {
        normalization[qh] = bad == 0u && dory2_p8_finite_float4(float4(peak, denom, 0.0f, 0.0f)) && denom > 0.0f
            ? float2(peak, denom) : float2(as_type<float>(0x7fc00000u));
    }
}

// One SIMDgroup owns one query head and one cold page. Each lane covers four
// key dimensions, while rows are accumulated in causal order within the page.
kernel void dory2_p8_projected_k_pages(device const float4 *queries [[buffer(0)]],
                                       device const half4 *original [[buffer(1)]],
                                       device const half4 *base [[buffer(2)]],
                                       device const half4 *wide [[buffer(3)]],
                                       device const float2 *normalization [[buffer(4)]],
                                       device float *gains [[buffer(5)]],
                                       constant uint &rows [[buffer(6)]],
                                       constant uint &pages [[buffer(7)]],
                                       constant uint &first_visible [[buffer(8)]],
                                       constant uint &weighted [[buffer(9)]],
                                       uint3 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint page = group.x;
    const uint qh = group.y;
    const uint query_row = qh / 24u;
    const uint query_head = qh % 24u;
    const uint kv_head = query_head / 3u;
    const uint begin = page * 32u;
    const uint visible = first_visible + query_row + 1u;
    const uint end = min(min(begin + 32u, rows), visible);
    const float4 query = queries[query_row * 768u + query_head * 32u + lane];
    uint invalid = dory2_p8_finite_float4(query) ? 0u : 1u;
    float peak = 0.0f;
    float denom = 1.0f;
    if (weighted != 0u) {
        const float2 state = normalization[qh];
        if (!dory2_p8_finite_float4(float4(state, 0.0f, 0.0f)) || state.y <= 0.0f) {
            invalid = 1u;
        } else {
            peak = state.x;
            denom = state.y;
        }
    }

    float total = 0.0f;
    for (uint row = begin; row < end; ++row) {
        const uint index = row * 512u + kv_head * 32u + lane;
        const half4 original_half = original[index];
        const half4 base_half = base[index];
        const half4 wide_half = wide[index];
        if (!dory2_p8_finite_half4(as_type<ushort4>(original_half)) ||
            !dory2_p8_finite_half4(as_type<ushort4>(base_half)) ||
            !dory2_p8_finite_half4(as_type<ushort4>(wide_half))) {
            invalid = 1u;
        }

        // The exact sink affects weighted normalization, but never earns a page gain.
        if (row == 0u) continue;
        const float4 original_key = float4(original_half);
        const float4 base_key = float4(base_half);
        const float4 wide_key = float4(wide_half);
        const float base_projection = simd_sum(dot(query, original_key - base_key));
        const float wide_projection = simd_sum(dot(query, original_key - wide_key));
        float contribution = base_projection * base_projection - wide_projection * wide_projection;
        if (weighted != 0u) {
            float attention_score = simd_sum(dot(query, original_key)) * 0.08838834764831845f;
            if (!dory2_p8_finite_float4(float4(attention_score))) {
                invalid = 1u;
                attention_score = 0.0f;
            }
            const float probability = precise::exp(attention_score - peak) / denom;
            contribution *= probability * probability;
        }
        if (!dory2_p8_finite_float4(float4(base_projection, wide_projection, contribution, 0.0f))) {
            invalid = 1u;
        } else {
            total += contribution;
        }
    }

    const uint bad = simd_sum(invalid);
    if (lane == 0u) {
        gains[qh * pages + page] = bad == 0u && dory2_p8_finite_float4(float4(total))
            ? total : as_type<float>(0x7fc00000u);
    }
}

// One SIMDgroup owns one KV head. Its 32 lanes cover the 128 key/value
// components as float4/half4 vectors; the three associated query heads and
// every hot query are folded into that head's projected K statistics. Each
// page returns {projected K energy, V energy, projected K gain, V gain}.
kernel void dory2_p8_query_reconstruction_pages(device const half4 *original [[buffer(0)]],
                                                device const half4 *base [[buffer(1)]],
                                                device const half4 *wide [[buffer(2)]],
                                                device const float4 *queries [[buffer(3)]],
                                                device float4 *page_stats [[buffer(4)]],
                                                constant uint &query_rows [[buffer(5)]],
                                                uint3 group [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]],
                                                uint simd [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    const uint page = group.x;
    const uint kv_head = simd;
    threadgroup float4 simd_stats[8];
    threadgroup uint simd_invalid[8];
    float4 local = float4(0.0f);
    uint invalid = 0u;

    for (uint row_in_page = 0u; row_in_page < 32u; ++row_in_page) {
        const uint row = page * 32u + row_in_page;
        const uint key_index = row * 512u + kv_head * 32u + lane;
        const half4 ref_key_half = original[key_index];
        const half4 base_key_half = base[key_index];
        const half4 wide_key_half = wide[key_index];
        const half4 ref_value_half = original[key_index + 256u];
        const half4 base_value_half = base[key_index + 256u];
        const half4 wide_value_half = wide[key_index + 256u];
        if (!dory2_p8_finite_half4(as_type<ushort4>(ref_key_half)) ||
            !dory2_p8_finite_half4(as_type<ushort4>(base_key_half)) ||
            !dory2_p8_finite_half4(as_type<ushort4>(wide_key_half)) ||
            !dory2_p8_finite_half4(as_type<ushort4>(ref_value_half)) ||
            !dory2_p8_finite_half4(as_type<ushort4>(base_value_half)) ||
            !dory2_p8_finite_half4(as_type<ushort4>(wide_value_half))) {
            invalid = 1u;
        }

        // The P8 header row contributes neither energy nor gain. It is still
        // checked above so malformed header values fail closed.
        if (row != 0u) {
            const float4 ref_key = float4(ref_key_half);
            const float4 base_key = float4(base_key_half);
            const float4 wide_key = float4(wide_key_half);
            for (uint query_row = 0u; query_row < query_rows; ++query_row) {
                for (uint grouped_head = 0u; grouped_head < 3u; ++grouped_head) {
                    const uint qh = kv_head * 3u + grouped_head;
                    float4 query = queries[query_row * 768u + qh * 32u + lane];
                    if (!dory2_p8_finite_float4(query)) {
                        invalid = 1u;
                        query = float4(0.0f);
                    }
                    const float source_dot = simd_sum(dot(query, ref_key));
                    const float base_delta_dot = simd_sum(dot(query, ref_key - base_key));
                    const float wide_delta_dot = simd_sum(dot(query, ref_key - wide_key));
                    if (lane == 0u) {
                        local.x += source_dot * source_dot;
                        local.z += base_delta_dot * base_delta_dot -
                                    wide_delta_dot * wide_delta_dot;
                    }
                }
            }

            const float4 ref_value = float4(ref_value_half);
            const float4 base_value = float4(base_value_half);
            const float4 wide_value = float4(wide_value_half);
            const float4 base_value_delta = ref_value - base_value;
            const float4 wide_value_delta = ref_value - wide_value;
            local.y += dot(ref_value, ref_value);
            local.w += dot(base_value_delta, base_value_delta) -
                       dot(wide_value_delta, wide_value_delta);
        }
    }

    const float4 reduced = simd_sum(local);
    const uint bad = simd_sum(invalid);
    if (lane == 0u) {
        simd_stats[simd] = reduced;
        simd_invalid[simd] = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float4 total = float4(0.0f);
        uint invalid_count = 0u;
        for (uint i = 0u; i < 8u; ++i) {
            total += simd_stats[i];
            invalid_count += simd_invalid[i];
        }
        const bool finite = dory2_p8_finite_float4(total);
        page_stats[page] = invalid_count == 0u && finite
            ? total : float4(as_type<float>(0x7fc00000u));
    }
}
