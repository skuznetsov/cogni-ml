#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

#define DORY2_K6O_PAGE_ROWS 64u
#define DORY2_K6O_HEADS 8u
#define DORY2_K6O_QUERY_ROWS 8u
#define DORY2_K6O_QUERY_HEADS 24u
#define DORY2_K6O_STATE_COUNT 4u
#define DORY2_K6O_STATE_VECTORS 33u
#define DORY2_K6O_SCORE_SCALE 0.08838834764831845f

static inline bool dory2_k6o_finite4(float4 value) {
    return all(isfinite(value));
}

static inline float4 dory2_k6o_read4(device const half4 *source, uint index,
                                     device atomic_uint *status) {
    const float4 value = float4(source[index]);
    if (!dory2_k6o_finite4(value)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return float4(0.0f);
    }
    return value;
}

static inline half dory2_k6o_scale(float minimum, float maximum, uint max_code,
                                   device atomic_uint *status) {
    const float raw = (maximum - minimum) / float(max_code);
    if (!isfinite(raw) || raw < 0.0f) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return half(0.0f);
    }
    const half encoded = half(raw);
    if (!isfinite(float(encoded))) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return half(0.0f);
    }
    return encoded;
}

static inline uint dory2_k6o_code(float value, float minimum, float scale,
                                  uint max_code, device atomic_uint *status) {
    if (scale == 0.0f) return 0u;
    const float rounded = rint((value - minimum) / scale);
    if (!isfinite(rounded)) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return 0u;
    }
    return uint(clamp(rounded, 0.0f, float(max_code)));
}

static inline float4 dory2_k6o_decode_k(float4 value, float4 minimum, float4 scale,
                                        uint max_code, device atomic_uint *status) {
    float4 decoded;
    for (uint i = 0u; i < 4u; ++i) {
        const uint code = dory2_k6o_code(value[i], minimum[i], scale[i], max_code, status);
        decoded[i] = minimum[i] + scale[i] * float(code);
    }
    return decoded;
}

static inline float4 dory2_k6o_decode_v(float4 value, float minimum, float scale,
                                        uint max_code, device atomic_uint *status) {
    float4 decoded;
    for (uint i = 0u; i < 4u; ++i) {
        const uint code = dory2_k6o_code(value[i], minimum, scale, max_code, status);
        decoded[i] = minimum + scale * float(code);
    }
    const half4 rounded = half4(decoded);
    const float4 result = float4(rounded);
    if (!dory2_k6o_finite4(result)) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return float4(0.0f);
    }
    return result;
}

static inline Dory2AttentionState dory2_k6o_empty_state() {
    return {float4(0.0f), -INFINITY, 0.0f};
}

static inline Dory2AttentionState dory2_k6o_merge(Dory2AttentionState left,
                                                  Dory2AttentionState right) {
    if (left.denom == 0.0f) return right;
    if (right.denom == 0.0f) return left;
    return dory2_attention_merge_block(left, right);
}

static inline uint dory2_k6o_state_offset(uint query_local, uint page, uint pages,
                                          uint slot) {
    return (((query_local * pages + page) * DORY2_K6O_STATE_COUNT + slot) *
            DORY2_K6O_STATE_VECTORS);
}

static inline void dory2_k6o_save(device float4 *states, uint offset, uint lane,
                                  Dory2AttentionState state) {
    states[offset + lane] = state.acc;
    if (lane == 0u) states[offset + 32u] = float4(state.peak, state.denom, 0.0f, 0.0f);
}

static inline Dory2AttentionState dory2_k6o_load(device const float4 *states,
                                                 uint offset, uint lane) {
    const float4 stats = states[offset + 32u];
    return {states[offset + lane], stats.x, stats.y};
}

// A group owns one real query head and one 64-row output page. The reference
// and both alternatives use the same token order; only cold rows are decoded
// through the exact K4/K6 affine quantizers used by pack_k6_pages.metal.
kernel void dory2_k6_pages_output_states(
    device const half4 *cache [[buffer(0)]],
    device const float4 *queries [[buffer(1)]],
    device float4 *states [[buffer(2)]],
    device atomic_uint *status [[buffer(3)]],
    constant uint &rows [[buffer(4)]],
    constant uint &visible [[buffer(5)]],
    constant uint &pages [[buffer(6)]],
    constant uint &query_start [[buffer(7)]],
    constant uint &query_span [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint page = group.x;
    const uint query_local = group.y;
    const uint query_index = query_start + query_local;
    const uint query_row = query_index / DORY2_K6O_QUERY_HEADS;
    const uint query_head = query_index % DORY2_K6O_QUERY_HEADS;
    const uint kv_head = query_head / 3u;
    const uint query_offset = (query_row * (query_span - 1u)) /
                              (DORY2_K6O_QUERY_ROWS - 1u);
    const uint query_visible = visible - query_span + query_offset + 1u;
    const uint first_row = page * DORY2_K6O_PAGE_ROWS;
    const uint end_row = min(first_row + DORY2_K6O_PAGE_ROWS, query_visible);
    const uint head_offset = kv_head * 32u + lane;
    const float4 query = queries[query_index * 32u + lane];
    if (!dory2_k6o_finite4(query)) {
        atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
    }

    Dory2AttentionState reference = dory2_k6o_empty_state();
    Dory2AttentionState compact = dory2_k6o_empty_state();
    Dory2AttentionState wide = dory2_k6o_empty_state();
    if (first_row < end_row) {
        float4 minimum = float4(INFINITY);
        float4 maximum = float4(-INFINITY);
        if (first_row < rows) {
            const uint cold_end = min(first_row + DORY2_K6O_PAGE_ROWS, rows);
            for (uint row = first_row; row < cold_end; ++row) {
                const uint key_index = row * 512u + head_offset;
                const float4 key = dory2_k6o_read4(cache, key_index, status);
                minimum = min(minimum, key);
                maximum = max(maximum, key);
            }
        }

        half4 scale4_half;
        half4 scale6_half;
        if (first_row < rows) {
            for (uint i = 0u; i < 4u; ++i) {
                scale4_half[i] = dory2_k6o_scale(minimum[i], maximum[i], 15u, status);
                scale6_half[i] = dory2_k6o_scale(minimum[i], maximum[i], 63u, status);
            }
        } else {
            scale4_half = half4(0.0h);
            scale6_half = half4(0.0h);
        }
        const float4 k_minimum = float4(half4(minimum));
        const float4 k_scale4 = float4(scale4_half);
        const float4 k_scale6 = float4(scale6_half);

        float reference_peak = -INFINITY;
        float reference_denom = 0.0f;
        float4 reference_acc = float4(0.0f);
        float compact_peak = -INFINITY;
        float compact_denom = 0.0f;
        float4 compact_acc = float4(0.0f);
        float wide_peak = -INFINITY;
        float wide_denom = 0.0f;
        float4 wide_acc = float4(0.0f);

        for (uint row = first_row; row < end_row; ++row) {
            const uint key_index = row * 512u + head_offset;
            const float4 key = dory2_k6o_read4(cache, key_index, status);
            const float4 value = dory2_k6o_read4(cache, key_index + 256u, status);
            float score = simd_sum(dot(query, key)) * DORY2_K6O_SCORE_SCALE;
            if (!isfinite(score)) {
                atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
                score = 0.0f;
            }
            dory2_attention_step(score, value, reference_peak, reference_denom, reference_acc);

            float4 compact_key = key;
            float4 wide_key = key;
            float4 compact_value = value;
            float4 wide_value = value;
            if (row < rows) {
                compact_key = dory2_k6o_decode_k(key, k_minimum, k_scale4, 15u, status);
                wide_key = dory2_k6o_decode_k(key, k_minimum, k_scale6, 63u, status);

                float value_minimum = min(min(value.x, value.y), min(value.z, value.w));
                float value_maximum = max(max(value.x, value.y), max(value.z, value.w));
                value_minimum = min(value_minimum, simd_shuffle_xor(value_minimum, 1u));
                value_maximum = max(value_maximum, simd_shuffle_xor(value_maximum, 1u));
                value_minimum = min(value_minimum, simd_shuffle_xor(value_minimum, 2u));
                value_maximum = max(value_maximum, simd_shuffle_xor(value_maximum, 2u));
                value_minimum = min(value_minimum, simd_shuffle_xor(value_minimum, 4u));
                value_maximum = max(value_maximum, simd_shuffle_xor(value_maximum, 4u));

                const half scale4_v_half = dory2_k6o_scale(value_minimum, value_maximum, 15u, status);
                const half scale6_v_half = dory2_k6o_scale(value_minimum, value_maximum, 63u, status);
                const float scale4_v = float(scale4_v_half);
                const float scale6_v = float(scale6_v_half);
                if ((lane & 7u) == 0u &&
                    ((scale4_v > 0.0f && value_minimum + 15.0f * scale4_v >= 65520.0f) ||
                     (scale6_v > 0.0f && value_minimum + 63.0f * scale6_v >= 65520.0f))) {
                    atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
                }
                compact_value = dory2_k6o_decode_v(value, value_minimum, scale4_v, 15u, status);
                wide_value = dory2_k6o_decode_v(value, value_minimum, scale6_v, 63u, status);
            }

            float compact_score = simd_sum(dot(query, compact_key)) * DORY2_K6O_SCORE_SCALE;
            float wide_score = simd_sum(dot(query, wide_key)) * DORY2_K6O_SCORE_SCALE;
            if (!isfinite(compact_score) || !isfinite(wide_score)) {
                atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
                compact_score = isfinite(compact_score) ? compact_score : 0.0f;
                wide_score = isfinite(wide_score) ? wide_score : 0.0f;
            }
            dory2_attention_step(compact_score, compact_value, compact_peak, compact_denom, compact_acc);
            dory2_attention_step(wide_score, wide_value, wide_peak, wide_denom, wide_acc);
        }

        reference = {reference_acc, reference_peak, reference_denom};
        compact = {compact_acc, compact_peak, compact_denom};
        wide = {wide_acc, wide_peak, wide_denom};
    }

    const uint base = dory2_k6o_state_offset(query_local, page, pages, 0u);
    dory2_k6o_save(states, base, lane, reference);
    dory2_k6o_save(states, base + DORY2_K6O_STATE_VECTORS, lane, compact);
    dory2_k6o_save(states, base + 2u * DORY2_K6O_STATE_VECTORS, lane, wide);
}

// Reverse page scan. Each cold page receives the dense suffix strictly after
// it, so candidate evaluation never subtracts nearly equal softmax masses.
kernel void dory2_k6_pages_output_suffix(
    device float4 *states [[buffer(0)]],
    constant uint &pages [[buffer(1)]],
    constant uint &cold_pages [[buffer(2)]],
    uint query_local [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    Dory2AttentionState suffix = dory2_k6o_empty_state();
    for (uint page = pages; page > 0u; --page) {
        const uint current = page - 1u;
        const uint base = dory2_k6o_state_offset(query_local, current, pages, 0u);
        if (current < cold_pages) {
            dory2_k6o_save(states, base + 3u * DORY2_K6O_STATE_VECTORS, lane, suffix);
        }
        suffix = dory2_k6o_merge(dory2_k6o_load(states, base, lane), suffix);
    }
}

// One group walks the cold pages once and emits every score for its query
// head. Evaluate the original and replacement page in the same
// left/page/suffix merge order. Identical K/V reconstructions therefore
// produce exact zero without a quadratic per-page prefix scan.
kernel void dory2_k6_pages_output_gains(
    device const float4 *states [[buffer(0)]],
    device float *gains [[buffer(1)]],
    device atomic_uint *status [[buffer(2)]],
    constant uint &pages [[buffer(3)]],
    constant uint &cold_pages [[buffer(4)]],
    constant uint &query_start [[buffer(5)]],
    uint query_local [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint query_index = query_start + query_local;
    Dory2AttentionState left = dory2_k6o_empty_state();
    for (uint current = 0u; current < cold_pages; ++current) {
        const uint base = dory2_k6o_state_offset(query_local, current, pages, 0u);
        const Dory2AttentionState reference_page = dory2_k6o_load(states, base, lane);
        const Dory2AttentionState suffix = dory2_k6o_load(
            states, base + 3u * DORY2_K6O_STATE_VECTORS, lane);
        const Dory2AttentionState reference = dory2_k6o_merge(
            dory2_k6o_merge(left, reference_page), suffix);
        const Dory2AttentionState compact = dory2_k6o_merge(
            dory2_k6o_merge(left, dory2_k6o_load(
                states, base + DORY2_K6O_STATE_VECTORS, lane)), suffix);
        const Dory2AttentionState wide = dory2_k6o_merge(
            dory2_k6o_merge(left, dory2_k6o_load(
                states, base + 2u * DORY2_K6O_STATE_VECTORS, lane)), suffix);
        const float4 reference_value = reference.acc / reference.denom;
        const float4 compact_delta = compact.acc / compact.denom - reference_value;
        const float4 wide_delta = wide.acc / wide.denom - reference_value;
        const float compact_error = simd_sum(dot(compact_delta, compact_delta));
        const float wide_error = simd_sum(dot(wide_delta, wide_delta));
        if (!isfinite(compact_error) || !isfinite(wide_error)) {
            atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
        }
        if (lane == 0u) {
            const uint output = (query_index * cold_pages + current) * 2u;
            gains[output] = compact_error;
            gains[output + 1u] = wide_error;
        }
        left = dory2_k6o_merge(left, reference_page);
    }
}

// Sum the eight query rows and three GQA subheads for each page/KV head.
kernel void dory2_k6_pages_output_reduce(
    device const float *gains [[buffer(0)]],
    device float *scores [[buffer(1)]],
    constant uint &cold_pages [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint page = group.x;
    const uint kv_head = group.y;
    float compact = 0.0f;
    float wide = 0.0f;
    if (lane < 3u) {
        const uint query_head = kv_head * 3u + lane;
        for (uint query_row = 0u; query_row < DORY2_K6O_QUERY_ROWS; ++query_row) {
            const uint query_index = query_row * DORY2_K6O_QUERY_HEADS + query_head;
            const uint input = (query_index * cold_pages + page) * 2u;
            compact += gains[input];
            wide += gains[input + 1u];
        }
    }
    const float total_compact = simd_sum(compact);
    const float total_wide = simd_sum(wide);
    if (lane == 0u) {
        const uint output = (page * DORY2_K6O_HEADS + kv_head) * 2u;
        scores[output] = total_compact;
        scores[output + 1u] = total_wide;
    }
}

static inline Dory2AttentionState dory2_k6o_load_mode(
    device const float4 *states, uint base, uint lane, uchar mode) {
    if (mode == 4u) return dory2_k6o_load(states, base + DORY2_K6O_STATE_VECTORS, lane);
    if (mode == 6u) return dory2_k6o_load(states, base + 2u * DORY2_K6O_STATE_VECTORS, lane);
    return dory2_k6o_load(states, base, lane);
}

// Reverse scan of the selected mixed baseline. Hot pages use dense states;
// the hot suffix inside a partial cold page was already kept exact by states.
kernel void dory2_k6_pages_joint_suffix(
    device float4 *states [[buffer(0)]],
    device const uchar *modes [[buffer(1)]],
    constant uint &pages [[buffer(2)]],
    constant uint &cold_pages [[buffer(3)]],
    constant uint &query_start [[buffer(4)]],
    uint query_local [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint query_head = (query_start + query_local) % DORY2_K6O_QUERY_HEADS;
    const uint kv_head = query_head / 3u;
    Dory2AttentionState suffix = dory2_k6o_empty_state();
    for (uint page = pages; page > 0u; --page) {
        const uint current = page - 1u;
        const uint base = dory2_k6o_state_offset(query_local, current, pages, 0u);
        if (current < cold_pages) {
            dory2_k6o_save(states, base + 3u * DORY2_K6O_STATE_VECTORS, lane, suffix);
            const uchar mode = modes[current * DORY2_K6O_HEADS + kv_head];
            suffix = dory2_k6o_merge(dory2_k6o_load_mode(states, base, lane, mode), suffix);
        } else {
            suffix = dory2_k6o_merge(dory2_k6o_load(states, base, lane), suffix);
        }
    }
}

// Evaluate all three replacements against one dense full-prefix result while
// keeping every other cold page in its mixed baseline mode. Prefix and suffix
// are merged in stable page order; no attention mass is subtracted.
kernel void dory2_k6_pages_joint_gains(
    device const float4 *states [[buffer(0)]],
    device const uchar *modes [[buffer(1)]],
    device float *gains [[buffer(2)]],
    device atomic_uint *status [[buffer(3)]],
    constant uint &pages [[buffer(4)]],
    constant uint &cold_pages [[buffer(5)]],
    constant uint &query_start [[buffer(6)]],
    uint query_local [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint query_index = query_start + query_local;
    const uint query_head = query_index % DORY2_K6O_QUERY_HEADS;
    const uint kv_head = query_head / 3u;
    Dory2AttentionState dense = dory2_k6o_empty_state();
    for (uint page = 0u; page < pages; ++page) {
        const uint base = dory2_k6o_state_offset(query_local, page, pages, 0u);
        dense = dory2_k6o_merge(dense, dory2_k6o_load(states, base, lane));
    }
    const float4 dense_value = dense.acc / dense.denom;

    Dory2AttentionState left = dory2_k6o_empty_state();
    for (uint current = 0u; current < cold_pages; ++current) {
        const uint base = dory2_k6o_state_offset(query_local, current, pages, 0u);
        const Dory2AttentionState suffix = dory2_k6o_load(
            states, base + 3u * DORY2_K6O_STATE_VECTORS, lane);
        const Dory2AttentionState compact = dory2_k6o_merge(
            dory2_k6o_merge(left, dory2_k6o_load(
                states, base + DORY2_K6O_STATE_VECTORS, lane)), suffix);
        const Dory2AttentionState wide = dory2_k6o_merge(
            dory2_k6o_merge(left, dory2_k6o_load(
                states, base + 2u * DORY2_K6O_STATE_VECTORS, lane)), suffix);
        const Dory2AttentionState full = dory2_k6o_merge(
            dory2_k6o_merge(left, dory2_k6o_load(states, base, lane)), suffix);
        const float4 compact_delta = compact.acc / compact.denom - dense_value;
        const float4 wide_delta = wide.acc / wide.denom - dense_value;
        const float4 full_delta = full.acc / full.denom - dense_value;
        const float errors[3] = {
            simd_sum(dot(compact_delta, compact_delta)),
            simd_sum(dot(wide_delta, wide_delta)),
            simd_sum(dot(full_delta, full_delta)),
        };
        if (!isfinite(errors[0]) || !isfinite(errors[1]) || !isfinite(errors[2])) {
            atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
        }
        if (lane == 0u) {
            const uint output = (query_index * cold_pages + current) * 3u;
            gains[output] = errors[0];
            gains[output + 1u] = errors[1];
            gains[output + 2u] = errors[2];
        }
        const uchar mode = modes[current * DORY2_K6O_HEADS + kv_head];
        left = dory2_k6o_merge(left, dory2_k6o_load_mode(states, base, lane, mode));
    }
}

kernel void dory2_k6_pages_joint_reduce(
    device const float *gains [[buffer(0)]],
    device float *scores [[buffer(1)]],
    constant uint &cold_pages [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint page = group.x;
    const uint kv_head = group.y;
    for (uint candidate = 0u; candidate < 3u; ++candidate) {
        float subtotal = 0.0f;
        if (lane < 3u) {
            const uint query_head = kv_head * 3u + lane;
            for (uint query_row = 0u; query_row < DORY2_K6O_QUERY_ROWS; ++query_row) {
                const uint query_index = query_row * DORY2_K6O_QUERY_HEADS + query_head;
                const uint input = (query_index * cold_pages + page) * 3u + candidate;
                subtotal += gains[input];
            }
        }
        const float total = simd_sum(subtotal);
        if (lane == 0u) {
            const uint output = (page * DORY2_K6O_HEADS + kv_head) * 3u + candidate;
            scores[output] = total;
        }
    }
}

// Compare complete mixed maps. Every state is merged from low to high page
// index, and the reference is the full dense FP16 state in that same order.
kernel void dory2_k6_pages_joint_errors(
    device const float4 *states [[buffer(0)]],
    device const uchar *baseline [[buffer(1)]],
    device const uchar *proposal [[buffer(2)]],
    device float *partials [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    constant uint &pages [[buffer(5)]],
    constant uint &cold_pages [[buffer(6)]],
    constant uint &query_start [[buffer(7)]],
    uint query_local [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint query_index = query_start + query_local;
    const uint query_head = query_index % DORY2_K6O_QUERY_HEADS;
    const uint kv_head = query_head / 3u;
    Dory2AttentionState dense = dory2_k6o_empty_state();
    Dory2AttentionState baseline_state = dory2_k6o_empty_state();
    Dory2AttentionState proposal_state = dory2_k6o_empty_state();
    for (uint page = 0u; page < pages; ++page) {
        const uint base = dory2_k6o_state_offset(query_local, page, pages, 0u);
        const Dory2AttentionState full_page = dory2_k6o_load(states, base, lane);
        dense = dory2_k6o_merge(dense, full_page);
        if (page < cold_pages) {
            const uint mode_index = page * DORY2_K6O_HEADS + kv_head;
            baseline_state = dory2_k6o_merge(baseline_state,
                dory2_k6o_load_mode(states, base, lane, baseline[mode_index]));
            proposal_state = dory2_k6o_merge(proposal_state,
                dory2_k6o_load_mode(states, base, lane, proposal[mode_index]));
        } else {
            baseline_state = dory2_k6o_merge(baseline_state, full_page);
            proposal_state = dory2_k6o_merge(proposal_state, full_page);
        }
    }
    const float4 dense_value = dense.acc / dense.denom;
    const float4 baseline_delta = baseline_state.acc / baseline_state.denom - dense_value;
    const float4 proposal_delta = proposal_state.acc / proposal_state.denom - dense_value;
    const float baseline_error = simd_sum(dot(baseline_delta, baseline_delta));
    const float proposal_error = simd_sum(dot(proposal_delta, proposal_delta));
    if (!isfinite(baseline_error) || !isfinite(proposal_error)) {
        atomic_fetch_or_explicit(status, 8u, memory_order_relaxed);
    }
    if (lane == 0u) {
        partials[query_index * 2u] = baseline_error;
        partials[query_index * 2u + 1u] = proposal_error;
    }
}

kernel void dory2_k6_pages_joint_head_reduce(
    device const float *partials [[buffer(0)]],
    device float *scores [[buffer(1)]],
    uint kv_head [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float baseline = 0.0f;
    float proposal = 0.0f;
    if (lane < 3u) {
        const uint query_head = kv_head * 3u + lane;
        for (uint query_row = 0u; query_row < DORY2_K6O_QUERY_ROWS; ++query_row) {
            const uint query_index = query_row * DORY2_K6O_QUERY_HEADS + query_head;
            baseline += partials[query_index * 2u];
            proposal += partials[query_index * 2u + 1u];
        }
    }
    const float total_baseline = simd_sum(baseline);
    const float total_proposal = simd_sum(proposal);
    if (lane == 0u) {
        scores[kv_head * 2u] = total_baseline;
        scores[kv_head * 2u + 1u] = total_proposal;
    }
}

#undef DORY2_K6O_PAGE_ROWS
#undef DORY2_K6O_HEADS
#undef DORY2_K6O_QUERY_ROWS
#undef DORY2_K6O_QUERY_HEADS
#undef DORY2_K6O_STATE_COUNT
#undef DORY2_K6O_STATE_VECTORS
#undef DORY2_K6O_SCORE_SCALE
