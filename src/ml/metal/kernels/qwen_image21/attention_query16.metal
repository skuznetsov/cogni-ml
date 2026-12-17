#include <metal_stdlib>
using namespace metal;

#ifdef QI21_ATTENTION_DIRECT
#define QI21_ATTENTION_CACHED_UNIFORM 1
#define QI21_ATTENTION_QUERY16_NAME qi21_block_causal_attention_direct
#elif defined(QI21_ATTENTION_CACHED_UNIFORM)
#define QI21_ATTENTION_QUERY16_K16 1
#define QI21_ATTENTION_QUERY16_NAME qi21_block_causal_attention_cached_uniform
#define QI21_ATTENTION_TILE_KEYS 16
#elif defined(QI21_ATTENTION_QUERY16_K16)
#define QI21_ATTENTION_QUERY16_NAME qi21_block_causal_attention_tiled_vector_query16_k16_dense_suffix
#define QI21_ATTENTION_TILE_KEYS 16
#else
#define QI21_ATTENTION_QUERY16_NAME qi21_block_causal_attention_tiled_vector_query16_dense_suffix
#define QI21_ATTENTION_TILE_KEYS 8
#endif
#define QI21_ATTENTION_TILE_DIM 128

// Two queries share K/V loads. Each keeps the four ordered SIMD sums and the
// key-by-key softmax/value recurrence of the eight-query dense suffix kernel.
// Lanes 0 and 1 advance their respective softmax recurrences together.
kernel void QI21_ATTENTION_QUERY16_NAME(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* output [[buffer(5)]],
    constant uint& total_tokens [[buffer(6)]],
    constant uint& query_tokens [[buffer(7)]],
    constant uint& heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
#ifdef QI21_ATTENTION_CACHED_UNIFORM
    // The host admits exactly 4096 dense queries. Schedule all 256 full
    // groups of a head together so neighboring groups reuse its K/V rows.
    constexpr uint groups_per_head = 4096 / 16;
    const uint query_group = group % groups_per_head;
    const uint head = group / groups_per_head;
#else
    const uint query_group = group / heads;
    const uint head = group - query_group * heads;
#endif
    const uint query_local_a = query_group * 16 + simdgroup * 2;
    const uint query_local_b = query_local_a + 1;
#ifdef QI21_ATTENTION_CACHED_UNIFORM
    constexpr bool query_active_a = true;
    constexpr bool query_active_b = true;
#else
    const bool query_active_a = query_local_a < query_tokens;
    const bool query_active_b = query_local_b < query_tokens;
#endif
    const uint qbase_a = (query_local_a * heads + head) * head_dim;
    const uint qbase_b = (query_local_b * heads + head) * head_dim;

#ifndef QI21_ATTENTION_DIRECT
    alignas(16) threadgroup float staged_k[QI21_ATTENTION_TILE_KEYS * QI21_ATTENTION_TILE_DIM];
    alignas(16) threadgroup float staged_v[QI21_ATTENTION_TILE_KEYS * QI21_ATTENTION_TILE_DIM];

#endif
    const uint d0 = lane;
    const uint d1 = lane + 32;
    const uint d2 = lane + 64;
    const uint d3 = lane + 96;
    float qa0 = 0.0f;
    float qa1 = 0.0f;
    float qa2 = 0.0f;
    float qa3 = 0.0f;
    float qb0 = 0.0f;
    float qb1 = 0.0f;
    float qb2 = 0.0f;
    float qb3 = 0.0f;
    if (query_active_a) {
        qa0 = q[qbase_a + d0];
        qa1 = q[qbase_a + d1];
        qa2 = q[qbase_a + d2];
        qa3 = q[qbase_a + d3];
    }
    if (query_active_b) {
        qb0 = q[qbase_b + d0];
        qb1 = q[qbase_b + d1];
        qb2 = q[qbase_b + d2];
        qb3 = q[qbase_b + d3];
    }

    float accum_a0 = 0.0f;
    float accum_a1 = 0.0f;
    float accum_a2 = 0.0f;
    float accum_a3 = 0.0f;
    float accum_b0 = 0.0f;
    float accum_b1 = 0.0f;
    float accum_b2 = 0.0f;
    float accum_b3 = 0.0f;
#ifdef QI21_ATTENTION_CACHED_UNIFORM
    float running_max = -INFINITY;
    float running_sum = 0.0f;
#else
    float running_max_a = -INFINITY;
    float running_sum_a = 0.0f;
    float running_max_b = -INFINITY;
    float running_sum_b = 0.0f;
#endif

#ifdef QI21_ATTENTION_DIRECT
    // The dense grid is head-major. Neighboring query pairs read the same
    // K/V lines directly. Visit only real keys, in the original order.
    for (uint key_token = 0; key_token < total_tokens; ++key_token) {
            constexpr bool key_in_range = true;
            constexpr bool allowed_a = true;
            constexpr bool allowed_b = true;
            const uint base = (key_token * heads + head) * head_dim;
            const float k0 = k[base + d0];
            const float k1 = k[base + d1];
            const float k2 = k[base + d2];
            const float k3 = k[base + d3];
            const float v0 = v[base + d0];
            const float v1 = v[base + d1];
            const float v2 = v[base + d2];
            const float v3 = v[base + d3];
#else
#ifdef QI21_ATTENTION_QUERY16_K16
    // Match the baseline's eight-key tail, including its masked updates.
    const uint padded_tokens = (total_tokens + 7u) & ~7u;
#endif
    for (uint tile_start = 0; tile_start < total_tokens; tile_start += QI21_ATTENTION_TILE_KEYS) {
        // Each 128-wide head starts at a float4 boundary.
        for (uint index = tid * 4;
             index < QI21_ATTENTION_TILE_KEYS * QI21_ATTENTION_TILE_DIM;
             index += threads * 4) {
            const uint tile_token = tile_start + index / QI21_ATTENTION_TILE_DIM;
            const uint dimension = index % QI21_ATTENTION_TILE_DIM;
            float4 key = 0.0f;
            float4 value = 0.0f;
            if (tile_token < total_tokens) {
                const uint kvbase = (tile_token * heads + head) * head_dim + dimension;
                key = *(device const float4*)(k + kvbase);
                value = *(device const float4*)(v + kvbase);
            }
            *(threadgroup float4*)(staged_k + index) = key;
            *(threadgroup float4*)(staged_v + index) = value;
        }
        // Every SIMDgroup, including padded query groups, reaches this barrier.
        threadgroup_barrier(mem_flags::mem_threadgroup);

#ifdef QI21_ATTENTION_QUERY16_K16
        const uint tile_keys = min(uint(QI21_ATTENTION_TILE_KEYS), padded_tokens - tile_start);
#else
        const uint tile_keys = QI21_ATTENTION_TILE_KEYS;
#endif
        for (uint tile_key = 0; tile_key < tile_keys; ++tile_key) {
            const uint key_token = tile_start + tile_key;
            const bool key_in_range = key_token < total_tokens;
#ifdef QI21_ATTENTION_CACHED_UNIFORM
            // Out-of-range K/V rows were zero-filled. Mask their scores below
            // and keep the exact eight-key tail of the ordered recurrence.
            constexpr bool allowed_a = true;
            constexpr bool allowed_b = true;
#else
            const bool allowed_a = query_active_a && key_in_range;
            const bool allowed_b = query_active_b && key_in_range;
#endif

            const uint tile_base = tile_key * QI21_ATTENTION_TILE_DIM;
            const float k0 = staged_k[tile_base + d0];
            const float k1 = staged_k[tile_base + d1];
            const float k2 = staged_k[tile_base + d2];
            const float k3 = staged_k[tile_base + d3];
            const float v0 = staged_v[tile_base + d0];
            const float v1 = staged_v[tile_base + d1];
            const float v2 = staged_v[tile_base + d2];
            const float v3 = staged_v[tile_base + d3];
#endif
            const float pa0 = simd_sum(allowed_a ? qa0 * k0 : 0.0f);
            const float pa1 = simd_sum(allowed_a ? qa1 * k1 : 0.0f);
            const float pa2 = simd_sum(allowed_a ? qa2 * k2 : 0.0f);
            const float pa3 = simd_sum(allowed_a ? qa3 * k3 : 0.0f);
            const float pb0 = simd_sum(allowed_b ? qb0 * k0 : 0.0f);
            const float pb1 = simd_sum(allowed_b ? qb1 * k1 : 0.0f);
            const float pb2 = simd_sum(allowed_b ? qb2 * k2 : 0.0f);
            const float pb3 = simd_sum(allowed_b ? qb3 * k3 : 0.0f);

#ifdef QI21_ATTENTION_CACHED_UNIFORM
            // Run one recurrence per lane without a lane-dependent branch.
            // Only lane 0 (query A) and lane 1 (query B) publish their state.
            float dot = 0.0f;
            dot += (lane == 0 ? pa0 : pb0);
            dot += (lane == 0 ? pa1 : pb1);
            dot += (lane == 0 ? pa2 : pb2);
            dot += (lane == 0 ? pa3 : pb3);
            const float score = key_in_range ? dot * scale : -INFINITY;
            const float next_max = max(running_max, score);
            const float correction = isinf(running_max) ? 0.0f : exp(running_max - next_max);
            const float probability = key_in_range ? exp(score - next_max) : 0.0f;
            running_sum = running_sum * correction + probability;
            running_max = next_max;
            const float probability_a = simd_broadcast(probability, 0);
            const float correction_a = simd_broadcast(correction, 0);
            const float probability_b = simd_broadcast(probability, 1);
            const float correction_b = simd_broadcast(correction, 1);
#else
            float probability_a = 0.0f;
            float correction_a = 0.0f;
            float probability_b = 0.0f;
            float correction_b = 0.0f;
            if (lane < 2) {
                float dot = 0.0f;
                dot += (lane == 0 ? pa0 : pb0);
                dot += (lane == 0 ? pa1 : pb1);
                dot += (lane == 0 ? pa2 : pb2);
                dot += (lane == 0 ? pa3 : pb3);
                const bool query_allowed = lane == 0 ? allowed_a : allowed_b;
                const float query_running_max = lane == 0 ? running_max_a : running_max_b;
                const float score = query_allowed ? dot * scale : -INFINITY;
                const float next_max = max(query_running_max, score);
                const float correction = isinf(query_running_max)
                    ? 0.0f : exp(query_running_max - next_max);
                const float probability = query_allowed ? exp(score - next_max) : 0.0f;
                if (lane == 0) {
                    correction_a = correction;
                    probability_a = probability;
                    running_sum_a = running_sum_a * correction + probability;
                    running_max_a = next_max;
                } else {
                    correction_b = correction;
                    probability_b = probability;
                    running_sum_b = running_sum_b * correction + probability;
                    running_max_b = next_max;
                }
            }
            probability_a = simd_broadcast(probability_a, 0);
            correction_a = simd_broadcast(correction_a, 0);
            probability_b = simd_broadcast(probability_b, 1);
            correction_b = simd_broadcast(correction_b, 1);
#endif
            accum_a0 = accum_a0 * correction_a + probability_a * v0;
            accum_a1 = accum_a1 * correction_a + probability_a * v1;
            accum_a2 = accum_a2 * correction_a + probability_a * v2;
            accum_a3 = accum_a3 * correction_a + probability_a * v3;
            accum_b0 = accum_b0 * correction_b + probability_b * v0;
            accum_b1 = accum_b1 * correction_b + probability_b * v1;
            accum_b2 = accum_b2 * correction_b + probability_b * v2;
            accum_b3 = accum_b3 * correction_b + probability_b * v3;
#ifndef QI21_ATTENTION_DIRECT
        }
        // All SIMDgroups must finish consuming this tile before any of them
        // overwrite its staged K/V values, including padded query groups.
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }

#ifdef QI21_ATTENTION_CACHED_UNIFORM
    const float inverse_sum = 1.0f / running_sum;
    const float inverse_sum_a = simd_broadcast(inverse_sum, 0);
    const float inverse_sum_b = simd_broadcast(inverse_sum, 1);
#else
    float inverse_sum_a = lane == 0 ? 1.0f / running_sum_a : 0.0f;
    float inverse_sum_b = lane == 1 ? 1.0f / running_sum_b : 0.0f;
    inverse_sum_a = simd_broadcast(inverse_sum_a, 0);
    inverse_sum_b = simd_broadcast(inverse_sum_b, 1);
#endif
    if (query_active_a) {
        output[qbase_a + d0] = accum_a0 * inverse_sum_a;
        output[qbase_a + d1] = accum_a1 * inverse_sum_a;
        output[qbase_a + d2] = accum_a2 * inverse_sum_a;
        output[qbase_a + d3] = accum_a3 * inverse_sum_a;
    }
    if (query_active_b) {
        output[qbase_b + d0] = accum_b0 * inverse_sum_b;
        output[qbase_b + d1] = accum_b1 * inverse_sum_b;
        output[qbase_b + d2] = accum_b2 * inverse_sum_b;
        output[qbase_b + d3] = accum_b3 * inverse_sum_b;
    }
}
