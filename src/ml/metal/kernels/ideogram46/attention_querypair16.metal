#include <metal_stdlib>
using namespace metal;

#define QUERY_ROWS 16
#define KEY_TILE 8
#define HEAD_DIM 256
#define QUERIES_PER_SIMDGROUP 2

// Each SIMDgroup owns two independent query recurrences while reusing the
// same staged K/V tile. Each dot retains the production eight ordered SIMD
// partial reductions, and each query applies the online softmax/value update
// in increasing key order.
kernel void ideogram46_attention_querypair16_f32(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]], device float *y [[buffer(3)]],
    constant uint &nq [[buffer(4)]], constant uint &nk [[buffer(5)]],
    constant uint &heads [[buffer(6)]], constant uint &dim [[buffer(7)]],
    constant float &scale [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (dim != HEAD_DIM) return;

    const uint head = group % heads;
    const uint query0 = (group / heads) * QUERY_ROWS + sg * QUERIES_PER_SIMDGROUP;
    const uint query1 = query0 + 1;
    const bool active0 = query0 < nq;
    const bool active1 = query1 < nq;
    const uint qb0 = (query0 * heads + head) * HEAD_DIM;
    const uint qb1 = (query1 * heads + head) * HEAD_DIM;

    alignas(16) threadgroup float staged_k[KEY_TILE * HEAD_DIM];
    alignas(16) threadgroup float staged_v[KEY_TILE * HEAD_DIM];
    float query_values0[8] = {0.0f};
    float query_values1[8] = {0.0f};
    float accumulators0[8] = {0.0f};
    float accumulators1[8] = {0.0f};
    for (uint i = 0; i < 8; ++i) {
        if (active0) query_values0[i] = q[qb0 + i * 32 + lane];
        if (active1) query_values1[i] = q[qb1 + i * 32 + lane];
    }
    float running_max0 = -INFINITY;
    float running_sum0 = 0.0f;
    float running_max1 = -INFINITY;
    float running_sum1 = 0.0f;

    for (uint key_start = 0; key_start < nk; key_start += KEY_TILE) {
        // Eight SIMDgroups cooperatively stage 16 KiB of K and V.
        const uint load_stride = (QUERY_ROWS / QUERIES_PER_SIMDGROUP) * 32 * 4;
        for (uint index = tid * 4; index < KEY_TILE * HEAD_DIM; index += load_stride) {
            const uint key = key_start + index / HEAD_DIM;
            const uint offset = index % HEAD_DIM;
            float4 key_value = 0.0f;
            float4 value = 0.0f;
            if (key < nk) {
                const uint kb = (key * heads + head) * HEAD_DIM + offset;
                key_value = *(device const float4*)(k + kb);
                value = *(device const float4*)(v + kb);
            }
            *(threadgroup float4*)(staged_k + index) = key_value;
            *(threadgroup float4*)(staged_v + index) = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tile_key = 0; tile_key < min((uint)KEY_TILE, nk - key_start); ++tile_key) {
            const uint base = tile_key * HEAD_DIM + lane;
            float partials[8];

            // Query 0: preserve the native ordered eight partials, lane-zero
            // partial sum, softmax recurrence, SIMD broadcast, and V update.
            for (uint i = 0; i < 8; ++i) {
                partials[i] = simd_sum(query_values0[i] * staged_k[base + i * 32]);
            }
            float correction0 = 0.0f;
            float probability0 = 0.0f;
            if (lane == 0) {
                float total = 0.0f;
                for (uint i = 0; i < 8; ++i) total += partials[i];
                const float score = total * scale, next_max = max(running_max0, score);
                correction0 = isinf(running_max0) ? 0.0f : exp(running_max0 - next_max);
                probability0 = exp(score - next_max);
                running_sum0 = running_sum0 * correction0 + probability0;
                running_max0 = next_max;
            }
            correction0 = simd_broadcast_first(correction0);
            probability0 = simd_broadcast_first(probability0);
            for (uint i = 0; i < 8; ++i) {
                accumulators0[i] = accumulators0[i] * correction0 +
                                   probability0 * staged_v[base + i * 32];
            }

            // Query 1: the same ordered recurrence, reusing the K/V tile.
            for (uint i = 0; i < 8; ++i) {
                partials[i] = simd_sum(query_values1[i] * staged_k[base + i * 32]);
            }
            float correction1 = 0.0f;
            float probability1 = 0.0f;
            if (lane == 0) {
                float total = 0.0f;
                for (uint i = 0; i < 8; ++i) total += partials[i];
                const float score = total * scale, next_max = max(running_max1, score);
                correction1 = isinf(running_max1) ? 0.0f : exp(running_max1 - next_max);
                probability1 = exp(score - next_max);
                running_sum1 = running_sum1 * correction1 + probability1;
                running_max1 = next_max;
            }
            correction1 = simd_broadcast_first(correction1);
            probability1 = simd_broadcast_first(probability1);
            for (uint i = 0; i < 8; ++i) {
                accumulators1[i] = accumulators1[i] * correction1 +
                                   probability1 * staged_v[base + i * 32];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inverse_sum0 = simd_broadcast_first(lane == 0 ? 1.0f / running_sum0 : 0.0f);
    const float inverse_sum1 = simd_broadcast_first(lane == 0 ? 1.0f / running_sum1 : 0.0f);
    if (active0) {
        for (uint i = 0; i < 8; ++i) y[qb0 + i * 32 + lane] = accumulators0[i] * inverse_sum0;
    }
    if (active1) {
        for (uint i = 0; i < 8; ++i) y[qb1 + i * 32 + lane] = accumulators1[i] * inverse_sum1;
    }
}
