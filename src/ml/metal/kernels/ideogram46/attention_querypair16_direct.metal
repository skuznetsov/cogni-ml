#include <metal_stdlib>
using namespace metal;

#define QUERY_ROWS 16
#define KEY_TILE 8
#define HEAD_DIM 256
#define QUERIES_PER_SIMDGROUP 2

// Schedule consecutive query groups for the same head. Each SIMDgroup
// computes two queries, with their scalar softmax states held in lanes 0 and 1.
// K/V are loaded directly in key order.
kernel void ideogram46_attention_querypair16_direct_f32(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]], device float *y [[buffer(3)]],
    constant uint &nq [[buffer(4)]], constant uint &nk [[buffer(5)]],
    constant uint &heads [[buffer(6)]], constant uint &dim [[buffer(7)]],
    constant float &scale [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (dim != HEAD_DIM) return;

    const uint groups_per_head = (nq + QUERY_ROWS - 1) / QUERY_ROWS;
    const uint head = group / groups_per_head;
    const uint query0 = (group % groups_per_head) * QUERY_ROWS + sg * QUERIES_PER_SIMDGROUP;
    const uint query1 = query0 + 1;
    const bool active0 = query0 < nq;
    const bool active1 = query1 < nq;
    const uint qb0 = (query0 * heads + head) * HEAD_DIM;
    const uint qb1 = (query1 * heads + head) * HEAD_DIM;

    float query_values0[8] = {0.0f};
    float query_values1[8] = {0.0f};
    float accumulators0[8] = {0.0f};
    float accumulators1[8] = {0.0f};
    for (uint i = 0; i < 8; ++i) {
        if (active0) query_values0[i] = q[qb0 + i * 32 + lane];
        if (active1) query_values1[i] = q[qb1 + i * 32 + lane];
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (uint key_start = 0; key_start < nk; key_start += KEY_TILE) {
        for (uint tile_key = 0; tile_key < min((uint)KEY_TILE, nk - key_start); ++tile_key) {
            const uint base = ((key_start + tile_key) * heads + head) * HEAD_DIM + lane;
            float partials0[8];
            float partials1[8];
            for (uint i = 0; i < 8; ++i) {
                const float key = k[base + i * 32];
                partials0[i] = simd_sum(query_values0[i] * key);
                partials1[i] = simd_sum(query_values1[i] * key);
            }
            float correction = 0.0f;
            float probability = 0.0f;
            {
                float total = 0.0f;
                for (uint i = 0; i < 8; ++i) {
                    total += lane == 0 ? partials0[i] : partials1[i];
                }
                const float score = total * scale;
                const float next_max = max(running_max, score);
                correction = isinf(running_max) ? 0.0f : exp(running_max - next_max);
                probability = exp(score - next_max);
                running_sum = running_sum * correction + probability;
                running_max = next_max;
            }
            const float correction0 = simd_broadcast(correction, 0);
            const float probability0 = simd_broadcast(probability, 0);
            const float correction1 = simd_broadcast(correction, 1);
            const float probability1 = simd_broadcast(probability, 1);
            for (uint i = 0; i < 8; ++i) {
                const float value = v[base + i * 32];
                accumulators0[i] = accumulators0[i] * correction0 + probability0 * value;
                accumulators1[i] = accumulators1[i] * correction1 + probability1 * value;
            }
        }
    }

    const float inverse_sum = 1.0f / running_sum;
    const float inverse_sum0 = simd_broadcast(inverse_sum, 0);
    const float inverse_sum1 = simd_broadcast(inverse_sum, 1);
    if (active0) {
        for (uint i = 0; i < 8; ++i) y[qb0 + i * 32 + lane] = accumulators0[i] * inverse_sum0;
    }
    if (active1) {
        for (uint i = 0; i < 8; ++i) y[qb1 + i * 32 + lane] = accumulators1[i] * inverse_sum1;
    }
}
