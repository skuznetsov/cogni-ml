#include <metal_stdlib>
using namespace metal;

#define KEY_TILE 8

#ifdef IDEOGRAM_ATTENTION_QUERY8
#define IDEOGRAM_QUERY_KERNEL ideogram46_attention_query_tiled_query8_f32
#define IDEOGRAM_QUERY_ROWS 8
#else
#define IDEOGRAM_QUERY_KERNEL ideogram46_attention_query_tiled_f32
#define IDEOGRAM_QUERY_ROWS 4
#endif

// Each SIMDgroup follows one query; all SIMDgroups share the same K/V tile.
// The eight 32-lane dot partials and the softmax updates keep their original order.
kernel void IDEOGRAM_QUERY_KERNEL(
    device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]], device float *y [[buffer(3)]],
    constant uint &nq [[buffer(4)]], constant uint &nk [[buffer(5)]],
    constant uint &heads [[buffer(6)]], constant uint &dim [[buffer(7)]],
    constant float &scale [[buffer(8)]], uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (dim != 256) return;
    const uint head = group % heads;
    const uint query = (group / heads) * IDEOGRAM_QUERY_ROWS + sg;
    const bool active = query < nq;
    const uint qb = (query * heads + head) * 256;

    alignas(16) threadgroup float staged_k[KEY_TILE * 256];
    alignas(16) threadgroup float staged_v[KEY_TILE * 256];
    float query_values[8] = {0.0f};
    float accumulators[8] = {0.0f};
    for (uint i = 0; i < 8; ++i) {
        if (active) query_values[i] = q[qb + i * 32 + lane];
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (uint key_start = 0; key_start < nk; key_start += KEY_TILE) {
        for (uint index = tid * 4; index < KEY_TILE * 256; index += IDEOGRAM_QUERY_ROWS * 32 * 4) {
            const uint key = key_start + index / 256;
            const uint offset = index % 256;
            float4 key_value = 0.0f;
            float4 value = 0.0f;
            if (key < nk) {
                const uint kb = (key * heads + head) * 256 + offset;
                key_value = *(device const float4*)(k + kb);
                value = *(device const float4*)(v + kb);
            }
            *(threadgroup float4*)(staged_k + index) = key_value;
            *(threadgroup float4*)(staged_v + index) = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tile_key = 0; tile_key < min((uint)KEY_TILE, nk - key_start); ++tile_key) {
            const uint base = tile_key * 256 + lane;
            float partials[8];
            for (uint i = 0; i < 8; ++i) {
                partials[i] = simd_sum(query_values[i] * staged_k[base + i * 32]);
            }
            float correction = 0.0f;
            float probability = 0.0f;
            if (lane == 0) {
                float total = 0.0f;
                for (uint i = 0; i < 8; ++i) total += partials[i];
                const float score = total * scale, next_max = max(running_max, score);
                correction = isinf(running_max) ? 0.0f : exp(running_max - next_max);
                probability = exp(score - next_max);
                running_sum = running_sum * correction + probability;
                running_max = next_max;
            }
            correction = simd_broadcast_first(correction);
            probability = simd_broadcast_first(probability);
            for (uint i = 0; i < 8; ++i) {
                accumulators[i] = accumulators[i] * correction + probability * staged_v[base + i * 32];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inverse_sum = simd_broadcast_first(lane == 0 ? 1.0f / running_sum : 0.0f);
    if (active) {
        for (uint i = 0; i < 8; ++i) y[qb + i * 32 + lane] = accumulators[i] * inverse_sum;
    }
}
