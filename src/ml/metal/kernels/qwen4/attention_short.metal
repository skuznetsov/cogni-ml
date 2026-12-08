#include <metal_stdlib>
using namespace metal;

#ifdef QWEN4_KV_F16
using qwen4_kv_t = half;
#define qwen4_qsa_dense_short_gqa8_d256 qwen4_qsa_dense_short_gqa8_d256_f16
#else
using qwen4_kv_t = float;
#endif

// Short-query dense QSA attention. One threadgroup owns one (query row, query
// head); its eight SIMD groups split the causal cache slots. Each SIMD group
// keeps an independent online-softmax state, then the full threadgroup merges
// those states with a stable max/sum reduction.
kernel void qwen4_qsa_dense_short_gqa8_d256(
    device const float *query [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const qwen4_kv_t *key_cache [[buffer(2)]],
    device const qwen4_kv_t *value_cache [[buffer(3)]],
    device float *context [[buffer(4)]],
    constant uint &first_slot [[buffer(5)]],
    constant uint &dense_rows [[buffer(6)]],
    constant uint &n_kv_heads [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint head_dim = 256u;
    constexpr uint heads_per_kv = 8u;
    constexpr uint simd_width = 32u;
    constexpr uint simd_groups = 8u;
    constexpr float score_scale = 1.0f / 16.0f;

    // Eight FP32 partial vectors plus their softmax statistics use 8,256 bytes.
    threadgroup float partial_values[simd_groups * head_dim];
    threadgroup float partial_max[simd_groups];
    threadgroup float partial_sum[simd_groups];

    const uint row = group.x;
    const uint head = group.y;
    const uint simd = tid / simd_width;
    const uint lane = tid % simd_width;
    if (row >= dense_rows || dense_rows == 0u || dense_rows > 3u ||
        n_kv_heads == 0u || head / heads_per_kv >= n_kv_heads) {
        return;
    }

    const uint kv_head = head / heads_per_kv;
    const uint query_heads = n_kv_heads * heads_per_kv;
    const uint kv_width = n_kv_heads * head_dim;
    const size_t query_base = ((size_t)row * query_heads + head) * head_dim;
    const size_t cache_head_base = (size_t)kv_head * head_dim;
    const uint last_slot = first_slot + row;

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float query_values[head_dim / simd_width];
    float output_acc[head_dim / simd_width];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < head_dim / simd_width; ++i) {
        query_values[i] = query[query_base + lane + i * simd_width];
        output_acc[i] = 0.0f;
    }

    // The past prefix starts at cache slot zero. Row r additionally sees all
    // newly appended slots through first_slot + r, inclusive.
    for (uint key_slot = simd; key_slot <= last_slot; key_slot += simd_groups) {
        const size_t key_base = (size_t)key_slot * kv_width + cache_head_base;
        float dot_partial = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < head_dim / simd_width; ++i) {
            const uint dim = lane + i * simd_width;
            dot_partial += query_values[i] * key_cache[key_base + dim];
        }
        const float score = simd_sum(dot_partial) * score_scale;
        const float next_max = max(running_max, score);
        const float rescale = isinf(running_max) ? 0.0f : exp(running_max - next_max);
        const float weight = exp(score - next_max);
        running_sum = running_sum * rescale + weight;
        running_max = next_max;

        const size_t value_base = (size_t)key_slot * kv_width + cache_head_base;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < head_dim / simd_width; ++i) {
            const uint dim = lane + i * simd_width;
            output_acc[i] = output_acc[i] * rescale + weight * value_cache[value_base + dim];
        }
    }

    // Every lane owns eight distinct dimensions in its SIMD group's partial.
    #pragma clang loop unroll(full)
    for (uint i = 0; i < head_dim / simd_width; ++i) {
        const uint dim = lane + i * simd_width;
        partial_values[simd * head_dim + dim] = output_acc[i];
    }
    if (lane == 0u) {
        partial_max[simd] = running_max;
        partial_sum[simd] = running_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each thread reduces one output dimension. Repeating the eight-element
    // scalar softmax merge keeps scratch bounded and avoids another pass.
    const uint dim = tid;
    float merged_max = -INFINITY;
    for (uint part = 0; part < simd_groups; ++part) {
        merged_max = max(merged_max, partial_max[part]);
    }
    float merged_sum = 0.0f;
    for (uint part = 0; part < simd_groups; ++part) {
        merged_sum += exp(partial_max[part] - merged_max) * partial_sum[part];
    }
    float merged_value = 0.0f;
    for (uint part = 0; part < simd_groups; ++part) {
        merged_value += exp(partial_max[part] - merged_max) *
            partial_values[part * head_dim + dim];
    }

    const size_t output_index = query_base + dim;
    const float attended = merged_value / merged_sum;
    const float gate_value = gate[output_index];
    const float sigmoid = gate_value >= 0.0f
        ? 1.0f / (1.0f + exp(-gate_value))
        : exp(gate_value) / (1.0f + exp(gate_value));
    context[output_index] = attended * sigmoid;
}
