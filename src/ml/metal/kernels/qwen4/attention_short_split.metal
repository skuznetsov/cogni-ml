#include <metal_stdlib>
using namespace metal;

constant uint qsa_head_dim = 256u;
constant uint qsa_part_stride = qsa_head_dim + 2u;
#ifdef QWEN4_KV_F16
using qsa_kv_t = half;
#else
using qsa_kv_t = float;
#endif

#if defined(QWEN4_SPARSE_CONTEXT) && defined(QWEN4_KV_F16)
#define qwen4_qsa_dense_split_gqa8_d256 qwen4_qsa_sparse_split_gqa8_d256_f16
#elif defined(QWEN4_SPARSE_CONTEXT)
#define qwen4_qsa_dense_split_gqa8_d256 qwen4_qsa_sparse_split_gqa8_d256
#elif defined(QWEN4_KV_F16)
#define qwen4_qsa_dense_split_gqa8_d256 qwen4_qsa_dense_split_gqa8_d256_f16
#endif

// A group shares a KV tile across the eight query heads. Distinct groups
// evaluate disjoint contiguous partitions of each row's causal prefix.
kernel void qwen4_qsa_dense_split_gqa8_d256(
    device const float *query [[buffer(0)]],
    device const qsa_kv_t *key [[buffer(1)]],
    device const qsa_kv_t *value [[buffer(2)]],
    device float *partials [[buffer(3)]],
    constant uint &first_slot [[buffer(4)]],
    constant uint &kv_heads [[buffer(5)]],
    constant uint &part_count [[buffer(6)]],
#ifdef QWEN4_SPARSE_CONTEXT
    device const uint *selected_tokens [[buffer(7)]],
    constant uint &top_tokens [[buffer(8)]],
    constant uint &compress_ratio [[buffer(9)]],
#endif
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort subgroup [[simdgroup_index_in_threadgroup]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint cache_tile = 8u;
    static_assert(2u * cache_tile * 256u * sizeof(qsa_kv_t) <= 16u * 1024u,
                  "Qwen4 split attention threadgroup budget");
    threadgroup qsa_kv_t shared_keys[cache_tile][256];
    threadgroup qsa_kv_t shared_values[cache_tile][256];

    const uint row = group.x;
    const uint head = group.y * 8u + subgroup;
    const uint head_count = 8u * kv_heads;
    const uint kv_width = kv_heads * qsa_head_dim;
    const uint part = group.z;
    const uint causal_count = first_slot + row + 1;
#ifdef QWEN4_SPARSE_CONTEXT
    const uint total = top_tokens + causal_count % compress_ratio;
    selected_tokens += (size_t)row * (top_tokens + compress_ratio - 1u);
#else
    const uint total = causal_count;
#endif
    const uint start = total * part / part_count;
    const uint end = total * (part + 1) / part_count;
    const size_t query_base = ((size_t)row * head_count + head) * qsa_head_dim;
    const size_t head_base = (size_t)group.y * qsa_head_dim;
    float maximum = -INFINITY;
    float sum = 0.0f;
    float query_registers[8], output[8];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
        query_registers[i] = query[query_base + lane + 32u * i];
        output[i] = 0.0f;
    }

    for (uint base = start; base < end; base += cache_tile) {
        const uint valid = min(cache_tile, end - base);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < cache_tile; ++i) {
            if (i < valid) {
#ifdef QWEN4_SPARSE_CONTEXT
                const uint slot = selected_tokens[base + i];
#else
                const uint slot = base + i;
#endif
                const size_t source = (size_t)slot * kv_width + head_base + tid;
                shared_keys[i][tid] = key[source];
                shared_values[i][tid] = value[source];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < valid; ++i) {
            float dot = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                dot += query_registers[j] * shared_keys[i][lane + 32u * j];
            }
            const float score = simd_sum(dot) * (1.0f / 16.0f);
            const float next_max = max(maximum, score);
            const float rescale = isinf(maximum) ? 0.0f : exp(maximum - next_max);
            const float weight = exp(score - next_max);
            sum = sum * rescale + weight;
            maximum = next_max;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8u; ++j) {
                output[j] = output[j] * rescale + weight * shared_values[i][lane + 32u * j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t offset = (((size_t)row * head_count + head) * part_count + part) * qsa_part_stride;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 8u; ++i) {
        partials[offset + lane + 32u * i] = output[i];
    }
    if (lane == 0u) {
        partials[offset + qsa_head_dim] = maximum;
        partials[offset + qsa_head_dim + 1u] = sum;
    }
}

// Merge the online softmax partials before applying the query gate.
kernel void qwen4_qsa_dense_split_merge(
    device const float *partials [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device float *context [[buffer(2)]],
    constant uint &heads [[buffer(3)]],
    constant uint &part_count [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort dim [[thread_index_in_threadgroup]]) {
    threadgroup float coefficients[32];
    const size_t head = (size_t)group.x * heads + group.y;
    const size_t base = head * part_count * qsa_part_stride;
    if (dim < 32u) {
        const size_t stats = base + dim * qsa_part_stride + qsa_head_dim;
        const bool valid = dim < part_count;
        const float maximum = valid ? partials[stats] : -INFINITY;
        const float merged_max = simd_max(maximum);
        const float weight = valid ? exp(maximum - merged_max) : 0.0f;
        const float sum = valid ? partials[stats + 1u] : 0.0f;
        coefficients[dim] = weight / simd_sum(weight * sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float val = 0.0f;
    for (uint part = 0; part < part_count; ++part) {
        val += coefficients[part] * partials[base + part * qsa_part_stride + dim];
    }
    const size_t index = head * qsa_head_dim + dim;
    const float gate_value = gate[index];
    const float sigmoid = gate_value >= 0.0f
        ? 1.0f / (1.0f + exp(-gate_value))
        : exp(gate_value) / (1.0f + exp(gate_value));
    context[index] = val * sigmoid;
}
