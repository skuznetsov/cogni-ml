#include <metal_stdlib>
using namespace metal;

#ifdef QWEN4_KV_F16
using qwen4_kv_t = half;
#define qwen4_qsa_dense_flash_gqa8_d256 qwen4_qsa_dense_flash_gqa8_d256_f16
#else
using qwen4_kv_t = float;
#endif

// Dense-prefix QSA Flash for the checkpoint's 256-wide heads and 8:1 GQA.
// A group owns one KV head and four query rows. Its eight SIMD groups map to
// that KV head's eight query heads, so each staged K/V tile is shared across
// all of them. Each SIMD group partitions its 32 lanes into four 8-lane query
// rows; each lane owns 32 channels for dot reduction and value accumulation.
kernel void qwen4_qsa_dense_flash_gqa8_d256(
    device const float *query [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const qwen4_kv_t *key_cache [[buffer(2)]],
    device const qwen4_kv_t *value_cache [[buffer(3)]],
    device float *context [[buffer(4)]],
    constant uint &first_slot [[buffer(5)]],
    constant uint &rows [[buffer(6)]],
    constant uint &n_kv_heads [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint head_dim = 256u;
    constexpr uint heads_per_kv = 8u;
    constexpr uint rows_per_group = 4u;
    constexpr uint keys_per_tile = 8u;
    constexpr uint lanes_per_row = 8u;
    constexpr uint channels_per_lane = head_dim / lanes_per_row;
    constexpr uint threads = 256u;
    const uint kv_width = n_kv_heads * head_dim;

    // Two FP32 K/V tiles occupy exactly 16 KiB of threadgroup memory.
    threadgroup float key_stage[keys_per_tile * head_dim];
    threadgroup float value_stage[keys_per_tile * head_dim];

    const uint simd = tid / 32u;
    const uint lane = tid % 32u;
    const uint row_in_group = lane / lanes_per_row;
    const uint channel_lane = lane % lanes_per_row;
    const uint query_row = group.x * rows_per_group + row_in_group;
    const bool row_valid = query_row < rows;
    const uint query_slot = first_slot + query_row;
    const uint kv_head = group.y;
    const uint head = kv_head * heads_per_kv + simd;
    const size_t query_base = ((size_t)query_row * (n_kv_heads * heads_per_kv) + head) * head_dim;

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float output_acc[channels_per_lane];
    float query_values[channels_per_lane];
    #pragma clang loop unroll(full)
    for (uint channel = 0; channel < channels_per_lane; ++channel) {
        output_acc[channel] = 0.0f;
        const uint dim = channel_lane + lanes_per_row * channel;
        query_values[channel] = row_valid ? query[query_base + dim] : 0.0f;
    }

    const uint group_row_end = min(rows, (group.x + 1u) * rows_per_group);
    const uint key_limit = first_slot + group_row_end;
    for (uint key0 = 0; key0 < key_limit; key0 += keys_per_tile) {
        for (uint item = tid; item < keys_per_tile * head_dim; item += threads) {
            const uint key_offset = item / head_dim;
            const uint channel = item % head_dim;
            const uint key_slot = key0 + key_offset;
            float key_value = 0.0f;
            float value_value = 0.0f;
            if (key_slot < key_limit) {
                const size_t cache_index = (size_t)key_slot * kv_width +
                    (size_t)kv_head * head_dim + channel;
                key_value = key_cache[cache_index];
                value_value = value_cache[cache_index];
            }
            key_stage[item] = key_value;
            value_stage[item] = value_value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint key_offset = 0; key_offset < keys_per_tile; ++key_offset) {
            const uint key_slot = key0 + key_offset;
            if (row_valid && key_slot < key_limit && key_slot <= query_slot) {
                float partial = 0.0f;
                const uint stage_base = key_offset * head_dim;
                #pragma clang loop unroll(full)
                for (uint channel = 0; channel < channels_per_lane; ++channel) {
                    const uint dim = channel_lane + lanes_per_row * channel;
                    partial += query_values[channel] * key_stage[stage_base + dim];
                }

                // Reduce within this row's eight lanes. XOR offsets never
                // cross into a neighboring query row's lane group.
                partial += simd_shuffle_xor(partial, 1u);
                partial += simd_shuffle_xor(partial, 2u);
                partial += simd_shuffle_xor(partial, 4u);
                const float score = partial / sqrt(float(head_dim));
                const float next_max = max(running_max, score);
                const float rescale = isinf(running_max) ? 0.0f : exp(running_max - next_max);
                const float weight = exp(score - next_max);
                running_sum = running_sum * rescale + weight;
                running_max = next_max;

                const uint value_base = key_offset * head_dim;
                #pragma clang loop unroll(full)
                for (uint channel = 0; channel < channels_per_lane; ++channel) {
                    const uint dim = channel_lane + lanes_per_row * channel;
                    output_acc[channel] = output_acc[channel] * rescale +
                        weight * value_stage[value_base + dim];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_valid) {
        const size_t output_base = query_base;
        #pragma clang loop unroll(full)
        for (uint channel = 0; channel < channels_per_lane; ++channel) {
            const uint dim = channel_lane + lanes_per_row * channel;
            const size_t index = output_base + dim;
            const float attended = output_acc[channel] / running_sum;
            const float gate_value = gate[index];
            const float sigmoid = gate_value >= 0.0f
                ? 1.0f / (1.0f + exp(-gate_value))
                : exp(gate_value) / (1.0f + exp(gate_value));
            context[index] = attended * sigmoid;
        }
    }
}
