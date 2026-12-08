#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

static inline ushort qwen4_down_load_u16_le(device const uchar* bytes, ulong offset) {
    return ushort(bytes[offset]) | (ushort(bytes[offset + 1ul]) << 8u);
}

static inline float qwen4_down_load_f16_le(device const uchar* bytes, ulong offset) {
    return float(as_type<half>(qwen4_down_load_u16_le(bytes, offset)));
}

static inline uchar2 qwen4_down_q4k_scale_min(uint sub_block, device const uchar* scales) {
    if (sub_block < 4u) {
        return uchar2{
            uchar(scales[sub_block] & 0x3fu),
            uchar(scales[sub_block + 4u] & 0x3fu)
        };
    }
    return uchar2{
        uchar((scales[sub_block + 4u] & 0x0fu) | ((scales[sub_block - 4u] >> 6u) << 4u)),
        uchar((scales[sub_block + 4u] >> 4u) | ((scales[sub_block] >> 6u) << 4u))
    };
}

static inline float qwen4_down_q4k_value(
    device const uchar* weights,
    uint expert,
    uint output_channel,
    uint k_index,
    uint blocks_per_row,
    uint output_dim) {
    const ulong row_bytes = ulong(blocks_per_row) * 144ul;
    const ulong expert_bytes = ulong(output_dim) * row_bytes;
    const uint block = k_index / 256u;
    const uint within_block = k_index & 255u;
    const uint sub_block = within_block / 32u;
    const uint lane = within_block & 31u;
    const ulong block_offset = ulong(expert) * expert_bytes +
        ulong(output_channel) * row_bytes + ulong(block) * 144ul;
    const float d = qwen4_down_load_f16_le(weights, block_offset);
    const float dmin = qwen4_down_load_f16_le(weights, block_offset + 2ul);
    const uchar2 scale_min = qwen4_down_q4k_scale_min(sub_block, weights + block_offset + 4ul);
    const ulong packed_offset = block_offset + 16ul + ulong(sub_block / 2u) * 32ul + ulong(lane);
    const uint packed = uint(weights[packed_offset]);
    const uint code = (sub_block & 1u) == 0u ? (packed & 0x0fu) : (packed >> 4u);
    return (d * float(scale_min.x)) * float(code) - dmin * float(scale_min.y);
}

kernel void qwen4_moe_mma_q4k_down(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const uint* groups [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint route_rows = 32u;
    constexpr uint outputs = 8u;
    threadgroup half input_tile[route_rows * 32u];
    threadgroup half weight_tile[outputs * 32u];
    threadgroup float result_tile[route_rows * outputs];

    const uint blocks_per_row = params[0];
    const uint output_dim = params[1];
    const uint expert_count = params[2];
    const uint route_count = params[3];
    const uint input_dim = blocks_per_row * 256u;
    constexpr uint K_TILE = 32u;
    const uint descriptor_words = route_rows + 2u;
    const device uint* descriptor = groups + ulong(group.y) * descriptor_words;
    const uint expert = descriptor[0];
    const uint count = descriptor[1];
    if (expert >= expert_count || count == 0u || count > route_rows || group.x * outputs >= output_dim) return;

    const uint first_output = group.x * outputs;
    const uint route_fragment = uint(simd);
    simdgroup_float8x8 accumulator = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (uint k_base = 0u; k_base < input_dim; k_base += K_TILE) {
        for (uint index = uint(tid); index < route_rows * K_TILE; index += 128u) {
            const uint route_slot = index / K_TILE;
            const uint k = index % K_TILE;
            half value = half(0.0f);
            if (route_slot < count && k_base + k < input_dim) {
                const uint route = descriptor[2u + route_slot];
                if (route < route_count) {
                    value = half(input[ulong(route) * ulong(input_dim) + ulong(k_base + k)]);
                }
            }
            input_tile[index] = value;
        }
        for (uint index = uint(tid); index < outputs * K_TILE; index += 128u) {
            const uint output_local = index / K_TILE;
            const uint k = index % K_TILE;
            const uint output_channel = first_output + output_local;
            const float value = output_channel < output_dim && k_base + k < input_dim
                ? qwen4_down_q4k_value(weights, expert, output_channel,
                    k_base + k, blocks_per_row, output_dim)
                : 0.0f;
            weight_tile[index] = half(value);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 activations, weights_fragment;
        for (uint k_local = 0u; k_local < K_TILE; k_local += 8u) {
            simdgroup_load(activations, input_tile + route_fragment * 8u * K_TILE + k_local,
                K_TILE);
            simdgroup_load(weights_fragment, weight_tile + k_local,
                K_TILE, 0, true);
            simdgroup_multiply_accumulate(accumulator, activations,
                weights_fragment, accumulator);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint result_offset = route_fragment * 8u * outputs;
    simdgroup_store(accumulator, result_tile + result_offset, outputs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint index = uint(tid); index < route_rows * outputs; index += 128u) {
        const uint route_slot = index / outputs;
        const uint output_local = index % outputs;
        const uint output_channel = first_output + output_local;
        if (route_slot < count && output_channel < output_dim) {
            const uint route = descriptor[2u + route_slot];
            if (route < route_count) {
                output[ulong(route) * ulong(output_dim) + ulong(output_channel)] = result_tile[index];
            }
        }
    }
}
