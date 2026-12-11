#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float ideogram46_bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline ushort ideogram46_bf16_bits(float value) {
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return ushort(bits >> 16u);
    }
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

// Four SIMD groups compute a 32x32 output tile. group.z selects the split
// projection, while stores interleave the three row-major projections as
// [token, Q, K, V]. BF16 weights and activations stay packed in device memory.
kernel void ideogram46_bf16_qkv_projection(
    device const ushort* q_weights [[buffer(0)]],
    device const ushort* k_weights [[buffer(1)]],
    device const ushort* v_weights [[buffer(2)]],
    device const ushort* input [[buffer(3)]],
    device ushort* output [[buffer(4)]],
    constant uint& in_dim [[buffer(5)]],
    constant uint& out_dim [[buffer(6)]],
    constant uint& tokens [[buffer(7)]],
    constant uint& q_weight_prefix [[buffer(8)]],
    constant uint& k_weight_prefix [[buffer(9)]],
    constant uint& v_weight_prefix [[buffer(10)]],
    constant uint& input_prefix [[buffer(11)]],
    constant uint& output_prefix [[buffer(12)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Tile = 32u;
    constexpr uint Threads = 128u;
    const uint first_out = group.x * Tile;
    const uint first_token = group.y * Tile;
    const uint projection = group.z;
    const uint out_count = min(out_dim - first_out, Tile);
    const uint token_count = min(tokens - first_token, Tile);
    const uint out_base = 16u * (simd & 1u);
    const uint token_base = 16u * (simd >> 1u);
    const bool active = out_base < out_count && token_base < token_count;

    device const ushort* weights = q_weights;
    uint weight_prefix = q_weight_prefix;
    if (projection == 1u) {
        weights = k_weights;
        weight_prefix = k_weight_prefix;
    } else if (projection == 2u) {
        weights = v_weights;
        weight_prefix = v_weight_prefix;
    }

    threadgroup float weights_tile[Tile * Tile];
    threadgroup float input_tile[Tile * Tile];
    const uint row = tid / 4u;
    const uint column = (tid % 4u) * 8u;
    const bool valid_weight = row < out_count;
    const bool valid_input = row < token_count;
    const ulong weight_start = ulong(weight_prefix) + ulong(first_out + row) * in_dim;
    const ulong input_start = ulong(input_prefix) + ulong(first_token + row) * in_dim;
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint panel = 0u; panel < 4u; ++panel) {
        acc[panel] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (uint k = 0u; k < in_dim; k += Tile) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint col = column + j;
            const uint slot = row * Tile + col;
            weights_tile[slot] = valid_weight
                ? ideogram46_bf16_value(weights[weight_start + k + col])
                : 0.0f;
            input_tile[slot] = valid_input
                ? ideogram46_bf16_value(input[input_start + k + col])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            #pragma unroll
            for (uint step = 0u; step < Tile; step += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, input_tile + token_base * Tile + step, Tile);
                simdgroup_load(a1, input_tile + (token_base + 8u) * Tile + step, Tile);
                simdgroup_load(b0, weights_tile + out_base * Tile + step, Tile, 0, true);
                simdgroup_load(b1, weights_tile + (out_base + 8u) * Tile + step, Tile, 0, true);
                simdgroup_multiply_accumulate(acc[0], a0, b0, acc[0]);
                simdgroup_multiply_accumulate(acc[1], a0, b1, acc[1]);
                simdgroup_multiply_accumulate(acc[2], a1, b0, acc[2]);
                simdgroup_multiply_accumulate(acc[3], a1, b1, acc[3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        threadgroup float* target = input_tile + token_base * Tile + out_base;
        simdgroup_store(acc[0], target, Tile);
        simdgroup_store(acc[1], target + 8u, Tile);
        simdgroup_store(acc[2], target + 8u * Tile, Tile);
        simdgroup_store(acc[3], target + 8u * Tile + 8u, Tile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint index = tid; index < token_count * out_count; index += Threads) {
        const uint token = index / out_count;
        const uint channel = index % out_count;
        const ulong output_index = ulong(output_prefix) +
            ulong(first_token + token) * (3ul * out_dim) +
            ulong(projection) * out_dim + first_out + channel;
        output[output_index] = ideogram46_bf16_bits(input_tile[token * Tile + channel]);
    }
}
