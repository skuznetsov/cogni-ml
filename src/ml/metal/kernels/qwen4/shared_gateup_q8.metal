#include <metal_stdlib>
using namespace metal;

// Paired Q8_0 projections for narrow Qwen4 decode. The shared-expert
// entry point applies SwiGLU, and the QSA entry point writes separate K/V.
//
// Arithmetic within each output projection intentionally matches
// qwen4_dense_batch_projection_q8_nr4: each lane owns one of four blocks,
// consumes the same packed four-value slice, accumulates dot products in the
// same block order, and finishes with simd_sum. One SIMD group owns one output
// row from both matrices, so the shared input slice is loaded once for gate
// and up. Four SIMD groups cover four fused output rows per threadgroup.
struct Qwen4SharedFusionQ8Block {
    half d;
    char qs[32];
};

constant uint QWEN4_SHARED_FUSION_Q8_BLOCK = 32u;
constant uint QWEN4_SHARED_FUSION_ROWS_PER_THREADGROUP = 4u;
constant uint QWEN4_SHARED_FUSION_ROWS_PER_SIMDGROUP = 1u;

template <uint Slots, bool ApplySwiGLU = true>
inline void qwen4_shared_fusion_q8_row(
    device const uint8_t* gate_raw,
    device const uint8_t* up_raw,
    device const float* input,
    device float* output,
    device float* paired_output,
    uint in_dim,
    uint out_dim,
    uint blocks,
    uint first_output,
    uint first_token,
    ushort lane)
{
    const uint vector_offset = (uint(lane) & 7u) * 4u;
    const uint block_lane = uint(lane) >> 3u;
    const size_t row_bytes = size_t(blocks) * sizeof(Qwen4SharedFusionQ8Block);
    float gate_sums[Slots];
    float up_sums[Slots];
    #pragma unroll
    for (uint slot = 0u; slot < Slots; ++slot) {
        gate_sums[slot] = 0.0f;
        up_sums[slot] = 0.0f;
    }

    for (uint first_block = 0u; first_block < blocks; first_block += 4u) {
        const uint block_index = first_block + block_lane;
        const bool block_valid = block_index < blocks;
        const uint safe_block = min(block_index, blocks - 1u);

        float4 inputs[Slots];
        #pragma unroll
        for (uint slot = 0u; slot < Slots; ++slot) {
            const uint token = first_token + slot;
            const device float* values = input + size_t(token) * size_t(in_dim) +
                size_t(safe_block) * QWEN4_SHARED_FUSION_Q8_BLOCK + vector_offset;
            inputs[slot] = float4(*(device const packed_float4*)values);
        }

        const device Qwen4SharedFusionQ8Block* gate_row =
            (device const Qwen4SharedFusionQ8Block*)(gate_raw + size_t(first_output) * row_bytes);
        const device Qwen4SharedFusionQ8Block* up_row =
            (device const Qwen4SharedFusionQ8Block*)(up_raw + size_t(first_output) * row_bytes);
        const device Qwen4SharedFusionQ8Block& gate_block = gate_row[safe_block];
        const device Qwen4SharedFusionQ8Block& up_block = up_row[safe_block];

        const device packed_char4* gate_codes_raw =
            (device const packed_char4*)(gate_block.qs + vector_offset);
        const device packed_char4* up_codes_raw =
            (device const packed_char4*)(up_block.qs + vector_offset);
        const float4 gate_codes = float4((char4)gate_codes_raw[0]);
        const float4 up_codes = float4((char4)up_codes_raw[0]);
        const float gate_scale = block_valid ? float(gate_block.d) : 0.0f;
        const float up_scale = block_valid ? float(up_block.d) : 0.0f;
        const float4 scaled_gate = gate_codes * gate_scale;
        const float4 scaled_up = up_codes * up_scale;

        #pragma unroll
        for (uint slot = 0u; slot < Slots; ++slot) {
            gate_sums[slot] += dot(inputs[slot], scaled_gate);
            up_sums[slot] += dot(inputs[slot], scaled_up);
        }
    }

    #pragma unroll
    for (uint slot = 0u; slot < Slots; ++slot) {
        const float gate = simd_sum(gate_sums[slot]);
        const float up = simd_sum(up_sums[slot]);
        if (lane == 0u) {
            const size_t index = size_t(first_token + slot) * size_t(out_dim) + first_output;
            if (ApplySwiGLU) {
                const float swish = gate / (1.0f + exp(-gate));
                output[index] = swish * up;
            } else {
                output[index] = gate;
                paired_output[index] = up;
            }
        }
    }
}

kernel void qwen4_shared_gateup_q8_swiglu_fused(
    device const uint8_t* gate_raw [[buffer(0)]],
    device const uint8_t* up_raw [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& in_dim [[buffer(4)]],
    constant uint& out_dim [[buffer(5)]],
    constant uint& tokens [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]])
{
    const uint first_output = group.x * QWEN4_SHARED_FUSION_ROWS_PER_THREADGROUP +
        uint(simdgroup) * QWEN4_SHARED_FUSION_ROWS_PER_SIMDGROUP;
    const uint first_token = group.y * 4u;
    if (first_output >= out_dim || first_token >= tokens) return;

    const uint blocks = in_dim / QWEN4_SHARED_FUSION_Q8_BLOCK;
    switch (min(tokens - first_token, 4u)) {
        case 1u:
            qwen4_shared_fusion_q8_row<1>(gate_raw, up_raw, input, output, output, in_dim, out_dim,
                blocks, first_output, first_token, lane);
            break;
        case 2u:
            qwen4_shared_fusion_q8_row<2>(gate_raw, up_raw, input, output, output, in_dim, out_dim,
                blocks, first_output, first_token, lane);
            break;
        case 3u:
            qwen4_shared_fusion_q8_row<3>(gate_raw, up_raw, input, output, output, in_dim, out_dim,
                blocks, first_output, first_token, lane);
            break;
        case 4u:
            qwen4_shared_fusion_q8_row<4>(gate_raw, up_raw, input, output, output, in_dim, out_dim,
                blocks, first_output, first_token, lane);
            break;
    }
}

// Narrow QSA K/V projections share input loads, with the same per-row
// accumulation as the separate Q8_0 projections.
kernel void qwen4_qsa_kv_q8_pair(
    device const uint8_t* key_weights [[buffer(0)]],
    device const uint8_t* value_weights [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* keys [[buffer(3)]],
    device float* values [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]])
{
    constexpr uint inputs = 2048u;
    constexpr uint outputs = 512u;
    constexpr uint blocks = inputs / 32u;
    const uint row = group * 4u + uint(simdgroup);
    if (tokens == 1u) {
        qwen4_shared_fusion_q8_row<1, false>(key_weights, value_weights, input, keys, values,
            inputs, outputs, blocks, row, 0u, lane);
    } else if (tokens == 2u) {
        qwen4_shared_fusion_q8_row<2, false>(key_weights, value_weights, input, keys, values,
            inputs, outputs, blocks, row, 0u, lane);
    }
}
