#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant int8_t qwen4_wide_iq4_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// An IQ4_XS block has a 4-byte-aligned header and eight 32-weight
// groups. Each packed word supplies four low and four high nibbles.
static inline void qwen4_iq4xs_stage_weight_word(
    device const uint* row, threadgroup half* tile,
    uint block, uint scale_group, uint word) {
    const uint header = row[block * 34u];
    const uint scales_low = row[block * 34u + 1u];
    const uint packed = row[block * 34u + 2u + scale_group * 4u + word];
    const uint low = (scales_low >> (scale_group * 4u)) & 15u;
    const uint high = (header >> (16u + scale_group * 2u)) & 3u;
    const float scale = float(as_type<half>(ushort(header))) * float(int(low | (high << 4u)) - 32);
    const uchar4 codes = as_type<uchar4>(packed);
    for (uint i = 0u; i < 4u; ++i) {
        tile[word * 4u + i] = half(scale * float(qwen4_wide_iq4_values[codes[i] & 15u]));
        tile[word * 4u + 16u + i] = half(scale * float(qwen4_wide_iq4_values[codes[i] >> 4u]));
    }
}

// Each SIMD group owns eight routes and 32 output channels. It reuses each
// half-precision activation fragment for both projections and four output
// fragments, accumulating in FP32 before the SwiGLU epilogue.
kernel void qwen4_moe_mma_iq4xs_gate_up_w64(
    device const uchar* gate_weights [[buffer(0)]],
    device const uchar* up_weights [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device const uint* descriptors [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant uint* params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint route_rows = 32u;
    constexpr uint OUTPUTS = 64;
    constexpr uint K = 32;
    const uint blocks_per_row = params[0];
    const uint input_dim = params[1];
    const uint output_dim = params[2];
    const uint expert_count = params[3];
    const uint top_k = params[4];
    const uint descriptor = group.y * (route_rows + 2u);
    const uint expert = descriptors[descriptor];
    const uint route_count = descriptors[descriptor + 1u];
    if (expert >= expert_count || route_count == 0u || route_count > route_rows) return;

    constexpr uint stage_bytes = (route_rows + 2u * OUTPUTS) * K * sizeof(half);
    constexpr uint result_bytes = 2u * route_rows * OUTPUTS * sizeof(float);
    constexpr uint scratch_bytes = stage_bytes > result_bytes ? stage_bytes : result_bytes;
    static_assert(scratch_bytes <= 16u * 1024u, "threadgroup footprint under shader validation");
    // Reuse the operand storage after the final barrier in the K loop.
    threadgroup uint scratch[scratch_bytes / sizeof(uint)];
    threadgroup half* activation_tile = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* gate_tile = activation_tile + route_rows * K;
    threadgroup half* up_tile = gate_tile + OUTPUTS * K;

    const uint route_base = (uint(simd) / 2u) * 8u;
    const bool active = route_base < route_count;
    const uint out_base = (uint(simd) & 1u) * (OUTPUTS / 2u);
    const uint output_base = group.x * OUTPUTS;
    const ulong row_bytes = ulong(blocks_per_row) * 136ul;
    const ulong expert_bytes = ulong(output_dim) * row_bytes;
    const ulong expert_offset = ulong(expert) * expert_bytes;

    simdgroup_float8x8 gate_acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 up_acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 gate_acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 up_acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 gate_acc2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 up_acc2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 gate_acc3 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 up_acc3 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    // Stage only the rows consumed by active MMA fragments.
    constexpr uint vectors_per_row = K / 4u;
    const uint input_slot = uint(tid) / vectors_per_row;
    const uint input_k = (uint(tid) % vectors_per_row) * 4u;
    const uint active_rows = (route_count + 7u) & ~7u;
    const ulong input_offset = input_slot < route_count
        ? ulong(descriptors[descriptor + 2u + input_slot] / top_k) * ulong(input_dim)
        : 0ul;
    for (uint k_base = 0u; k_base < input_dim; k_base += K) {
        if (input_slot < active_rows) {
            half4 values = 0.0h;
            if (input_slot < route_count) {
                const device packed_float4* source = reinterpret_cast<device const packed_float4*>(
                    input + input_offset + ulong(k_base + input_k));
                values = half4(float4(*source));
            }
            threadgroup packed_half4* destination = reinterpret_cast<threadgroup packed_half4*>(
                activation_tile + input_slot * K + input_k);
            *destination = packed_half4(values);
        }

        const uint block = k_base / 256u;
        const uint scale_group = (k_base & 255u) / K;
        for (uint i = uint(tid); i < OUTPUTS * 4u; i += 256u) {
            const uint output_local = i / 4u;
            const uint output_channel = output_base + output_local;
            const uint word = i & 3u;
            threadgroup half* gate = gate_tile + output_local * K;
            threadgroup half* up = up_tile + output_local * K;
            if (output_channel < output_dim) {
                const ulong row = expert_offset + ulong(output_channel) * row_bytes;
                qwen4_iq4xs_stage_weight_word(reinterpret_cast<device const uint*>(gate_weights + row),
                                             gate, block, scale_group, word);
                qwen4_iq4xs_stage_weight_word(reinterpret_cast<device const uint*>(up_weights + row),
                                             up, block, scale_group, word);
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    gate[word * 4u + j] = gate[word * 4u + 16u + j] = 0.0h;
                    up[word * 4u + j] = up[word * 4u + 16u + j] = 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Empty SIMD groups still stage operands and reach both group barriers.
        if (active) {
            simdgroup_half8x8 activation, weight;
            for (uint k_fragment = 0u; k_fragment < K; k_fragment += 8u) {
                simdgroup_load(activation, activation_tile + route_base * K + k_fragment, K);
                simdgroup_load(weight, gate_tile + (out_base + 0u) * K + k_fragment, K, 0, true);
                simdgroup_multiply_accumulate(gate_acc0, activation, weight, gate_acc0);
                simdgroup_load(weight, up_tile + (out_base + 0u) * K + k_fragment, K, 0, true);
                simdgroup_multiply_accumulate(up_acc0, activation, weight, up_acc0);
                simdgroup_load(weight, gate_tile + (out_base + 8u) * K + k_fragment, K, 0, true);
                simdgroup_multiply_accumulate(gate_acc1, activation, weight, gate_acc1);
                simdgroup_load(weight, up_tile + (out_base + 8u) * K + k_fragment, K, 0, true);
                simdgroup_multiply_accumulate(up_acc1, activation, weight, up_acc1);
                simdgroup_load(weight, gate_tile + (out_base + 16u) * K + k_fragment, K, 0, true);
                simdgroup_multiply_accumulate(gate_acc2, activation, weight, gate_acc2);
                simdgroup_load(weight, up_tile + (out_base + 16u) * K + k_fragment, K, 0, true);
                simdgroup_multiply_accumulate(up_acc2, activation, weight, up_acc2);
                simdgroup_load(weight, gate_tile + (out_base + 24u) * K + k_fragment, K, 0, true);
                simdgroup_multiply_accumulate(gate_acc3, activation, weight, gate_acc3);
                simdgroup_load(weight, up_tile + (out_base + 24u) * K + k_fragment, K, 0, true);
                simdgroup_multiply_accumulate(up_acc3, activation, weight, up_acc3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* gate_result = reinterpret_cast<threadgroup float*>(scratch);
    threadgroup float* up_result = gate_result + route_rows * OUTPUTS;
    const uint result_offset = route_base * OUTPUTS + out_base;
    if (active) {
        simdgroup_store(gate_acc0, gate_result + result_offset + 0u, OUTPUTS);
        simdgroup_store(up_acc0, up_result + result_offset + 0u, OUTPUTS);
        simdgroup_store(gate_acc1, gate_result + result_offset + 8u, OUTPUTS);
        simdgroup_store(up_acc1, up_result + result_offset + 8u, OUTPUTS);
        simdgroup_store(gate_acc2, gate_result + result_offset + 16u, OUTPUTS);
        simdgroup_store(up_acc2, up_result + result_offset + 16u, OUTPUTS);
        simdgroup_store(gate_acc3, gate_result + result_offset + 24u, OUTPUTS);
        simdgroup_store(up_acc3, up_result + result_offset + 24u, OUTPUTS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = uint(tid); i < route_count * OUTPUTS; i += 256u) {
        const uint route_slot = i / OUTPUTS;
        const uint output_local = i % OUTPUTS;
        const uint output_channel = output_base + output_local;
        if (output_channel < output_dim) {
            const uint route = descriptors[descriptor + 2u + route_slot];
            const float gate = gate_result[i];
            const float up = up_result[i];
            output[ulong(route) * ulong(output_dim) + ulong(output_channel)] =
                (gate / (1.0f + exp(-gate))) * up;
        }
    }
}
