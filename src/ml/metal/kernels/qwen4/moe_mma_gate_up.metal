#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant int8_t qwen4_wide_iq4_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

static inline ushort qwen4_wide_load_u16_le(device const uchar* bytes, ulong offset) {
    return ushort(bytes[offset]) | (ushort(bytes[offset + 1ul]) << 8u);
}

static inline half qwen4_wide_iq4_xs_half(
    device const uchar* weights,
    ulong row_offset,
    uint k_index) {
    const uint block = k_index / 256u;
    const uint within_block = k_index & 255u;
    const uint scale_group = within_block / 32u;
    const uint lane = within_block & 31u;
    const ulong block_offset = row_offset + ulong(block) * 136ul;
    const float d = float(as_type<half>(qwen4_wide_load_u16_le(weights, block_offset)));
    const ushort scales_h = qwen4_wide_load_u16_le(weights, block_offset + 2ul);
    const uint packed_scales = uint(weights[block_offset + 4ul + ulong(scale_group / 2u)]);
    const uint scale_low = (packed_scales >> ((scale_group & 1u) * 4u)) & 0x0fu;
    const uint scale_high = (uint(scales_h) >> (scale_group * 2u)) & 0x03u;
    const int scale = int(scale_low | (scale_high << 4u)) - 32;
    const uint packed = uint(weights[
        block_offset + 8ul + ulong(scale_group) * 16ul + ulong(lane & 15u)]);
    const uint code = lane < 16u ? packed & 0x0fu : packed >> 4u;
    return half(d * float(scale) * float(qwen4_wide_iq4_values[code]));
}

// One tile reuses each half-staged activation and gate/up weight fragment for
// two output halves. FP32 accumulators preserve the matrix accumulator format;
// only operands are rounded to half before the MMA.
kernel void qwen4_moe_mma_iq4xs_gate_up(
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
    constexpr uint OUTPUTS = 16;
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

    threadgroup half activation_tile[32u * K];
    threadgroup half gate_tile[OUTPUTS * K];
    threadgroup half up_tile[OUTPUTS * K];
    threadgroup float gate_result[32u * OUTPUTS];
    threadgroup float up_result[32u * OUTPUTS];

    const uint out_half = uint(simd) & 1u;
    const uint route_half = uint(simd) >> 1u;
    const uint route_base = route_half * 16u;
    const uint output_base = group.x * OUTPUTS;
    const ulong row_bytes = ulong(blocks_per_row) * 136ul;
    const ulong expert_bytes = ulong(output_dim) * row_bytes;
    const ulong gate_expert = ulong(expert) * expert_bytes;
    const ulong up_expert = ulong(expert) * expert_bytes;

    simdgroup_float8x8 gate_acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 gate_acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 up_acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 up_acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (uint k_base = 0u; k_base < input_dim; k_base += K) {
        for (uint i = uint(tid); i < route_rows * K; i += 128u) {
            const uint route_slot = i / K;
            const uint k = i % K;
            half value = 0.0h;
            if (route_slot < route_count) {
                const uint route = descriptors[descriptor + 2u + route_slot];
                const uint token = route / top_k;
                value = half(input[ulong(token) * ulong(input_dim) + ulong(k_base + k)]);
            }
            activation_tile[i] = value;
        }

        for (uint i = uint(tid); i < OUTPUTS * K; i += 128u) {
            const uint output_local = i / K;
            const uint k = i % K;
            const uint output_channel = output_base + output_local;
            half gate_value = 0.0h;
            half up_value = 0.0h;
            if (output_channel < output_dim) {
                const ulong gate_row = gate_expert + ulong(output_channel) * row_bytes;
                const ulong up_row = up_expert + ulong(output_channel) * row_bytes;
                gate_value = qwen4_wide_iq4_xs_half(gate_weights, gate_row, k_base + k);
                up_value = qwen4_wide_iq4_xs_half(up_weights, up_row, k_base + k);
            }
            gate_tile[i] = gate_value;
            up_tile[i] = up_value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 a, gate_b, up_b;
        const uint weight_offset = out_half * 8u * K;
        for (uint k_fragment = 0u; k_fragment < K; k_fragment += 8u) {
            simdgroup_load(gate_b, gate_tile + weight_offset + k_fragment, K, 0, true);
            simdgroup_load(up_b, up_tile + weight_offset + k_fragment, K, 0, true);
            simdgroup_load(a, activation_tile + route_base * K + k_fragment, K);
            simdgroup_multiply_accumulate(gate_acc0, a, gate_b, gate_acc0);
            simdgroup_multiply_accumulate(up_acc0, a, up_b, up_acc0);

            simdgroup_load(a, activation_tile + (route_base + 8u) * K + k_fragment, K);
            simdgroup_multiply_accumulate(gate_acc1, a, gate_b, gate_acc1);
            simdgroup_multiply_accumulate(up_acc1, a, up_b, up_acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint result_offset = route_base * OUTPUTS + out_half * 8u;
    simdgroup_store(gate_acc0, gate_result + result_offset, OUTPUTS);
    simdgroup_store(up_acc0, up_result + result_offset, OUTPUTS);
    simdgroup_store(gate_acc1, gate_result + result_offset + 8u * OUTPUTS, OUTPUTS);
    simdgroup_store(up_acc1, up_result + result_offset + 8u * OUTPUTS, OUTPUTS);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = uint(tid); i < route_count * OUTPUTS; i += 128u) {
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
