#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

constant int8_t qwen4_wide_iq4_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// Unpack an aligned IQ4_XS word into the two halves of its scale group.
static inline void qwen4_iq4xs_decode_word(
    device const uint* row, uint block, uint scale_group, uint word,
    thread half4& low_values, thread half4& high_values) {
    const uint header = row[block * 34u];
    const uint scales_low = row[block * 34u + 1u];
    const uint packed = row[block * 34u + 2u + scale_group * 4u + word];
    const uint scale_low = (scales_low >> (scale_group * 4u)) & 15u;
    const uint scale_high = (header >> (16u + scale_group * 2u)) & 3u;
    const float scale = float(as_type<half>(ushort(header))) *
        float(int(scale_low | (scale_high << 4u)) - 32);
    const uchar4 codes = as_type<uchar4>(packed);
    low_values = half4(
        half(scale * float(qwen4_wide_iq4_values[codes[0] & 15u])),
        half(scale * float(qwen4_wide_iq4_values[codes[1] & 15u])),
        half(scale * float(qwen4_wide_iq4_values[codes[2] & 15u])),
        half(scale * float(qwen4_wide_iq4_values[codes[3] & 15u])));
    high_values = half4(
        half(scale * float(qwen4_wide_iq4_values[codes[0] >> 4u])),
        half(scale * float(qwen4_wide_iq4_values[codes[1] >> 4u])),
        half(scale * float(qwen4_wide_iq4_values[codes[2] >> 4u])),
        half(scale * float(qwen4_wide_iq4_values[codes[3] >> 4u])));
}

static inline uint qwen4_w64_blocked_offset(uint k, uint output) {
    return ((k / 8u) * 8u + output / 8u) * 64u + (k & 7u) * 8u + (output & 7u);
}

// Stage the next IQ4_XS words while the preceding MMA uses scratch.
// Store KxN operands as contiguous 8x8 fragments.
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
    constexpr uint OUTPUTS = 64u;
    constexpr uint K = 32u;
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

    constexpr uint vectors_per_row = K / 4u;
    const uint input_slot = uint(tid) / vectors_per_row;
    const uint input_k = (uint(tid) % vectors_per_row) * 4u;
    const uint active_rows = (route_count + 7u) & ~7u;
    const ulong input_offset = input_slot < route_count
        ? ulong(descriptors[descriptor + 2u + input_slot] / top_k) * ulong(input_dim)
        : 0ul;
    const uint weight_item = uint(tid);
    const uint output_local = weight_item / 4u;
    const uint word = weight_item & 3u;
    const uint output_channel = output_base + output_local;

    for (uint k_base = 0u; k_base < input_dim; k_base += K) {
        half4 activation_values = 0.0h;
        if (input_slot < active_rows && input_slot < route_count) {
            const device packed_float4* source = reinterpret_cast<device const packed_float4*>(
                input + input_offset + ulong(k_base + input_k));
            activation_values = half4(float4(*source));
        }

        half4 gate_low = 0.0h;
        half4 gate_high = 0.0h;
        half4 up_low = 0.0h;
        half4 up_high = 0.0h;
        if (output_channel < output_dim) {
            const uint block = k_base / 256u;
            const uint scale_group = (k_base & 255u) / K;
            const device uint* gate_row = reinterpret_cast<device const uint*>(
                gate_weights + expert_offset + ulong(output_channel) * row_bytes);
            const device uint* up_row = reinterpret_cast<device const uint*>(
                up_weights + expert_offset + ulong(output_channel) * row_bytes);
            qwen4_iq4xs_decode_word(gate_row, block, scale_group, word, gate_low, gate_high);
            qwen4_iq4xs_decode_word(up_row, block, scale_group, word, up_low, up_high);
        }

        // The previous K slice may still be reading scratch while this thread
        // fetches/dequantizes the next one. Synchronize only before overwriting.
        if (k_base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (input_slot < active_rows) {
            threadgroup packed_half4* destination = reinterpret_cast<threadgroup packed_half4*>(
                activation_tile + input_slot * K + input_k);
            *destination = packed_half4(activation_values);
        }
        if (weight_item < OUTPUTS * 4u) {
            const uint first_k = word * 4u;
            threadgroup half* gate = gate_tile;
            threadgroup half* up = up_tile;
            #pragma unroll
            for (uint lane = 0u; lane < 4u; ++lane) {
                gate[qwen4_w64_blocked_offset(first_k + lane, output_local)] = gate_low[lane];
                gate[qwen4_w64_blocked_offset(16u + first_k + lane, output_local)] = gate_high[lane];
                up[qwen4_w64_blocked_offset(first_k + lane, output_local)] = up_low[lane];
                up[qwen4_w64_blocked_offset(16u + first_k + lane, output_local)] = up_high[lane];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            simdgroup_half8x8 activation, weight;
            for (uint k_fragment = 0u; k_fragment < K; k_fragment += 8u) {
                simdgroup_load(activation, activation_tile + route_base * K + k_fragment, K);
                const uint blocked_offset = (k_fragment / 8u) * 8u * 64u + (out_base / 8u) * 64u;
                simdgroup_load(weight, gate_tile + blocked_offset + 0u * 64u, 8u);
                simdgroup_multiply_accumulate(gate_acc0, activation, weight, gate_acc0);
                simdgroup_load(weight, up_tile + blocked_offset + 0u * 64u, 8u);
                simdgroup_multiply_accumulate(up_acc0, activation, weight, up_acc0);
                simdgroup_load(weight, gate_tile + blocked_offset + 1u * 64u, 8u);
                simdgroup_multiply_accumulate(gate_acc1, activation, weight, gate_acc1);
                simdgroup_load(weight, up_tile + blocked_offset + 1u * 64u, 8u);
                simdgroup_multiply_accumulate(up_acc1, activation, weight, up_acc1);
                simdgroup_load(weight, gate_tile + blocked_offset + 2u * 64u, 8u);
                simdgroup_multiply_accumulate(gate_acc2, activation, weight, gate_acc2);
                simdgroup_load(weight, up_tile + blocked_offset + 2u * 64u, 8u);
                simdgroup_multiply_accumulate(up_acc2, activation, weight, up_acc2);
                simdgroup_load(weight, gate_tile + blocked_offset + 3u * 64u, 8u);
                simdgroup_multiply_accumulate(gate_acc3, activation, weight, gate_acc3);
                simdgroup_load(weight, up_tile + blocked_offset + 3u * 64u, 8u);
                simdgroup_multiply_accumulate(up_acc3, activation, weight, up_acc3);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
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
