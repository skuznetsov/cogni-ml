#include <metal_stdlib>
using namespace metal;

static inline ushort qwen4_iq4_xs_load_u16_le(
    device const uchar* bytes,
    ulong offset) {
    return ushort(bytes[offset]) | (ushort(bytes[offset + 1ul]) << 8);
}

static inline float qwen4_iq4_xs_load_f16_le(
    device const uchar* bytes,
    ulong offset) {
    return float(as_type<half>(qwen4_iq4_xs_load_u16_le(bytes, offset)));
}

// IQ4_NL's signed codebook, used by every IQ4_XS scale group.
constant int8_t qwen4_iq4_xs_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// One SIMD group computes one output channel. Each lane accumulates one
// element from each 32-value IQ4_XS group in every 256-value block, then the
// SIMD reduction produces the row dot product without materializing weights.
kernel void qwen4_iq4_xs_expert_projection(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const uint* expert_ids [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint blocks_per_row = params[0];
    const uint out_dim = params[1];
    const uint expert_count = params[2];
    const uint routes_per_input = params[3];
    const uint route = group.y;
    const uint output_channel = group.x * 4u + uint(simdgroup);
    if (output_channel >= out_dim) return;

    const ulong output_index = ulong(route) * ulong(out_dim) + ulong(output_channel);
    const uint expert_id = expert_ids[ulong(route)];
    if (expert_id >= expert_count) {
        if (lane == 0) output[output_index] = as_type<float>(0x7fc00000u);
        return;
    }

    // Weight storage is [expert][out][block], with 136 bytes per IQ4_XS
    // block. Widen before each product so large resident tensors do not wrap
    // 32-bit element or byte offsets.
    const ulong block_bytes = 136ul;
    const ulong blocks_per_row_64 = ulong(blocks_per_row);
    const ulong row_bytes = blocks_per_row_64 * block_bytes;
    const ulong expert_bytes = ulong(out_dim) * row_bytes;
    const ulong expert_base = ulong(expert_id) * expert_bytes;
    const ulong output_row_base = expert_base + ulong(output_channel) * row_bytes;

    const uint input_row = route / routes_per_input;
    const ulong input_row_base = ulong(input_row) * blocks_per_row_64 * 256ul;
    float partial = 0.0f;

    for (uint block = 0; block < blocks_per_row; ++block) {
        const ulong block_offset = output_row_base + ulong(block) * block_bytes;
        const float d = qwen4_iq4_xs_load_f16_le(weights, block_offset);
        const ushort scales_h = qwen4_iq4_xs_load_u16_le(weights, block_offset + 2ul);

        // Each 32-value group has its own signed 6-bit scale. Its first 16
        // values use packed low nibbles; its second 16 use high nibbles.
        for (uint scale_group = 0; scale_group < 8u; ++scale_group) {
            const uint scales_l_byte = uint(weights[
                block_offset + 4ul + ulong(scale_group / 2u)]);
            const uint scale_low = (scales_l_byte >> ((scale_group & 1u) * 4u)) & 0x0fu;
            const uint scale_high = (uint(scales_h) >> (scale_group * 2u)) & 0x03u;
            const int signed_scale = int(scale_low | (scale_high << 4u)) - 32;
            const float group_scale = d * float(signed_scale);

            const uint lane_in_half = uint(lane) & 0x0fu;
            const uint packed_byte = uint(weights[
                block_offset + 8ul + ulong(scale_group) * 16ul + ulong(lane_in_half)]);
            const uint code = (lane < 16u) ? (packed_byte & 0x0fu) : (packed_byte >> 4u);
            const float quantized = group_scale * float(qwen4_iq4_xs_values[code]);

            const ulong input_index = input_row_base + ulong(block) * 256ul +
                                      ulong(scale_group) * 32ul + ulong(lane);
            partial += input[input_index] * quantized;
        }
    }

    const float total = simd_sum(partial);
    if (lane == 0) output[output_index] = total;
}
