#include <metal_stdlib>
using namespace metal;

static inline ushort qwen4_q4_k_load_u16_le(
    device const uchar* bytes,
    ulong offset) {
    return ushort(bytes[offset]) | (ushort(bytes[offset + 1ul]) << 8);
}

static inline float qwen4_q4_k_load_f16_le(
    device const uchar* bytes,
    ulong offset) {
    return float(as_type<half>(qwen4_q4_k_load_u16_le(bytes, offset)));
}

// Decode the packed 6-bit scale and minimum for one of Q4_K's eight
// 32-value sub-blocks. This matches get_scale_min_k4_scalar in gemm_q4k.metal.
static inline uchar2 qwen4_q4_k_get_scale_min(
    uint sub_block,
    device const uchar* scales) {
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

// One SIMD group computes one output channel; its 32 lanes cover the same
// position in each Q4_K 32-value sub-block. Four SIMD groups cover four
// output channels per threadgroup, matching qwen4_iq4_xs_expert_projection.
kernel void qwen4_q4_k_expert_projection(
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

    // Q4_K blocks store [d:f16][dmin:f16][scales:12][qs:128]. Widen every
    // tensor offset before multiplication so resident buffers cannot wrap 32-bit.
    const ulong block_bytes = 144ul;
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
        const float d = qwen4_q4_k_load_f16_le(weights, block_offset);
        const float dmin = qwen4_q4_k_load_f16_le(weights, block_offset + 2ul);
        device const uchar* scales = weights + block_offset + 4ul;

        // Each scale/min pair describes 32 values. Q4_K packs each adjacent
        // pair into one 32-byte qs range: low nibbles first, then high nibbles.
        for (uint sub_block = 0; sub_block < 8u; ++sub_block) {
            const uchar2 scale_min = qwen4_q4_k_get_scale_min(sub_block, scales);
            const ulong packed_offset = block_offset + 16ul +
                                        ulong(sub_block / 2u) * 32ul + ulong(lane);
            const uint packed = uint(weights[packed_offset]);
            const uint code = (sub_block & 1u) == 0u ? (packed & 0x0fu) : (packed >> 4u);

            const float scaled = d * float(scale_min.x);
            const float minimum = dmin * float(scale_min.y);
            const float quantized = scaled * float(code) - minimum;
            const ulong input_index = input_row_base + ulong(block) * 256ul +
                                      ulong(sub_block) * 32ul + ulong(lane);
            partial += input[input_index] * quantized;
        }
    }

    const float total = simd_sum(partial);
    if (lane == 0) output[output_index] = total;
}
