#include <metal_stdlib>
using namespace metal;

static inline ushort qwen4_q5k_load_u16_le(device const uchar* bytes, ulong offset) {
    return ushort(bytes[offset]) | (ushort(bytes[offset + 1ul]) << 8u);
}

static inline float qwen4_q5k_load_f16_le(device const uchar* bytes, ulong offset) {
    return float(as_type<half>(qwen4_q5k_load_u16_le(bytes, offset)));
}

static inline uchar2 qwen4_q5k_scale_min(uint sub_block, device const uchar* scales) {
    if (sub_block < 4u) {
        return uchar2{uchar(scales[sub_block] & 0x3fu), uchar(scales[sub_block + 4u] & 0x3fu)};
    }
    return uchar2{
        uchar((scales[sub_block + 4u] & 0x0fu) | ((scales[sub_block - 4u] >> 6u) << 4u)),
        uchar((scales[sub_block + 4u] >> 4u) | ((scales[sub_block] >> 6u) << 4u))
    };
}

// Routed Q5_K matvec. Storage is [expert][output][256-value block].
// One SIMD group computes one output row, and four SIMD groups share a route.
kernel void qwen4_q5k_expert_projection(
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

    const ulong row_bytes = ulong(blocks_per_row) * 176ul;
    const ulong expert_bytes = ulong(out_dim) * row_bytes;
    const ulong output_row_base = ulong(expert_id) * expert_bytes + ulong(output_channel) * row_bytes;
    const uint input_row = route / routes_per_input;
    const ulong input_row_base = ulong(input_row) * ulong(blocks_per_row) * 256ul;
    float partial = 0.0f;

    for (uint block = 0; block < blocks_per_row; ++block) {
        const ulong block_offset = output_row_base + ulong(block) * 176ul;
        const float d = qwen4_q5k_load_f16_le(weights, block_offset);
        const float dmin = qwen4_q5k_load_f16_le(weights, block_offset + 2ul);
        device const uchar* scales = weights + block_offset + 4ul;
        device const uchar* qh = weights + block_offset + 16ul;
        device const uchar* qs = weights + block_offset + 48ul;

        // Adjacent sub-blocks share one byte of low bits. Each lane owns all eight high bits.
        const uint high_bits = qh[lane];
        const ulong input_block = input_row_base + ulong(block) * 256ul + lane;
        #pragma clang loop unroll(full)
        for (uint pair = 0; pair < 4; ++pair) {
            const uint packed = qs[pair * 32u + lane];
            const uint even = pair * 2u;
            const uint odd = even + 1u;
            const uchar2 even_scale = qwen4_q5k_scale_min(even, scales);
            const uchar2 odd_scale = qwen4_q5k_scale_min(odd, scales);
            const uint even_code = (packed & 0x0fu) + (((high_bits >> even) & 1u) << 4u);
            const uint odd_code = (packed >> 4u) + (((high_bits >> odd) & 1u) << 4u);
            const float even_weight = d * float(even_scale.x) * float(even_code) - dmin * float(even_scale.y);
            const float odd_weight = d * float(odd_scale.x) * float(odd_code) - dmin * float(odd_scale.y);
            partial += input[input_block + even * 32u] * even_weight;
            partial += input[input_block + odd * 32u] * odd_weight;
        }
    }

    const float total = simd_sum(partial);
    if (lane == 0) output[output_index] = total;
}
