#include <metal_stdlib>
using namespace metal;

constant uint QWEN4_BATCH_SIMD_WIDTH = 32u;
constant uint QWEN4_BATCH_OUTPUTS_PER_GROUP = 4u;
constant uint QWEN4_BATCH_TOKENS_PER_GROUP = 4u;

static inline ushort qwen4_batch_load_u16_le(device const uchar* bytes, ulong offset) {
    return ushort(bytes[offset]) | (ushort(bytes[offset + 1ul]) << 8u);
}

static inline float qwen4_batch_load_f16_le(device const uchar* bytes, ulong offset) {
    return float(as_type<half>(qwen4_batch_load_u16_le(bytes, offset)));
}

static inline float qwen4_batch_load_bf16(device const uchar* bytes, ulong element_offset) {
    const ushort bits = qwen4_batch_load_u16_le(bytes, element_offset * 2ul);
    return as_type<float>(uint(bits) << 16u);
}

static inline uchar2 qwen4_batch_q5k_scale_min(
    uint sub_block,
    device const uchar* scales) {
    if (sub_block < 4u) {
        return uchar2{uchar(scales[sub_block] & 0x3fu), uchar(scales[sub_block + 4u] & 0x3fu)};
    }

    return uchar2{
        uchar((scales[sub_block + 4u] & 0x0fu) | ((scales[sub_block - 4u] >> 6u) << 4u)),
        uchar((scales[sub_block + 4u] >> 4u) | ((scales[sub_block] >> 6u) << 4u))
    };
}

// Decode one Q5_K value from the GGUF row-major weight matrix.
static inline float qwen4_batch_q5k_weight(
    device const uchar* weights, uint output_row, uint column, uint in_dim)
{
    const uint blocks_per_row = in_dim / 256u;
    const ulong block_offset =
        (ulong(output_row) * ulong(blocks_per_row) + ulong(column / 256u)) * 176ul;
    const uint within = column & 255u;
    const uint half_group = within & 63u;
    const uint sub_block = (within / 64u) * 2u + uint(half_group >= 32u);
    const uint lane = half_group & 31u;
    device const uchar* block = weights + block_offset;
    const uchar2 scale_min = qwen4_batch_q5k_scale_min(sub_block, block + 4ul);
    const uchar packed = block[48ul + ulong(sub_block / 2u) * 32ul + ulong(lane)];
    const uint low = sub_block % 2u == 0u ? uint(packed & 0x0fu) : uint(packed >> 4u);
    const uchar high_byte = block[16ul + ulong(lane)];
    const uint high = (uint(high_byte) & (1u << sub_block)) == 0u ? 0u : 16u;
    const float d = qwen4_batch_load_f16_le(block, 0ul);
    const float dmin = qwen4_batch_load_f16_le(block, 2ul);
    return d * float(scale_min.x) * float(low + high) - dmin * float(scale_min.y);
}

kernel void qwen4_dense_batch_projection_bf16(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint output_row = group.x * QWEN4_BATCH_OUTPUTS_PER_GROUP + uint(simdgroup);
    const uint first_token = group.y * QWEN4_BATCH_TOKENS_PER_GROUP;
    if (output_row >= out_dim || first_token >= tokens) return;

    float partial[QWEN4_BATCH_TOKENS_PER_GROUP] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint column = uint(lane); column < in_dim; column += QWEN4_BATCH_SIMD_WIDTH) {
        const float weight = qwen4_batch_load_bf16(weights, ulong(output_row) * in_dim + column);
        for (uint row = 0u; row < QWEN4_BATCH_TOKENS_PER_GROUP; ++row) {
            const uint token = first_token + row;
            if (token < tokens) {
                partial[row] += weight * input[ulong(token) * ulong(in_dim) + ulong(column)];
            }
        }
    }

    for (uint row = 0u; row < QWEN4_BATCH_TOKENS_PER_GROUP; ++row) {
        const uint token = first_token + row;
        if (token < tokens) {
            const float total = simd_sum(partial[row]);
            if (lane == 0u) {
                output[ulong(token) * ulong(out_dim) + ulong(output_row)] = total;
            }
        }
    }
}

// Q6_K specialization using the same block ownership and quantized SIMD
// accumulation as simd_mv_q6k_f32. Each SIMD lane decodes one block slice once
// and reuses its four scaled sums across the four token rows.
kernel void qwen4_dense_batch_projection_q6k(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint output_row = group.x * QWEN4_BATCH_OUTPUTS_PER_GROUP + uint(simdgroup);
    const uint first_token = group.y * QWEN4_BATCH_TOKENS_PER_GROUP;
    if (output_row >= out_dim || first_token >= tokens) return;

    const uint blocks_per_row = in_dim / 256u;
    const ulong row_bytes = ulong(blocks_per_row) * 210ul;
    const ushort tid = lane / 2u;
    const ushort block_lane = lane % 2u;
    const ushort input_half = tid / 8u;
    const ushort input_lane = tid % 8u;
    const ushort input_base = 4u * input_lane;
    const ushort scale_base = 8u * input_half + input_base / 16u;
    const ushort input_offset = 128u * input_half + input_base;
    const ushort ql_offset = 64u * input_half + input_base;
    const ushort qh_offset = 32u * input_half + input_base;

    const uint token0 = first_token;
    const uint token1 = first_token + 1u;
    const uint token2 = first_token + 2u;
    const uint token3 = first_token + 3u;
    const bool active0 = token0 < tokens;
    const bool active1 = token1 < tokens;
    const bool active2 = token2 < tokens;
    const bool active3 = token3 < tokens;
    float partial0 = 0.0f;
    float partial1 = 0.0f;
    float partial2 = 0.0f;
    float partial3 = 0.0f;
    for (uint block_index = block_lane; block_index < blocks_per_row; block_index += 2u) {
        device const uchar* block = weights + ulong(output_row) * row_bytes + ulong(block_index) * 210ul;
        device const uchar* ql = block + ql_offset;
        device const uchar* qh = block + 128ul + qh_offset;
        device const char* scales = (device const char*)(block + 192ul) + scale_base;
        const float d = qwen4_batch_load_f16_le(block, 208ul);
        const float scale0 = float(scales[0]);
        const float scale1 = float(scales[2]);
        const float scale2 = float(scales[4]);
        const float scale3 = float(scales[6]);

        float4 sums0 = float4{0.0f};
        float4 sums1 = float4{0.0f};
        float4 sums2 = float4{0.0f};
        float4 sums3 = float4{0.0f};
        for (ushort element = 0u; element < 4u; ++element) {
            const uchar low0 = ql[element];
            const uchar low1 = ql[32u + element];
            const uchar high = qh[element];
            const float4 quant = float4{
                float(int(uint(low0 & 0x0fu) | (uint(high & 0x03u) << 4u)) - 32),
                float(int(uint(low1 & 0x0fu) | (uint(high & 0x0cu) << 2u)) - 32),
                float(int(uint(low0 >> 4u) | uint(high & 0x30u)) - 32),
                float(int(uint(low1 >> 4u) | (uint(high & 0xc0u) >> 2u)) - 32)
            };

            const ulong column = ulong(block_index) * 256ul + ulong(input_offset) + ulong(element);
            if (active0) {
                device const float* x = input + ulong(token0) * ulong(in_dim) + column;
                sums0 += float4{x[0], x[32], x[64], x[96]} * quant;
            }
            if (active1) {
                device const float* x = input + ulong(token1) * ulong(in_dim) + column;
                sums1 += float4{x[0], x[32], x[64], x[96]} * quant;
            }
            if (active2) {
                device const float* x = input + ulong(token2) * ulong(in_dim) + column;
                sums2 += float4{x[0], x[32], x[64], x[96]} * quant;
            }
            if (active3) {
                device const float* x = input + ulong(token3) * ulong(in_dim) + column;
                sums3 += float4{x[0], x[32], x[64], x[96]} * quant;
            }
        }

        if (active0) {
            partial0 += d * (sums0.x * scale0 + sums0.y * scale1 + sums0.z * scale2 + sums0.w * scale3);
        }
        if (active1) {
            partial1 += d * (sums1.x * scale0 + sums1.y * scale1 + sums1.z * scale2 + sums1.w * scale3);
        }
        if (active2) {
            partial2 += d * (sums2.x * scale0 + sums2.y * scale1 + sums2.z * scale2 + sums2.w * scale3);
        }
        if (active3) {
            partial3 += d * (sums3.x * scale0 + sums3.y * scale1 + sums3.z * scale2 + sums3.w * scale3);
        }
    }

    if (active0) {
        const float total = simd_sum(partial0);
        if (lane == 0u) output[ulong(token0) * ulong(out_dim) + ulong(output_row)] = total;
    }
    if (active1) {
        const float total = simd_sum(partial1);
        if (lane == 0u) output[ulong(token1) * ulong(out_dim) + ulong(output_row)] = total;
    }
    if (active2) {
        const float total = simd_sum(partial2);
        if (lane == 0u) output[ulong(token2) * ulong(out_dim) + ulong(output_row)] = total;
    }
    if (active3) {
        const float total = simd_sum(partial3);
        if (lane == 0u) output[ulong(token3) * ulong(out_dim) + ulong(output_row)] = total;
    }
}
