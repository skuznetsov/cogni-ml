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

// Share each BF16 load across both W2 PLE rows while preserving the
// scalar GEMV column order and SIMD reduction.
kernel void qwen4_dense_bf16_pair_2048(
    device const ushort* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& out_dim [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint in_dim = 2048u;
    const uint row = group * QWEN4_BATCH_OUTPUTS_PER_GROUP + uint(simdgroup);
    if (row >= out_dim) return;
    device const ushort* w = weights + row * in_dim + uint(lane);
    device const float* x = input + uint(lane);
    float first = 0.0f;
    float second = 0.0f;
    for (uint k = 0u; k < in_dim; k += QWEN4_BATCH_SIMD_WIDTH) {
        const float weight = as_type<float>(uint(w[k]) << 16u);
        first += weight * x[k];
        second += weight * x[k + in_dim];
    }
    first = simd_sum(first);
    second = simd_sum(second);
    if (lane == 0u) {
        output[row] = first;
        output[row + out_dim] = second;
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

// Partial dots for two tokens sharing one Q6_K block per output row.
inline float2 qwen4_q6k_pair_partials(device const uchar* weights,
                                       device const float* input,
                                       uint output_row, ushort tid) {
    const ushort input_half = tid / 8u;
    const ushort input_lane = tid % 8u;
    const ushort input_base = 4u * input_lane;
    const ushort scale_base = 8u * input_half + input_base / 16u;
    const ushort input_offset = 128u * input_half + input_base;
    const ushort ql_offset = 64u * input_half + input_base;
    const ushort qh_offset = 32u * input_half + input_base;

    device const uchar* block = weights + ulong(output_row) * 210ul;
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

        const ulong column = ulong(input_offset) + ulong(element);
        device const float* x0 = input + column;
        device const float* x1 = x0 + 256ul;
        sums0 += float4{x0[0], x0[32], x0[64], x0[96]} * quant;
        sums1 += float4{x1[0], x1[32], x1[64], x1[96]} * quant;
    }
    const float partial0 = 0.0f + d * (sums0.x * scale0 + sums0.y * scale1 + sums0.z * scale2 + sums0.w * scale3);
    const float partial1 = 0.0f + d * (sums1.x * scale0 + sums1.y * scale1 + sums1.z * scale2 + sums1.w * scale3);
    return float2{partial0, partial1};
}

// mHC up projections during target verification use one Q6_K block per
// output row and two token rows. Keep the generic kernel's even-lane
// accumulation and SIMD reduction order while sharing the weights across
// exactly two accumulators.
kernel void qwen4_dense_batch_projection_q6k_pair(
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
    if (output_row >= out_dim || tokens != 2u || in_dim != 256u) return;

    const float2 partial = (lane & 1u) == 0u
        ? qwen4_q6k_pair_partials(weights, input, output_row, lane / 2u)
        : float2{0.0f};
    const float total0 = simd_sum(partial.x);
    const float total1 = simd_sum(partial.y);
    if (lane == 0u) {
        output[output_row] = total0;
        output[ulong(out_dim) + output_row] = total1;
    }
}

// Fill the idle odd lanes with a second output row. Move its partials to
// the even lanes before the reductions to preserve the reference sum order.
kernel void qwen4_dense_batch_projection_q6k_pair_rows(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    if (tokens != 2u || in_dim != 256u || out_dim != 8192u) return;

    const uint output_pair = group.x * (2u * QWEN4_BATCH_OUTPUTS_PER_GROUP) + uint(simdgroup) * 2u;
    const ushort row_in_pair = lane & 1u;
    const float2 partial = qwen4_q6k_pair_partials(weights, input, output_pair + row_in_pair, lane / 2u);
    const float neighbor0 = simd_shuffle_down(partial.x, 1);
    const float neighbor1 = simd_shuffle_down(partial.y, 1);
    const bool even_lane = row_in_pair == 0u;
    const float row0_total0 = simd_sum(even_lane ? partial.x : 0.0f);
    const float row1_total0 = simd_sum(even_lane ? neighbor0 : 0.0f);
    const float row0_total1 = simd_sum(even_lane ? partial.y : 0.0f);
    const float row1_total1 = simd_sum(even_lane ? neighbor1 : 0.0f);
    if (lane == 0u) {
        output[output_pair] = row0_total0;
        output[output_pair + 1u] = row1_total0;
        output[ulong(out_dim) + output_pair] = row0_total1;
        output[ulong(out_dim) + output_pair + 1ul] = row1_total1;
    }
}

// Each SIMD group projects one stream for the same two channels.
// Keep the stock paired-row reductions and mix the four streams in order.
kernel void qwen4_mhc_q6k_up_mix_w2(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* normalized [[buffer(2)]],
    device float* mixed [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    ushort thread_id [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort stream [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 gates[4];
    const uint first_channel = group * 2u;
    const ushort row_in_pair = lane & 1u;
    const uint weight_row = uint(stream) * 2048u + first_channel + row_in_pair;
    const float2 partial = qwen4_q6k_pair_partials(weights, input, weight_row, lane / 2u);
    const float neighbor0 = simd_shuffle_down(partial.x, 1);
    const float neighbor1 = simd_shuffle_down(partial.y, 1);
    const bool even_lane = row_in_pair == 0u;
    const float row0_total0 = simd_sum(even_lane ? partial.x : 0.0f);
    const float row1_total0 = simd_sum(even_lane ? neighbor0 : 0.0f);
    const float row0_total1 = simd_sum(even_lane ? partial.y : 0.0f);
    const float row1_total1 = simd_sum(even_lane ? neighbor1 : 0.0f);
    if (lane == 0u) gates[stream] = float4{row0_total0, row1_total0, row0_total1, row1_total1};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_id < 4u) {
        const uint token = uint(thread_id) / 2u;
        const uint channel = first_channel + (uint(thread_id) & 1u);
        float sum = 0.0f;
        for (uint plane = 0u; plane < 4u; ++plane) {
            const uint index = token * 8192u + plane * 2048u + channel;
            const float gate = 1.0f / (1.0f + exp(-gates[plane][thread_id]));
            sum += normalized[index] * gate;
        }
        mixed[token * 2048u + channel] = sum / 4.0f;
    }
}
