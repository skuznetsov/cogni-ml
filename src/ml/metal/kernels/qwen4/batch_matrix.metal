#include <metal_simdgroup_matrix>

static inline float4 qwen4_batch_q6k_values(uchar4 low, uchar4 high, uint low_shift,
                                          uint high_shift, float scale) {
    const uint4 low_bits = (uint4(low) >> low_shift) & 15u;
    const uint4 high_bits = ((uint4(high) >> high_shift) & 3u) << 4u;
    return scale * float4(int4(low_bits | high_bits) - 32);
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

static inline float4 qwen4_batch_q5k_values(uchar4 low, uchar4 high, uint low_shift,
                                            uint high_shift, float scale, float minimum) {
    const uint4 low_bits = (uint4(low) >> low_shift) & 15u;
    const uint4 high_bits = ((uint4(high) >> high_shift) & 1u) << 4u;
    return scale * float4(low_bits | high_bits) - minimum;
}

// Four SIMD groups cover the 16x16 quadrants of a 32x32 FP32 output tile.
kernel void qwen4_dense_matrix_projection(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    constant uint& format [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    constexpr uint Tile = 32;
    constexpr uint Threads = 128;
    const uint first_out = group.x * Tile;
    const uint first_token = group.y * Tile;
    const uint out_count = min(out_dim - first_out, Tile);
    const uint token_count = min(tokens - first_token, Tile);
    const uint out_base = 16 * (simd & 1);
    const uint token_base = 16 * (simd >> 1);
    const bool active = out_base < out_count && token_base < token_count;
    // The input tile is reused for the result after the last MMA read.
    threadgroup float4 weight_panel[Tile * Tile / 4];
    threadgroup float4 input_panel[Tile * Tile / 4];
    threadgroup float* weights_tile = (threadgroup float*)weight_panel;
    threadgroup float* input_tile = (threadgroup float*)input_panel;
    const uint row = tid / 4;
    const uint column = (tid % 4) * 8;
    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (uint panel = 0; panel < 4; ++panel) {
        acc[panel] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (uint k = 0; k < in_dim; k += Tile) {
        float4 w0 = 0.0f, w1 = 0.0f;
        if (row < out_count) {
            const uint out_row = first_out + row;
            const ulong offset = ulong(out_row) * in_dim + k + column;
            if (format == 0u) {
                const device packed_float4* source = (const device packed_float4*)((device const float*)weights + offset);
                w0 = float4(source[0]);
                w1 = float4(source[1]);
            } else if (format == 1u) {
                const device ushort* source = (const device ushort*)weights + offset;
                w0 = as_type<float4>(uint4(source[0], source[1], source[2], source[3]) << 16u);
                w1 = as_type<float4>(uint4(source[4], source[5], source[6], source[7]) << 16u);
            } else if (format == 2u) {
                const ulong block_offset = ulong(out_row) * (in_dim / Tile) * 34ul + (k / Tile) * 34ul;
                const float scale = qwen4_batch_load_f16_le(weights, block_offset);
                const device packed_char4* codes = (const device packed_char4*)(weights + block_offset + 2ul + column);
                w0 = scale * float4((char4)codes[0]);
                w1 = scale * float4((char4)codes[1]);
            } else if (format == 4u) {
                const uint first = k + column;
                const uint within = first & 255u;
                const uint half_index = within / 128u;
                const uint quarter = (within / 32u) & 3u;
                const uint lane = within & 31u;
                const ulong block_offset = (ulong(out_row) * (in_dim / 256u) + first / 256u) * 210ul;
                const device uchar* block = weights + block_offset;
                // Eight adjacent values are entirely within one signed scale group.
                const device char* scales = (const device char*)(block + 192ul);
                const float scale = qwen4_batch_load_f16_le(block, 208ul) * float(scales[within / 16u]);
                const device packed_uchar4* low = (const device packed_uchar4*)(
                    block + half_index * 64u + (quarter & 1u) * 32u + lane);
                const device packed_uchar4* high = (const device packed_uchar4*)(
                    block + 128u + half_index * 32u + lane);
                const uint low_shift = (quarter / 2u) * 4u;
                const uint high_shift = quarter * 2u;
                w0 = qwen4_batch_q6k_values(uchar4(low[0]), uchar4(high[0]), low_shift, high_shift, scale);
                w1 = qwen4_batch_q6k_values(uchar4(low[1]), uchar4(high[1]), low_shift, high_shift, scale);
            } else {
                const uint first = k + column;
                const uint within = first & 255u;
                const uint sub_block = within / 32u;
                const uint lane = within & 31u;
                const ulong block_offset = (ulong(out_row) * (in_dim / 256u) + first / 256u) * 176ul;
                const device uchar* block = weights + block_offset;
                // The eight adjacent codes share a 32-value scale/minimum group.
                const uchar2 scale_min = qwen4_batch_q5k_scale_min(sub_block, block + 4ul);
                const float scale = qwen4_batch_load_f16_le(block, 0ul) * float(scale_min.x);
                const float minimum = qwen4_batch_load_f16_le(block, 2ul) * float(scale_min.y);
                const device packed_uchar4* low = (const device packed_uchar4*)(
                    block + 48u + (sub_block / 2u) * 32u + lane);
                const device packed_uchar4* high = (const device packed_uchar4*)(block + 16u + lane);
                const uint low_shift = (sub_block & 1u) * 4u;
                w0 = qwen4_batch_q5k_values(uchar4(low[0]), uchar4(high[0]), low_shift, sub_block, scale, minimum);
                w1 = qwen4_batch_q5k_values(uchar4(low[1]), uchar4(high[1]), low_shift, sub_block, scale, minimum);
            }
        }
        weight_panel[2 * tid] = w0;
        weight_panel[2 * tid + 1] = w1;
        if (row < token_count) {
            const device packed_float4* values = (const device packed_float4*)(input + ulong(first_token + row) * in_dim + k + column);
            input_panel[2 * tid] = float4(values[0]);
            input_panel[2 * tid + 1] = float4(values[1]);
        } else {
            input_panel[2 * tid] = 0.0f;
            input_panel[2 * tid + 1] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            #pragma unroll
            for (uint step = 0; step < Tile; step += 8) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, input_tile + token_base * Tile + step, Tile);
                simdgroup_load(a1, input_tile + (token_base + 8) * Tile + step, Tile);
                simdgroup_load(b0, weights_tile + out_base * Tile + step, Tile, 0, true);
                simdgroup_load(b1, weights_tile + (out_base + 8) * Tile + step, Tile, 0, true);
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
        simdgroup_store(acc[1], target + 8, Tile);
        simdgroup_store(acc[2], target + 8 * Tile, Tile);
        simdgroup_store(acc[3], target + 8 * Tile + 8, Tile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = tid; index < token_count * out_count; index += Threads) {
        const uint token = index / out_count;
        const uint channel = index % out_count;
        output[ulong(first_token + token) * out_dim + first_out + channel] = input_tile[token * Tile + channel];
    }
}
