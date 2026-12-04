#include <metal_simdgroup_matrix>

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
            } else {
                #pragma unroll
                for (uint element = 0; element < 4; ++element) {
                    w0[element] = qwen4_batch_q5k_weight(weights, out_row, k + column + element, in_dim);
                    w1[element] = qwen4_batch_q5k_weight(weights, out_row, k + column + 4u + element, in_dim);
                }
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
