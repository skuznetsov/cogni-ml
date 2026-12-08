#include <metal_simdgroup_matrix>

// One SIMD group handles a 16-by-16 quadrant of the 32-by-32 output tile.
// Weights and inputs are staged as F32, with one Q8_0 block per weight row.
constant constexpr uint INKLING2_Q8_MATRIX_TILE = 32;
constant constexpr uint INKLING2_Q8_MATRIX_VECTORS = INKLING2_Q8_MATRIX_TILE * INKLING2_Q8_MATRIX_TILE / 4;

inline void inkling2_resident_q8_matrix_tile(
    device const block_q8_0_56* weights,
    device const float* x,
    device float* output,
    uint in_dim, uint out_dim, uint batch, uint3 group, ushort tid, ushort simd,
    threadgroup float4* weight_vectors, threadgroup float4* input_vectors,
    threadgroup float4* result_vectors, bool stage_input)
{
    constexpr uint TILE = INKLING2_Q8_MATRIX_TILE;
    const uint first_out = group.x * TILE;
    const uint first_in = group.y * TILE;
    const uint out_rows = min(out_dim - first_out, TILE);
    const uint in_rows = min(batch - first_in, TILE);
    const uint out_quadrant = 16 * (simd & 1);
    const uint in_quadrant = 16 * (simd >> 1);
    const uint blocks = in_dim / TILE;

    threadgroup float* weight_tile = (threadgroup float*)weight_vectors;
    threadgroup float* input_tile = (threadgroup float*)input_vectors;
    // Four threads stage eight adjacent values each from a weight and input row.
    const uint load_row = tid / 4;
    const uint load_col = (tid % 4) * 8;
    const bool weight_valid = load_row < out_rows;
    const bool input_valid = load_row < in_rows;
    const device block_q8_0_56* weight_row =
        weights + (size_t)(first_out + min(load_row, out_rows - 1)) * blocks;
    const device float* input_row =
        x + (size_t)(first_in + min(load_row, in_rows - 1)) * in_dim + load_col;
    simdgroup_float8x8 accum[4];
    for (uint i = 0; i < 4; ++i) {
        accum[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (uint block = 0; block < blocks; ++block) {
        if (weight_valid) {
            const device block_q8_0_56& packed = weight_row[block];
            const float scale = (float)packed.d;
            const device packed_char4* codes = (const device packed_char4*)(packed.qs + load_col);
            weight_vectors[2 * tid] = scale * float4((char4)codes[0]);
            weight_vectors[2 * tid + 1] = scale * float4((char4)codes[1]);
        } else {
            weight_vectors[2 * tid] = float4(0.0f);
            weight_vectors[2 * tid + 1] = float4(0.0f);
        }
        if (stage_input) {
            const device packed_float4* values = (const device packed_float4*)(input_row + block * TILE);
            input_vectors[2 * tid] = input_valid ? float4(values[0]) : float4(0.0f);
            input_vectors[2 * tid + 1] = input_valid ? float4(values[1]) : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k = 0; k < TILE; k += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, input_tile + in_quadrant * TILE + k, TILE);
            simdgroup_load(a1, input_tile + (in_quadrant + 8) * TILE + k, TILE);
            simdgroup_load(b0, weight_tile + out_quadrant * TILE + k, TILE, 0, true);
            simdgroup_load(b1, weight_tile + (out_quadrant + 8) * TILE + k, TILE, 0, true);
            simdgroup_multiply_accumulate(accum[0], a0, b0, accum[0]);
            simdgroup_multiply_accumulate(accum[1], a0, b1, accum[1]);
            simdgroup_multiply_accumulate(accum[2], a1, b0, accum[2]);
            simdgroup_multiply_accumulate(accum[3], a1, b1, accum[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* result_tile = (threadgroup float*)result_vectors;
    threadgroup float* quadrant = result_tile + in_quadrant * TILE + out_quadrant;
    simdgroup_store(accum[0], quadrant, TILE);
    simdgroup_store(accum[1], quadrant + 8, TILE);
    simdgroup_store(accum[2], quadrant + 8 * TILE, TILE);
    simdgroup_store(accum[3], quadrant + 8 * TILE + 8, TILE);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < in_rows * out_rows; i += 128) {
        const uint row = i / out_rows;
        const uint col = i % out_rows;
        output[(size_t)(first_in + row) * out_dim + first_out + col] = result_tile[row * TILE + col];
    }
}

kernel void inkling2_resident_gemm_q8_0_simd(
    device const block_q8_0_56* weights [[buffer(0)]],
    device const float* x              [[buffer(1)]],
    device       float* output         [[buffer(2)]],
    constant     uint&  in_dim         [[buffer(3)]],
    constant     uint&  out_dim        [[buffer(4)]],
    constant     uint&  batch          [[buffer(5)]],
    uint3  group [[threadgroup_position_in_grid]],
    ushort tid   [[thread_index_in_threadgroup]],
    ushort simd  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 weight_vectors[INKLING2_Q8_MATRIX_VECTORS];
    threadgroup float4 input_vectors[INKLING2_Q8_MATRIX_VECTORS];
    inkling2_resident_q8_matrix_tile(weights, x, output, in_dim, out_dim, batch, group, tid, simd,
                                    weight_vectors, input_vectors, input_vectors, true);
}

// Four SIMD groups per projection keep the original FP32 tile layout. The
// first four stage the shared activation panel for all eight groups.
kernel void inkling2_resident_gemm_q8_0_simd_pair(
    device const block_q8_0_56* first_weights  [[buffer(0)]],
    device const block_q8_0_56* second_weights [[buffer(1)]],
    device const float* x                     [[buffer(2)]],
    device       float* first_output          [[buffer(3)]],
    device       float* second_output         [[buffer(4)]],
    constant     uint&  in_dim                [[buffer(5)]],
    constant     uint&  out_dim               [[buffer(6)]],
    constant     uint&  batch                 [[buffer(7)]],
    uint3  group [[threadgroup_position_in_grid]],
    ushort tid   [[thread_index_in_threadgroup]],
    ushort simd  [[simdgroup_index_in_threadgroup]])
{
    threadgroup float4 weight_vectors[2 * INKLING2_Q8_MATRIX_VECTORS];
    threadgroup float4 input_vectors[INKLING2_Q8_MATRIX_VECTORS];
    const bool second = simd >= 4;
    threadgroup float4* tile = weight_vectors + (second ? INKLING2_Q8_MATRIX_VECTORS : 0);
    inkling2_resident_q8_matrix_tile(second ? second_weights : first_weights, x,
                                    second ? second_output : first_output, in_dim, out_dim, batch,
                                    group, tid % 128, simd % 4, tile, input_vectors, tile, !second);
}

// 64-row paired Q8_0 prefill candidate. Each SIMD group owns a 32x16 output
// region (eight 8x8 FP32 MMA accumulators). The two projections share the
// 64x32 activation panel while retaining distinct 32x32 weight panels.
kernel void inkling2_resident_gemm_q8_0_simd_pair64(
    device const block_q8_0_56* first_weights  [[buffer(0)]],
    device const block_q8_0_56* second_weights [[buffer(1)]],
    device const float* x                     [[buffer(2)]],
    device       float* first_output          [[buffer(3)]],
    device       float* second_output         [[buffer(4)]],
    constant     uint&  in_dim                [[buffer(5)]],
    constant     uint&  out_dim               [[buffer(6)]],
    constant     uint&  batch                 [[buffer(7)]],
    uint3  group [[threadgroup_position_in_grid]],
    ushort tid   [[thread_index_in_threadgroup]],
    ushort simd  [[simdgroup_index_in_threadgroup]])
{
    constexpr uint TILE = 32;
    constexpr uint ROW_TILE = 64;
    constexpr uint STAGING_FLOAT4S = 1024;

    // 8 KiB input followed by two independent 4 KiB weight panels. After the
    // final MMA barrier, the same 16 KiB is reused for two 8 KiB output tiles.
    threadgroup float4 staging[STAGING_FLOAT4S];
    threadgroup float4* input_vectors = staging;
    threadgroup float4* first_weight_vectors = staging + 512;
    threadgroup float4* second_weight_vectors = staging + 768;

    const uint first_out = group.x * TILE;
    const uint first_in = group.y * ROW_TILE;
    const uint out_rows = min(out_dim - first_out, TILE);
    const uint in_rows = min(batch - first_in, ROW_TILE);
    const uint blocks = in_dim / TILE;
    const bool second = simd >= 4;
    const uint local_simd = simd & 3;
    const uint row_quadrant = local_simd >> 1;
    const uint out_quadrant = 16 * (local_simd & 1);
    threadgroup float4* selected_weights = second ? second_weight_vectors : first_weight_vectors;

    // Raw 0..255 tids stage 64x32 input values exactly once per threadgroup.
    const uint input_row = tid / 4;
    const uint input_col = (tid & 3) * 8;
    const bool input_valid = input_row < in_rows;
    const device float* input_source =
        x + (size_t)(first_in + min(input_row, in_rows - 1)) * in_dim + input_col;

    // Each projection owns four SIMD groups (128 threads), each loading one
    // distinct 4 KiB Q8-decoded weight tile with its projection-local tid.
    const uint weight_tid = tid & 127;
    const uint weight_row = weight_tid / 4;
    const uint weight_col = (weight_tid & 3) * 8;
    const bool weight_valid = weight_row < out_rows;
    const device block_q8_0_56* selected_source = second ? second_weights : first_weights;
    const device block_q8_0_56* row_source =
        selected_source + (size_t)(first_out + min(weight_row, out_rows - 1)) * blocks;

    simdgroup_float8x8 accum[8];
    for (uint i = 0; i < 8; ++i) {
        accum[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (uint block = 0; block < blocks; ++block) {
        if (weight_valid) {
            const device block_q8_0_56& packed = row_source[block];
            const float scale = (float)packed.d;
            const device packed_char4* codes = (const device packed_char4*)(packed.qs + weight_col);
            selected_weights[2 * weight_tid] = scale * float4((char4)codes[0]);
            selected_weights[2 * weight_tid + 1] = scale * float4((char4)codes[1]);
        } else {
            selected_weights[2 * weight_tid] = float4(0.0f);
            selected_weights[2 * weight_tid + 1] = float4(0.0f);
        }

        const device packed_float4* values =
            (const device packed_float4*)(input_source + block * TILE);
        input_vectors[2 * tid] = input_valid ? float4(values[0]) : float4(0.0f);
        input_vectors[2 * tid + 1] = input_valid ? float4(values[1]) : float4(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float* input_tile = (threadgroup float*)input_vectors;
        threadgroup float* weight_tile = (threadgroup float*)selected_weights;
        const uint row_base = row_quadrant * 32;
        #pragma unroll
        for (uint k = 0; k < TILE; k += 8) {
            simdgroup_float8x8 a0, a1, a2, a3, b0, b1;
            simdgroup_load(a0, input_tile + (row_base + 0) * TILE + k, TILE);
            simdgroup_load(a1, input_tile + (row_base + 8) * TILE + k, TILE);
            simdgroup_load(a2, input_tile + (row_base + 16) * TILE + k, TILE);
            simdgroup_load(a3, input_tile + (row_base + 24) * TILE + k, TILE);
            simdgroup_load(b0, weight_tile + out_quadrant * TILE + k, TILE, 0, true);
            simdgroup_load(b1, weight_tile + (out_quadrant + 8) * TILE + k, TILE, 0, true);

            // Preserve each output's ascending K=0..31 FP32 MMA sequence.
            simdgroup_multiply_accumulate(accum[0], a0, b0, accum[0]);
            simdgroup_multiply_accumulate(accum[1], a0, b1, accum[1]);
            simdgroup_multiply_accumulate(accum[2], a1, b0, accum[2]);
            simdgroup_multiply_accumulate(accum[3], a1, b1, accum[3]);
            simdgroup_multiply_accumulate(accum[4], a2, b0, accum[4]);
            simdgroup_multiply_accumulate(accum[5], a2, b1, accum[5]);
            simdgroup_multiply_accumulate(accum[6], a3, b0, accum[6]);
            simdgroup_multiply_accumulate(accum[7], a3, b1, accum[7]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // All input and weight reads ended at the final loop barrier. Alias the
    // complete staging area for one 64x32 result tile per projection.
    threadgroup float* result_storage = (threadgroup float*)staging;
    threadgroup float* result_tile = result_storage + (second ? ROW_TILE * TILE : 0);
    const uint row_base = row_quadrant * 32;
    #pragma unroll
    for (uint row_fragment = 0; row_fragment < 4; ++row_fragment) {
        const uint result_row = row_base + row_fragment * 8;
        threadgroup float* quadrant = result_tile + result_row * TILE + out_quadrant;
        simdgroup_store(accum[row_fragment * 2], quadrant, TILE);
        simdgroup_store(accum[row_fragment * 2 + 1], quadrant + 8, TILE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* output = second ? second_output : first_output;
    for (uint i = weight_tid; i < in_rows * out_rows; i += 128) {
        const uint row = i / out_rows;
        const uint col = i % out_rows;
        output[(size_t)(first_in + row) * out_dim + first_out + col] =
            result_tile[row * TILE + col];
    }
}

// Full 32-token by 64-channel tile, staged in contiguous 8x8 FP32 fragments.
kernel void inkling2_resident_gemm_q8_0_blocked(
    device const block_q8_0_56* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    constexpr uint channels = 64;
    constexpr uint rows = 32;
    constexpr uint row_fragments = rows / 8u;
    constexpr uint step = 32;
    constexpr uint weights_per_thread = 16u;
    constexpr uint threads_per_channel = step / weights_per_thread;
    constexpr uint weight_vectors = weights_per_thread / 4u;
    constexpr uint matrix_dim = 8;
    constexpr uint fragment_elements = matrix_dim * matrix_dim;
    constexpr uint scratch_bytes = (channels + rows) * step * sizeof(float);
    static_assert(scratch_bytes <= 16u * 1024u, "Inkling 2 blocked Q8_0 scratch budget");
    threadgroup float weight_tiles[channels * step];
    threadgroup float input_tiles[rows * step];

    const uint first_channel = group.x * channels;
    const uint first_row = group.y * rows;
    const uint weight_row = tid / threads_per_channel;
    const uint weight_k = tid % threads_per_channel * weights_per_thread;
    const uint input_row = tid / 4u;
    const uint input_k = tid % 4u * matrix_dim;
    const uint channel_base = (simd % 2u) * 32u;
    const uint row_base = (simd / 2u) * 16u;

    const device block_q8_0_56* weight_data =
        weights + ulong(first_channel + weight_row) * (in_dim / step);
    const device float* input_data = input + ulong(first_row + input_row) * in_dim + input_k;
    threadgroup float* weight_stage = weight_tiles
        + (weight_k / matrix_dim * 8u + weight_row / matrix_dim) * fragment_elements
        + weight_row % matrix_dim;
    threadgroup float* input_stage = input_tiles
        + (input_k / matrix_dim * row_fragments + input_row / matrix_dim) * fragment_elements
        + input_row % matrix_dim * matrix_dim;

    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (uint k = 0; k < in_dim; k += step) {
        const device block_q8_0_56& block = weight_data[k / step];
        const float scale = float(block.d);
        const device packed_char4* codes =
            reinterpret_cast<device const packed_char4*>(block.qs + weight_k);
        float4 decoded[weight_vectors];
        #pragma unroll
        for (uint i = 0; i < weight_vectors; ++i) {
            decoded[i] = scale * float4(char4(codes[i]));
        }
        const device packed_float4* activations = reinterpret_cast<device const packed_float4*>(input_data + k);
        const float4 left = float4(activations[0]);
        const float4 right = float4(activations[1]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint v = 0; v < weight_vectors; ++v) {
            #pragma unroll
            for (uint lane = 0; lane < 4u; ++lane) {
                weight_stage[(v / 2u) * 8u * fragment_elements + (v % 2u * 4u + lane) * matrix_dim] =
                    decoded[v][lane];
            }
        }
        *reinterpret_cast<threadgroup packed_float4*>(input_stage) = packed_float4(left);
        *reinterpret_cast<threadgroup packed_float4*>(input_stage + 4u) = packed_float4(right);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint part = 0; part < step / matrix_dim; ++part) {
            simdgroup_float8x8 w[4], x[2];
            const threadgroup float* weight_source = weight_tiles
                + (part * 8u + channel_base / matrix_dim) * fragment_elements;
            const threadgroup float* input_source = input_tiles
                + (part * row_fragments + row_base / matrix_dim) * fragment_elements;
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(w[i], weight_source + i * fragment_elements, matrix_dim);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 2u; ++i) {
                simdgroup_load(x[i], input_source + i * fragment_elements, matrix_dim);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                simdgroup_multiply_accumulate(acc[i], x[i / 4u], w[i % 4u], acc[i]);
            }
        }
    }

    device float* dest = output + ulong(first_row + row_base) * out_dim + first_channel + channel_base;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        simdgroup_store(acc[i], dest + ulong(i / 4u * matrix_dim) * out_dim + i % 4u * matrix_dim, out_dim);
    }
}

// Full 64-row, 32-channel tiles. Share the activation panel across both
// projections, lay out operands as contiguous 8x8 fragments in K order,
// and store each disjoint result directly to its destination.
kernel void inkling2_resident_gemm_q8_0_simd_pair64_blocked(
    device const block_q8_0_56* first_weights  [[buffer(0)]],
    device const block_q8_0_56* second_weights [[buffer(1)]],
    device const float* x                     [[buffer(2)]],
    device       float* first_output          [[buffer(3)]],
    device       float* second_output         [[buffer(4)]],
    constant     uint&  in_dim                [[buffer(5)]],
    constant     uint&  out_dim               [[buffer(6)]],
    constant     uint&  batch                 [[buffer(7)]],
    uint3  group [[threadgroup_position_in_grid]],
    ushort tid   [[thread_index_in_threadgroup]],
    ushort simd  [[simdgroup_index_in_threadgroup]])
{
    constexpr uint channels = 32u;
    constexpr uint rows = 64u;
    constexpr uint step = 32u;
    constexpr uint matrix_dim = 8u;
    constexpr uint fragment_elements = matrix_dim * matrix_dim;
    constexpr uint row_fragments = rows / matrix_dim;
    constexpr uint channel_fragments = channels / matrix_dim;
    static_assert((rows + 2u * channels) * step * sizeof(float) <= 16u * 1024u);

    threadgroup float input_tiles[rows * step];
    threadgroup float weight_tiles[2][channels * step];
    const uint first_channel = group.x * channels;
    const uint first_row = group.y * rows;
    const uint projection = simd >> 2u;
    const uint local_simd = simd & 3u;
    const uint row_base = (local_simd >> 1u) * 32u;
    const uint channel_base = (local_simd & 1u) * 16u;
    const uint weight_row = (tid & 127u) / 4u;
    const uint weight_k = (tid & 3u) * matrix_dim;
    const uint input_row = tid / 4u;
    const uint input_k = weight_k;
    const uint part = weight_k / matrix_dim;

    const device block_q8_0_56* weights = projection ? second_weights : first_weights;
    const device block_q8_0_56* weight_data = weights + ulong(first_channel + weight_row) * (in_dim / step);
    const device float* input_data = x + ulong(first_row + input_row) * in_dim + input_k;
    threadgroup float* weight_tile = weight_tiles[projection];
    threadgroup float* weight_stage = weight_tile
        + (part * channel_fragments + weight_row / matrix_dim) * fragment_elements + weight_row % matrix_dim;
    threadgroup float* input_stage = input_tiles
        + (part * row_fragments + input_row / matrix_dim) * fragment_elements + input_row % matrix_dim * matrix_dim;

    simdgroup_float8x8 accum[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        accum[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (uint k = 0; k < in_dim; k += step) {
        const device block_q8_0_56& packed = weight_data[k / step];
        const float scale = float(packed.d);
        const device packed_char4* codes = reinterpret_cast<device const packed_char4*>(packed.qs + weight_k);
        const float4 weights_left = scale * float4(char4(codes[0]));
        const float4 weights_right = scale * float4(char4(codes[1]));
        const device packed_float4* activations = reinterpret_cast<device const packed_float4*>(input_data + k);
        const float4 input_left = float4(activations[0]);
        const float4 input_right = float4(activations[1]);

        // Let the previous MMA finish reading before replacing the panels.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint lane = 0; lane < 4u; ++lane) {
            weight_stage[lane * matrix_dim] = weights_left[lane];
            weight_stage[(lane + 4u) * matrix_dim] = weights_right[lane];
        }
        *reinterpret_cast<threadgroup packed_float4*>(input_stage) = packed_float4(input_left);
        *reinterpret_cast<threadgroup packed_float4*>(input_stage + 4u) = packed_float4(input_right);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint chunk = 0; chunk < step / matrix_dim; ++chunk) {
            simdgroup_float8x8 w0, w1, a0, a1, a2, a3;
            const threadgroup float* weight_source = weight_tile
                + (chunk * channel_fragments + channel_base / matrix_dim) * fragment_elements;
            const threadgroup float* input_source = input_tiles
                + (chunk * row_fragments + row_base / matrix_dim) * fragment_elements;
            simdgroup_load(w0, weight_source, matrix_dim);
            simdgroup_load(w1, weight_source + fragment_elements, matrix_dim);
            simdgroup_load(a0, input_source, matrix_dim);
            simdgroup_load(a1, input_source + fragment_elements, matrix_dim);
            simdgroup_load(a2, input_source + 2u * fragment_elements, matrix_dim);
            simdgroup_load(a3, input_source + 3u * fragment_elements, matrix_dim);
            simdgroup_multiply_accumulate(accum[0], a0, w0, accum[0]);
            simdgroup_multiply_accumulate(accum[1], a0, w1, accum[1]);
            simdgroup_multiply_accumulate(accum[2], a1, w0, accum[2]);
            simdgroup_multiply_accumulate(accum[3], a1, w1, accum[3]);
            simdgroup_multiply_accumulate(accum[4], a2, w0, accum[4]);
            simdgroup_multiply_accumulate(accum[5], a2, w1, accum[5]);
            simdgroup_multiply_accumulate(accum[6], a3, w0, accum[6]);
            simdgroup_multiply_accumulate(accum[7], a3, w1, accum[7]);
        }
    }

    device float* output = projection ? second_output : first_output;
    device float* dest = output + ulong(first_row + row_base) * out_dim + first_channel + channel_base;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        simdgroup_store(accum[i], dest + ulong(i / 2u * matrix_dim) * out_dim + i % 2u * matrix_dim, out_dim);
    }
}
