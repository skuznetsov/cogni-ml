// Direct token tile adapted from the Inkling 2 Q8_0 projection. Each lane
// preserves the scalar K order and shares weights across up to four tokens.
constant uint QWEN4_Q8_BLOCK = 32;
struct Qwen4Q8Block {
    half d;
    char qs[QWEN4_Q8_BLOCK];
};

template <uint Rows>
inline void qwen4_dense_q8_rows(
    device const Qwen4Q8Block* weights, device const float* x,
    device float* y, uint in_dim, uint out_dim, uint blocks, ushort lane)
{
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    for (uint ib = 0; ib < blocks; ++ib) {
        const float scale = (float)weights[ib].d;
        const float quant = (float)weights[ib].qs[lane];
        const uint k = ib * QWEN4_Q8_BLOCK + lane;
        sum0 += scale * x[k] * quant;
        if (Rows >= 2) sum1 += scale * x[(size_t)in_dim + k] * quant;
        if (Rows >= 3) sum2 += scale * x[2 * (size_t)in_dim + k] * quant;
        if (Rows == 4) sum3 += scale * x[3 * (size_t)in_dim + k] * quant;
    }

    const float total0 = simd_sum(sum0);
    const float total1 = Rows >= 2 ? simd_sum(sum1) : 0.0f;
    const float total2 = Rows >= 3 ? simd_sum(sum2) : 0.0f;
    const float total3 = Rows == 4 ? simd_sum(sum3) : 0.0f;
    if (lane == 0) {
        y[0] = total0;
        if (Rows >= 2) y[out_dim] = total1;
        if (Rows >= 3) y[2 * (size_t)out_dim] = total2;
        if (Rows == 4) y[3 * (size_t)out_dim] = total3;
    }
}

kernel void qwen4_dense_batch_projection_q8(
    device const uint8_t* w_raw     [[buffer(0)]],
    device const float*   x         [[buffer(1)]],
    device       float*   output    [[buffer(2)]],
    constant     uint&    in_dim    [[buffer(3)]],
    constant     uint&    out_dim   [[buffer(4)]],
    constant     uint&    batch     [[buffer(5)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const uint nb = in_dim / QWEN4_Q8_BLOCK;
    const uint row = tgpig.x * QWEN4_BATCH_TOKENS_PER_GROUP + (uint)sgitg;
    const uint first_batch = tgpig.y * QWEN4_BATCH_TOKENS_PER_GROUP;
    if (row >= out_dim || first_batch >= batch) return;

    device const Qwen4Q8Block* weights =
        (device const Qwen4Q8Block*)w_raw + (size_t)row * nb;
    device const float* input_tile = x + (size_t)first_batch * in_dim;
    device float* output_tile = output + (size_t)first_batch * out_dim + row;
    switch (min(batch - first_batch, QWEN4_BATCH_TOKENS_PER_GROUP)) {
        case 1: qwen4_dense_q8_rows<1>(weights, input_tile, output_tile, in_dim, out_dim, nb, tiisg); break;
        case 2: qwen4_dense_q8_rows<2>(weights, input_tile, output_tile, in_dim, out_dim, nb, tiisg); break;
        case 3: qwen4_dense_q8_rows<3>(weights, input_tile, output_tile, in_dim, out_dim, nb, tiisg); break;
        case 4: qwen4_dense_q8_rows<4>(weights, input_tile, output_tile, in_dim, out_dim, nb, tiisg); break;
    }
}

constant uint QWEN4_Q8_NR4_OUTPUTS_PER_THREADGROUP = 16u;
constant uint QWEN4_Q8_NR4_OUTPUTS_PER_SIMDGROUP = 4u;

// A SIMD group owns four adjacent output rows. Each lane consumes one
// packed four-value slice from one of four Q8 blocks per iteration. The
// block selector is lane >> 3 and the packed-vector selector is lane & 7,
// so the 32 lanes cover 4 * 8 * 4 = 128 K values before simd_sum.
template <uint Slots>
inline void qwen4_dense_q8_nr4_slots(
    device const uint8_t* w_raw,
    device const float* x,
    device float* output,
    uint in_dim,
    uint out_dim,
    uint blocks,
    uint first_output,
    uint first_token,
    ushort lane)
{
    const uint rows = min(QWEN4_Q8_NR4_OUTPUTS_PER_SIMDGROUP, out_dim - first_output);
    const size_t row_bytes = size_t(blocks) * sizeof(Qwen4Q8Block);
    const uint vector_offset = (uint(lane) & 7u) * 4u;
    const uint block_lane = uint(lane) >> 3u;

    // Specializing Slots makes the batch tail's accumulator footprint
    // explicit: one through four live token rows, with no inactive sums.
    float sums[QWEN4_Q8_NR4_OUTPUTS_PER_SIMDGROUP][Slots];
    #pragma unroll
    for (uint row = 0u; row < QWEN4_Q8_NR4_OUTPUTS_PER_SIMDGROUP; ++row) {
        #pragma unroll
        for (uint slot = 0u; slot < Slots; ++slot) {
            sums[row][slot] = 0.0f;
        }
    }

    for (uint first_block = 0u; first_block < blocks; first_block += 4u) {
        const uint block_index = first_block + block_lane;
        const bool block_valid = block_index < blocks;
        const uint safe_block = min(block_index, blocks - 1u);

        float4 inputs[Slots];
        #pragma unroll
        for (uint slot = 0u; slot < Slots; ++slot) {
            const uint token = first_token + slot;
            const device float* input_values = x + size_t(token) * size_t(in_dim) +
                size_t(safe_block) * QWEN4_Q8_BLOCK + vector_offset;
            const device packed_float4* packed_input =
                (device const packed_float4*)input_values;
            inputs[slot] = float4(packed_input[0]);
        }

        float4 scaled_weights[QWEN4_Q8_NR4_OUTPUTS_PER_SIMDGROUP];
        #pragma unroll
        for (uint row = 0u; row < QWEN4_Q8_NR4_OUTPUTS_PER_SIMDGROUP; ++row) {
            // Clamp inactive rows to a valid row for safe address formation;
            // their sums and stores are skipped below.
            const uint output_row = first_output + min(row, rows - 1u);
            const device Qwen4Q8Block* weight_row =
                (device const Qwen4Q8Block*)(w_raw + size_t(output_row) * row_bytes);
            const device Qwen4Q8Block& block = weight_row[safe_block];
            // qs + vector_offset is always within the 32-byte payload. The
            // packed_char4 load is four bytes at offsets 0,4,...,28, even
            // though successive Q8 blocks are only 34 bytes apart.
            const device packed_char4* packed_codes =
                (device const packed_char4*)(block.qs + vector_offset);
            const float4 codes = float4((char4)packed_codes[0]);
            const float scale = block_valid ? float(block.d) : 0.0f;
            scaled_weights[row] = codes * scale;
        }

        #pragma unroll
        for (uint row = 0u; row < QWEN4_Q8_NR4_OUTPUTS_PER_SIMDGROUP; ++row) {
            if (row < rows) {
                #pragma unroll
                for (uint slot = 0u; slot < Slots; ++slot) {
                    sums[row][slot] += dot(inputs[slot], scaled_weights[row]);
                }
            }
        }
    }

    device float* output_tile = output + size_t(first_token) * size_t(out_dim) + first_output;
    #pragma unroll
    for (uint row = 0u; row < QWEN4_Q8_NR4_OUTPUTS_PER_SIMDGROUP; ++row) {
        if (row < rows) {
            #pragma unroll
            for (uint slot = 0u; slot < Slots; ++slot) {
                const float total = simd_sum(sums[row][slot]);
                if (lane == 0u) {
                    output_tile[size_t(slot) * size_t(out_dim) + row] = total;
                }
            }
        }
    }
}

// ABI matches qwen4_dense_batch_projection_q8: raw Q8_0 weights, token-major
// F32 input/output, and in_dim/out_dim/tokens at buffers 3/4/5. Dispatch with
// 128 threads, grid.x = ceil(out_dim / 16), and grid.y = ceil(tokens / 4).
kernel void qwen4_dense_batch_projection_q8_nr4(
    device const uint8_t* w_raw [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]])
{
    const uint first_output = group.x * QWEN4_Q8_NR4_OUTPUTS_PER_THREADGROUP +
        uint(simdgroup) * QWEN4_Q8_NR4_OUTPUTS_PER_SIMDGROUP;
    const uint first_token = group.y * QWEN4_BATCH_TOKENS_PER_GROUP;
    if (first_output >= out_dim || first_token >= tokens) return;

    const uint blocks = in_dim / QWEN4_Q8_BLOCK;
    switch (min(tokens - first_token, QWEN4_BATCH_TOKENS_PER_GROUP)) {
        case 1u:
            qwen4_dense_q8_nr4_slots<1>(w_raw, x, output, in_dim, out_dim, blocks,
                                        first_output, first_token, lane);
            break;
        case 2u:
            qwen4_dense_q8_nr4_slots<2>(w_raw, x, output, in_dim, out_dim, blocks,
                                        first_output, first_token, lane);
            break;
        case 3u:
            qwen4_dense_q8_nr4_slots<3>(w_raw, x, output, in_dim, out_dim, blocks,
                                        first_output, first_token, lane);
            break;
        case 4u:
            qwen4_dense_q8_nr4_slots<4>(w_raw, x, output, in_dim, out_dim, blocks,
                                        first_output, first_token, lane);
            break;
    }
}

// For the narrow mHC down/inject shape, assign four SIMD groups to
// disjoint K ranges instead of computing sixteen output rows per group.
// The extra groups and shorter dot products trade one barrier for more
// parallel work. The partition merge changes the FP32 addition order.
constant uint QWEN4_MHC_DOWN_INPUTS = 8192u;
constant uint QWEN4_MHC_DOWN_OUTPUTS = 260u;
constant uint QWEN4_MHC_DOWN_ROWS_PER_GROUP = 4u;
constant uint QWEN4_MHC_DOWN_PARTITIONS = 4u;

template <uint Tokens, bool Prepare = false>
inline void qwen4_mhc_down_partitions(
    device const Qwen4Q8Block* weights,
    device const float* input,
    device float* output,
    device float* injection,
    threadgroup float* partial,
    uint first_row,
    uint lane,
    uint part)
{
    constexpr uint k = QWEN4_MHC_DOWN_INPUTS;
    constexpr uint n = QWEN4_MHC_DOWN_OUTPUTS;
    constexpr uint blocks = k / QWEN4_Q8_BLOCK;
    constexpr uint rows = QWEN4_MHC_DOWN_ROWS_PER_GROUP;
    constexpr uint parts = QWEN4_MHC_DOWN_PARTITIONS;
    constexpr uint blocks_per_part = blocks / parts;

    float accum[rows][Tokens] = {};
    const uint lane_block = lane / 8u;
    const uint lane_col = (lane % 8u) * 4u;
    const uint first_block = part * blocks_per_part;
    const uint last = first_block + blocks_per_part;
    for (uint block = first_block + lane_block; block < last; block += 4u) {
        const uint col = block * QWEN4_Q8_BLOCK + lane_col;
        const float4 x0 = float4(*(device const packed_float4*)(input + col));
        const float4 x1 = Tokens == 2u ? float4(*(device const packed_float4*)(input + k + col)) : float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint row = 0u; row < rows; ++row) {
            const device Qwen4Q8Block &w = weights[(first_row + row) * blocks + block];
            const float4 values = float4((char4)*(device const packed_char4*)(w.qs + lane_col)) * float(w.d);
            accum[row][0] += dot(x0, values);
            if (Tokens == 2u) accum[row][1] += dot(x1, values);
        }
    }
    #pragma clang loop unroll(full)
    for (uint row = 0u; row < rows; ++row) {
        #pragma clang loop unroll(full)
        for (uint slot = 0u; slot < Tokens; ++slot) {
            const float sum = simd_sum(accum[row][slot]);
            if (lane == 0u) {
                partial[(row * Tokens + slot) * parts + part] = sum;
            }
        }
    }
    // Each SIMD group contributes one partial per output and token.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u && lane < rows * Tokens) {
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < parts; ++p) {
            sum += partial[lane * parts + p];
        }
        const uint token = lane % Tokens;
        const uint row = first_row + lane / Tokens;
        if (Prepare) {
            constexpr uint rank = 256u;
            constexpr uint streams = 4u;
            const float scaled = sum / float(streams);
            if (row < rank) {
                output[token * rank + row] = scaled / (1.0f + exp(-scaled));
            } else {
                injection[token * streams + row - rank] = scaled;
            }
        } else {
            output[token * n + row] = sum;
        }
    }
}

kernel void qwen4_mhc_down_split(
    device const Qwen4Q8Block* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]])
{
    constexpr uint rows = QWEN4_MHC_DOWN_ROWS_PER_GROUP;
    constexpr uint parts = QWEN4_MHC_DOWN_PARTITIONS;
    threadgroup float partial[rows * 2u * parts];
    const uint first_row = group * rows;
    if (in_dim != QWEN4_MHC_DOWN_INPUTS || out_dim != QWEN4_MHC_DOWN_OUTPUTS ||
        first_row >= out_dim) return;

    if (tokens == 1u) {
        qwen4_mhc_down_partitions<1>(weights, input, output, output, partial, first_row, lane, part);
    } else if (tokens == 2u) {
        qwen4_mhc_down_partitions<2>(weights, input, output, output, partial, first_row, lane, part);
    }
}

kernel void qwen4_mhc_down_split_prepared(
    device const Qwen4Q8Block* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* prepared [[buffer(2)]],
    device float* injection [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]])
{
    constexpr uint rows = QWEN4_MHC_DOWN_ROWS_PER_GROUP;
    constexpr uint parts = QWEN4_MHC_DOWN_PARTITIONS;
    threadgroup float partial[rows * 2u * parts];
    const uint first_row = group * rows;
    if (tokens == 1u) {
        qwen4_mhc_down_partitions<1, true>(weights, input, prepared, injection, partial, first_row, lane, part);
    } else if (tokens == 2u) {
        qwen4_mhc_down_partitions<2, true>(weights, input, prepared, injection, partial, first_row, lane, part);
    }
}

inline float2 qwen4_mhc_w2_scaled_inverse(device const float* input, uint first_col,
    uint lane, float epsilon, thread float2& scale)
{
    constexpr uint channels = 2048u;
    constexpr uint width = QWEN4_MHC_DOWN_INPUTS;
    float2 maxima(0.0f);
    for (uint col = lane; col < channels; col += 32u) {
        maxima = max(maxima, abs(float2(input[first_col + col], input[width + first_col + col])));
    }
    scale = max(float2(1.0f), float2(simd_max(maxima.x), simd_max(maxima.y)));
    float2 squares(0.0f);
    for (uint col = lane; col < channels; col += 32u) {
        const float2 values = float2(input[first_col + col], input[width + first_col + col]) / scale;
        squares += values * values;
    }
    return rsqrt(float2(simd_sum(squares.x), simd_sum(squares.y)) / float(channels) +
        (epsilon / scale) / scale);
}

// Compile separate pass bodies so the ordinary projection loop carries no replay condition.
template <bool Scaled>
__attribute__((always_inline)) inline void qwen4_mhc_w2_dot_pass(
    device const Qwen4Q8Block* weights,
    device const float* input,
    device const float* gamma,
    uint first_row,
    uint lane,
    uint part,
    float2 scale,
    float2 inverse,
    thread float (&accum)[4][2],
    thread float2& squares)
{
    constexpr uint k = QWEN4_MHC_DOWN_INPUTS;
    constexpr uint blocks = k / QWEN4_Q8_BLOCK;
    constexpr uint rows = QWEN4_MHC_DOWN_ROWS_PER_GROUP;
    constexpr uint parts = QWEN4_MHC_DOWN_PARTITIONS;
    constexpr uint blocks_per_part = blocks / parts;

    const uint lane_block = lane / 8u;
    const uint lane_col = (lane % 8u) * 4u;
    const uint first_block = part * blocks_per_part;
    const uint last = first_block + blocks_per_part;
    for (uint block = first_block + lane_block; block < last; block += 4u) {
        const uint col = block * QWEN4_Q8_BLOCK + lane_col;
        float4 x0 = float4(*(device const packed_float4*)(input + col));
        float4 x1 = float4(*(device const packed_float4*)(input + k + col));
        const float4 gain = float4(*(device const packed_float4*)(gamma + col));
        if (Scaled) {
            x0 = ((x0 / scale.x) * inverse.x) * gain;
            x1 = ((x1 / scale.y) * inverse.y) * gain;
        } else {
            squares += float2(dot(x0, x0), dot(x1, x1));
            x0 *= gain;
            x1 *= gain;
        }
        #pragma clang loop unroll(full)
        for (uint row = 0u; row < rows; ++row) {
            const device Qwen4Q8Block &w = weights[(first_row + row) * blocks + block];
            const float4 values = float4((char4)*(device const packed_char4*)(w.qs + lane_col)) * float(w.d);
            accum[row][0] += dot(x0, values);
            accum[row][1] += dot(x1, values);
        }
    }
}

// Each SIMD group projects one mHC stream. Its inverse RMS can be applied
// after that stream's dot product while the normalized vector feeds the mix.
kernel void qwen4_mhc_down_w2_normalized(
    device const Qwen4Q8Block* weights [[buffer(0)]],
    device float* normalized [[buffer(1)]],
    device float* prepared [[buffer(2)]],
    device float* injection [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    device const float* streams [[buffer(5)]],
    device const float* gamma [[buffer(6)]],
    constant float& epsilon [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort part [[simdgroup_index_in_threadgroup]])
{
    constexpr uint rows = QWEN4_MHC_DOWN_ROWS_PER_GROUP;
    constexpr uint parts = QWEN4_MHC_DOWN_PARTITIONS;
    if (tokens != 2u || group * rows >= QWEN4_MHC_DOWN_OUTPUTS) return;
    threadgroup float partial[rows * 2u * parts];
    constexpr uint k = QWEN4_MHC_DOWN_INPUTS;
    constexpr uint channels = k / parts;
    const uint first_row = group * rows;
    const uint first_col = uint(part) * channels;
    float accum[rows][2] = {};
    float2 squares(0.0f);
    qwen4_mhc_w2_dot_pass<false>(weights, streams, gamma, first_row, lane, part,
        float2(1.0f), float2(1.0f), accum, squares);

    const float2 sum_squares(simd_sum(squares.x), simd_sum(squares.y));
    // Replay both rows together so SIMD control stays uniform. Checking the
    // exponent bits also sends nonfinite sums to the scaled normalize path.
    const bool replay = any(as_type<uint2>(sum_squares) >= 0x7e800000u);
    float2 inverse;
    float2 scale(1.0f);
    if (replay) {
        inverse = qwen4_mhc_w2_scaled_inverse(streams, first_col, lane, epsilon, scale);
        #pragma clang loop unroll(full)
        for (uint row = 0u; row < rows; ++row) {
            accum[row][0] = 0.0f;
            accum[row][1] = 0.0f;
        }
        qwen4_mhc_w2_dot_pass<true>(weights, streams, gamma, first_row, lane, part,
            scale, inverse, accum, squares);
    } else {
        inverse = rsqrt(sum_squares / float(channels) + epsilon);
    }

    if (group < 64u) {
        const uint col = first_col + group * 32u + lane;
        const float2 activation(streams[col], streams[k + col]);
        const float2 unit = replay ? activation / scale : activation;
        const float2 result = (unit * inverse) * gamma[col];
        normalized[col] = result.x;
        normalized[k + col] = result.y;
    }
    #pragma clang loop unroll(full)
    for (uint row = 0u; row < rows; ++row) {
        const float2 sum(simd_sum(accum[row][0]), simd_sum(accum[row][1]));
        if (lane == 0u) {
            const float2 value = replay ? sum : sum * inverse;
            partial[(row * 2u) * parts + part] = value.x;
            partial[(row * 2u + 1u) * parts + part] = value.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u && lane < rows * 2u) {
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint p = 0u; p < parts; ++p) {
            sum += partial[lane * parts + p];
        }
        constexpr uint rank = 256u;
        constexpr uint stream_count = 4u;
        const uint token = lane % 2u;
        const uint row = first_row + lane / 2u;
        const float scaled = sum / float(stream_count);
        if (row < rank) {
            prepared[token * rank + row] = scaled / (1.0f + exp(-scaled));
        } else {
            injection[token * stream_count + row - rank] = scaled;
        }
    }
}
