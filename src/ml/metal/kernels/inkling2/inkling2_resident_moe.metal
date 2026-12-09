// Batched Inkling2 projections and MoE kernels. This source is appended to
// gemm_q56k.metal so the IQ4_NL expert path shares its block decoder.

constant uint INKLING2_RESIDENT_TILE = 4;

// Independent projections occupy the y dimension. Keep the lane's column
// traversal and SIMD reduction identical to simd_mv_f32_f32.
kernel void inkling2_resident_f32_projection_triplet(
    device const uchar* model          [[buffer(0)]],
    device const float* input          [[buffer(1)]],
    device       float* output         [[buffer(2)]],
    constant     ulong* weight_offsets [[buffer(3)]],
    constant     uint&  in_dim         [[buffer(4)]],
    constant     uint&  out_dim        [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    const uint row = group.x * 4 + simd;
    if (row >= out_dim) return;
    device const float* weights = (device const float*)(model + weight_offsets[group.y]);
    device const float* x = input + (size_t)group.y * in_dim;
    float sum = 0.0f;
    for (uint col = lane; col < in_dim; col += 32) {
        sum += weights[row * in_dim + col] * x[col];
    }
    const float total = simd_sum(sum);
    if (lane == 0) output[(size_t)group.y * out_dim + row] = total;
}

// Keep the column traversal and reductions of simd_mv_f32_f32 while
// feeding the same rank vector to both controller projections.
inline void inkling2_resident_f32_control_channel(
    device const float* gain_weights,
    device const float* forget_weights,
    device const float* rank,
    device const float* input,
    device const float* message,
    device       float* output,
    uint in_dim,
    uint row,
    ushort lane)
{
    const size_t weight_base = (size_t)row * in_dim;
    float gain_sum = 0.0f;
    float forget_sum = 0.0f;
    for (uint col = (uint)lane; col < in_dim; col += 32) {
        const float rank_value = rank[col];
        gain_sum += gain_weights[weight_base + col] * rank_value;
        forget_sum += forget_weights[weight_base + col] * rank_value;
    }

    const float gain_value = simd_sum(gain_sum);
    const float forget_value = simd_sum(forget_sum);
    if (lane == 0) {
        const float source = input[row];
        const float forgotten = tanh(forget_value) * source;
        const float gained = tanh(gain_value) * message[row];
        output[row] = source - forgotten + gained;
    }
}

kernel void inkling2_resident_f32_control_pair(
    device const uchar* model          [[buffer(0)]],
    device const float* rank           [[buffer(1)]],
    device const float* input          [[buffer(2)]],
    device const float* message        [[buffer(3)]],
    device       float* output         [[buffer(4)]],
    constant ulong* weight_offsets    [[buffer(5)]],
    constant uint&  in_dim             [[buffer(6)]],
    constant uint&  out_dim            [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    const uint row = group.x * 4 + (uint)simd;
    if (row >= out_dim) return;

    device const float* gain_weights = (device const float*)(model + weight_offsets[0]);
    device const float* forget_weights = (device const float*)(model + weight_offsets[1]);
    inkling2_resident_f32_control_channel(gain_weights, forget_weights, rank, input, message, output,
        in_dim, row, lane);
}

// Independent Q, K, and V controller pairs occupy the y dimension.
kernel void inkling2_resident_f32_control_triplet(
    device const uchar* model          [[buffer(0)]],
    device const float* ranks          [[buffer(1)]],
    device const float* input0         [[buffer(2)]],
    device const float* input1         [[buffer(3)]],
    device const float* input2         [[buffer(4)]],
    device const float* messages       [[buffer(5)]],
    device       float* outputs        [[buffer(6)]],
    constant ulong* weight_offsets    [[buffer(7)]],
    constant uint&  in_dim             [[buffer(8)]],
    constant uint&  out_dim            [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    const uint row = group.x * 4 + (uint)simd;
    if (row >= out_dim) return;

    const uint part = group.y;
    device const float* input = part == 0 ? input0 : (part == 1 ? input1 : input2);
    device const float* gain_weights = (device const float*)(model + weight_offsets[2 * part]);
    device const float* forget_weights = (device const float*)(model + weight_offsets[2 * part + 1]);
    const size_t output_offset = (size_t)part * out_dim;
    inkling2_resident_f32_control_channel(gain_weights, forget_weights, ranks + (size_t)part * in_dim,
        input, messages + output_offset, outputs + output_offset, in_dim, row, lane);
}

// Batched controller projections use the same four-row accumulator and SIMD
// reduction order as inkling2_resident_gemm_f32 while sharing each rank read
// between the gain and forget matrices.
kernel void inkling2_resident_f32_control_pair_batch(
    device const uchar* model          [[buffer(0)]],
    device const float* rank           [[buffer(1)]],
    device const float* input          [[buffer(2)]],
    device const float* message        [[buffer(3)]],
    device       float* output         [[buffer(4)]],
    constant ulong* weight_offsets    [[buffer(5)]],
    constant uint&  in_dim             [[buffer(6)]],
    constant uint&  out_dim            [[buffer(7)]],
    constant uint&  rows               [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    const uint output_row = group.x * 4 + (uint)simd;
    if (output_row >= out_dim) return;

    const uint first_batch = group.y * 4;
    device const float* gain_weights = (device const float*)(model + weight_offsets[0]);
    device const float* forget_weights = (device const float*)(model + weight_offsets[1]);
    const size_t weight_base = (size_t)output_row * in_dim;
    float4 gain_sums = float4(0.0f);
    float4 forget_sums = float4(0.0f);
    for (uint col = (uint)lane; col < in_dim; col += 32) {
        float4 rank_values = float4(0.0f);
        for (uint batch_row = 0; batch_row < 4; ++batch_row) {
            const uint row = first_batch + batch_row;
            if (row < rows) {
                rank_values[batch_row] = rank[(size_t)row * in_dim + col];
            }
        }
        gain_sums += rank_values * gain_weights[weight_base + col];
        forget_sums += rank_values * forget_weights[weight_base + col];
    }

    const float4 gain_values = float4(simd_sum(gain_sums.x), simd_sum(gain_sums.y),
                                     simd_sum(gain_sums.z), simd_sum(gain_sums.w));
    const float4 forget_values = float4(simd_sum(forget_sums.x), simd_sum(forget_sums.y),
                                        simd_sum(forget_sums.z), simd_sum(forget_sums.w));
    if (lane == 0) {
        for (uint batch_row = 0; batch_row < 4; ++batch_row) {
            const uint row = first_batch + batch_row;
            if (row < rows) {
                const size_t output_index = (size_t)row * out_dim + output_row;
                const float source = input[output_index];
                const float forgotten = tanh(forget_values[batch_row]) * source;
                const float gained = tanh(gain_values[batch_row]) * message[output_index];
                output[output_index] = source - forgotten + gained;
            }
        }
    }
}

static inline float4 inkling2_control_pair_sum(float4 sums) {
    return float4(simd_sum(sums.x), simd_sum(sums.y), simd_sum(sums.z), simd_sum(sums.w));
}

// Use the original float4 accumulators and SIMD reduction for every row.
// The four SIMD groups share the rank tile. They leave reduced values in
// threadgroup memory so the epilogue can use contiguous output channels.
kernel void inkling2_resident_f32_control_pair_coalesced8(
    device const uchar* model          [[buffer(0)]],
    device const float* rank           [[buffer(1)]],
    device const float* input          [[buffer(2)]],
    device const float* message        [[buffer(3)]],
    device       float* output         [[buffer(4)]],
    constant ulong* weight_offsets    [[buffer(5)]],
    constant uint&  in_dim             [[buffer(6)]],
    constant uint&  out_dim            [[buffer(7)]],
    constant uint&  rows               [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    constexpr uint Rank = 64;
    constexpr uint BatchRows = 8;
    constexpr uint Channels = 32;
    constexpr uint ChannelsPerSimd = Channels / 4;
    constexpr uint RowVectors = BatchRows / 4;
    if (in_dim != Rank) return;
    const uint first_batch = group.y * BatchRows;
    const uint batch_count = min(rows - first_batch, BatchRows);
    const uint first_channel = group.x * Channels;
    const uint channel_count = min(out_dim - first_channel, Channels);
    device const float* gain_weights = (device const float*)(model + weight_offsets[0]);
    device const float* forget_weights = (device const float*)(model + weight_offsets[1]);
    device const float* rank_rows = rank + (size_t)first_batch * Rank;
    threadgroup float rank_tile[BatchRows * Rank];
    threadgroup float gain_tile[BatchRows * Channels];
    threadgroup float forget_tile[BatchRows * Channels];

    for (uint i = tid; i < BatchRows * Rank; i += 128) {
        rank_tile[i] = i < batch_count * Rank ? rank_rows[i] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 rank_values[2][RowVectors];
    for (uint step = 0; step < 2; ++step) {
        const uint col = (uint)lane + step * 32;
        for (uint b = 0; b < RowVectors; ++b) {
            const uint row = b * 4;
            rank_values[step][b] = float4(
                rank_tile[(row + 0) * Rank + col],
                rank_tile[(row + 1) * Rank + col],
                rank_tile[(row + 2) * Rank + col],
                rank_tile[(row + 3) * Rank + col]);
        }
    }

    for (uint i = 0; i < ChannelsPerSimd; ++i) {
        const uint channel = (uint)simd * ChannelsPerSimd + i;
        if (channel >= channel_count) break;
        const uint output_row = first_channel + channel;
        const size_t weight_base = (size_t)output_row * Rank;
        float4 gain_sums[RowVectors];
        float4 forget_sums[RowVectors];
        for (uint b = 0; b < RowVectors; ++b) {
            gain_sums[b] = float4(0.0f);
            forget_sums[b] = float4(0.0f);
        }
        for (uint step = 0; step < 2; ++step) {
            const size_t offset = weight_base + (uint)lane + step * 32;
            const float gain_weight = gain_weights[offset];
            const float forget_weight = forget_weights[offset];
            for (uint b = 0; b < RowVectors; ++b) {
                gain_sums[b] += rank_values[step][b] * gain_weight;
                forget_sums[b] += rank_values[step][b] * forget_weight;
            }
        }
        for (uint b = 0; b < RowVectors; ++b) {
            const float4 gain_values = inkling2_control_pair_sum(gain_sums[b]);
            const float4 forget_values = inkling2_control_pair_sum(forget_sums[b]);
            if (lane == 0) {
                for (uint j = 0; j < 4; ++j) {
                    const uint batch_row = b * 4 + j;
                    if (batch_row >= batch_count) break;
                    const uint offset = batch_row * Channels + channel;
                    gain_tile[offset] = gain_values[j];
                    forget_tile[offset] = forget_values[j];
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < batch_count * Channels; i += 128) {
        const uint channel = i % Channels;
        if (channel < channel_count) {
            const size_t index = (size_t)(first_batch + i / Channels) * out_dim + first_channel + channel;
            const float source = input[index];
            const float forgotten = tanh(forget_tile[i]) * source;
            const float gained = tanh(gain_tile[i]) * message[index];
            output[index] = source - forgotten + gained;
        }
    }
}

// A simdgroup computes one output row and four adjacent input rows. Each
// thread loads one weight value and reuses it across the four token rows.
kernel void inkling2_resident_gemm_f32(
    device const float*   w         [[buffer(0)]],
    device const float*   x         [[buffer(1)]],
    device       float*   output    [[buffer(2)]],
    constant     uint&    in_dim    [[buffer(3)]],
    constant     uint&    out_dim   [[buffer(4)]],
    constant     uint&    batch     [[buffer(5)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgpig.x * INKLING2_RESIDENT_TILE + (uint)sgitg;
    const uint first_batch = tgpig.y * INKLING2_RESIDENT_TILE;
    if (row >= out_dim) return;

    const device float* w_row = w + (size_t)row * (size_t)in_dim;
    float4 sums = float4(0.0f);
    for (uint col = tiisg; col < in_dim; col += 32) {
        const float weight = w_row[col];
        float4 values = float4(0.0f);
        for (uint b = 0; b < INKLING2_RESIDENT_TILE; ++b) {
            const uint batch_row = first_batch + b;
            if (batch_row < batch) {
                values[b] = x[(size_t)batch_row * (size_t)in_dim + col];
            }
        }
        sums += values * weight;
    }

    const float4 totals = float4(simd_sum(sums.x), simd_sum(sums.y),
                                 simd_sum(sums.z), simd_sum(sums.w));
    if (tiisg == 0) {
        for (uint b = 0; b < INKLING2_RESIDENT_TILE; ++b) {
            const uint batch_row = first_batch + b;
            if (batch_row < batch) {
                output[(size_t)batch_row * (size_t)out_dim + row] = totals[b];
            }
        }
    }
}

// Two verifier rows share each weight load. Stage eight lane strides before
// accumulation while keeping the generic GEMM's per-lane and SIMD sum order.
kernel void inkling2_resident_f32_controller_down_rows2(
    device const uchar* model [[buffer(0)]], device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]], constant ulong* weight_offsets [[buffer(3)]],
    constant uint& in_dim [[buffer(4)]], constant uint& out_dim [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    const uint part = group.y;
    const uint row = group.x * 2 + simd;
    if (row >= out_dim) return;

    device const float* weights = (device const float*)(model + weight_offsets[part]) + (size_t)row * in_dim;
    device const float* part_input = input + (size_t)part * 2 * in_dim;
    float2 sums = 0.0f;
    uint col = lane;
    const uint full = in_dim / 256 * 256;
    for (; col < full; col += 256) {
        float weight_values[8];
        float2 input_values[8];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            const uint c = col + 32 * i;
            weight_values[i] = weights[c];
            input_values[i] = float2(part_input[c], part_input[in_dim + c]);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) sums += input_values[i] * weight_values[i];
    }
    for (; col < in_dim; col += 32) {
        sums += float2(part_input[col], part_input[in_dim + col]) * weights[col];
    }
    const float2 totals = float2(simd_sum(sums.x), simd_sum(sums.y));
    if (lane == 0) {
        output[(2 * part) * out_dim + row] = totals.x;
        output[(2 * part + 1) * out_dim + row] = totals.y;
    }
}

// One simdgroup computes one output for four fixed rows. Single controller
// projections use part zero; Q/K/V triplets occupy the grid's y dimension.
kernel void inkling2_resident_f32_controller_down_rows4(
    device const uchar* model          [[buffer(0)]],
    device const float* input          [[buffer(1)]],
    device       float* output         [[buffer(2)]],
    constant ulong* weight_offsets    [[buffer(3)]],
    constant uint&  in_dim             [[buffer(4)]],
    constant uint&  out_dim            [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint row = group.x;
    const uint part = group.y;
    device const float* weights = (device const float*)(model + weight_offsets[part]);
    device const float* part_input = input + (size_t)part * 4 * (size_t)in_dim;
    device float* part_output = output + (size_t)part * 4 * (size_t)out_dim;
    const size_t weight_base = (size_t)row * (size_t)in_dim;
    float4 sums = float4(0.0f);
    for (uint col = (uint)lane; col < in_dim; col += 32) {
        const float weight = weights[weight_base + col];
        const float4 values = float4(
            part_input[col],
            part_input[(size_t)in_dim + col],
            part_input[2 * (size_t)in_dim + col],
            part_input[3 * (size_t)in_dim + col]);
        sums += values * weight;
    }

    const float4 totals = float4(simd_sum(sums.x), simd_sum(sums.y),
                                 simd_sum(sums.z), simd_sum(sums.w));
    if (lane == 0) {
        part_output[row] = totals.x;
        part_output[(size_t)out_dim + row] = totals.y;
        part_output[2 * (size_t)out_dim + row] = totals.z;
        part_output[3 * (size_t)out_dim + row] = totals.w;
    }
}

// Specialize the row count before the K loop so each row's accumulator stays
// directly addressable. The scalar products and SIMD reduction are unchanged.
template <uint Rows>
inline void inkling2_resident_gemm_q8_0_rows(
    device const block_q8_0_56* weights, device const float* x,
    device float* y, uint in_dim, uint out_dim, uint blocks, ushort lane)
{
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;
    for (uint ib = 0; ib < blocks; ++ib) {
        const float scale = (float)weights[ib].d;
        const float quant = (float)weights[ib].qs[lane];
        const uint k = ib * Q8_0_QK + lane;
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

kernel void inkling2_resident_gemm_q8_0(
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
    const uint nb = in_dim / Q8_0_QK;
    const uint row = tgpig.x * INKLING2_RESIDENT_TILE + (uint)sgitg;
    const uint first_batch = tgpig.y * INKLING2_RESIDENT_TILE;
    if (row >= out_dim || first_batch >= batch) return;

    device const block_q8_0_56* weights =
        (device const block_q8_0_56*)w_raw + (size_t)row * nb;
    device const float* input_tile = x + (size_t)first_batch * in_dim;
    device float* output_tile = output + (size_t)first_batch * out_dim + row;
    switch (min(batch - first_batch, INKLING2_RESIDENT_TILE)) {
        case 1: inkling2_resident_gemm_q8_0_rows<1>(weights, input_tile, output_tile, in_dim, out_dim, nb, tiisg); break;
        case 2: inkling2_resident_gemm_q8_0_rows<2>(weights, input_tile, output_tile, in_dim, out_dim, nb, tiisg); break;
        case 3: inkling2_resident_gemm_q8_0_rows<3>(weights, input_tile, output_tile, in_dim, out_dim, nb, tiisg); break;
        case 4: inkling2_resident_gemm_q8_0_rows<4>(weights, input_tile, output_tile, in_dim, out_dim, nb, tiisg); break;
    }
}

// A SIMD group shares each input load between two output channels.
// Keep independent accumulators so every dot follows the scalar K order.
kernel void inkling2_resident_decode_q8_pair_rows4(
    device const uchar* raw [[buffer(0)]], device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]], constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]])
{
    constexpr uint Rows = 4;
    const uint row = (4 * group.x + (uint)simd) * 2;
    if (row >= out_dim) return;
    const bool second = row + 1 < out_dim;
    const uint blocks = in_dim / Q8_0_QK;
    device const block_q8_0_56* w0 =
        (device const block_q8_0_56*)raw + (size_t)row * blocks;
    device const block_q8_0_56* w1 = w0 + blocks;

    float sum0[Rows] = {};
    float sum1[Rows] = {};
    for (uint block = 0; block < blocks; ++block) {
        const float scale0 = (float)w0[block].d;
        const float q0 = (float)w0[block].qs[lane];
        const float scale1 = second ? (float)w1[block].d : 0.0f;
        const float q1 = second ? (float)w1[block].qs[lane] : 0.0f;
        const uint k = block * Q8_0_QK + lane;
        #pragma unroll
        for (uint batch_row = 0; batch_row < Rows; ++batch_row) {
            const float value = x[batch_row * (size_t)in_dim + k];
            sum0[batch_row] += scale0 * value * q0;
            sum1[batch_row] += scale1 * value * q1;
        }
    }

    #pragma unroll
    for (uint batch_row = 0; batch_row < Rows; ++batch_row) {
        const float total0 = simd_sum(sum0[batch_row]);
        const float total1 = simd_sum(sum1[batch_row]);
        if (lane == 0) {
            const size_t offset = batch_row * (size_t)out_dim + row;
            y[offset] = total0;
            if (second) y[offset + 1] = total1;
        }
    }
}

struct inkling2_q8_projection {
    ulong weight_offset;
    ulong input_offset;
    ulong output_offset;
    ulong end_group;
};

inline inkling2_q8_projection inkling2_q8_group_descriptor(
    constant inkling2_q8_projection* projections, uint group, thread uint& first_group)
{
    first_group = 0;
    uint projection = 0;
    while (group >= projections[projection].end_group) {
        first_group = uint(projections[projection].end_group);
        ++projection;
    }
    return projections[projection];
}

// Each threadgroup owns four output channels of one independent projection.
kernel void inkling2_resident_q8_projection_group(
    device const uchar* model                          [[buffer(0)]],
    device const float* input                          [[buffer(1)]],
    device       float* output                         [[buffer(2)]],
    constant inkling2_q8_projection* projections       [[buffer(3)]],
    constant uint& in_dim                              [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint first_group;
    const inkling2_q8_projection descriptor = inkling2_q8_group_descriptor(projections, group.x, first_group);
    const uint row = (group.x - first_group) * INKLING2_RESIDENT_TILE + simd;
    const uint nb = in_dim / Q8_0_QK;
    device const block_q8_0_56* weights = (device const block_q8_0_56*)(model + descriptor.weight_offset)
        + (size_t)row * nb;
    device const float* x = input + descriptor.input_offset;
    device float* y = output + descriptor.output_offset;
    float sum = 0.0f;
    // Load two blocks before updating the same accumulator in K order.
    uint ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const float scale0 = (float)weights[ib].d;
        const float scale1 = (float)weights[ib + 1].d;
        const float quant0 = (float)weights[ib].qs[lane];
        const float quant1 = (float)weights[ib + 1].qs[lane];
        const float value0 = x[ib * Q8_0_QK + lane];
        const float value1 = x[(ib + 1) * Q8_0_QK + lane];
        sum += scale0 * value0 * quant0;
        sum += scale1 * value1 * quant1;
    }
    if (ib < nb) {
        const float value = x[ib * Q8_0_QK + lane];
        sum += (float)weights[ib].d * value * (float)weights[ib].qs[lane];
    }
    const float total = simd_sum(sum);
    if (lane == 0) y[row] = total;
}

// Fixed verifier widths preserve the scalar per-lane Q8_0 accumulation.
template <uint Rows>
inline void inkling2_q8_project_fixed_pair(
    device const block_q8_0_56* weights0, device const block_q8_0_56* weights1,
    device const float* x, device float* y, uint in_dim, uint out_dim,
    uint row, uint blocks, ushort lane)
{
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float b0 = 0.0f;
    float b1 = 0.0f;
    float b2 = 0.0f;
    float b3 = 0.0f;

    for (uint ib = 0; ib < blocks; ++ib) {
        const float scale0 = (float)weights0[ib].d;
        const float scale1 = (float)weights1[ib].d;
        const float quant0 = (float)weights0[ib].qs[lane];
        const float quant1 = (float)weights1[ib].qs[lane];
        const uint k = ib * Q8_0_QK + lane;
        const float x0 = x[k];
        const float x1 = x[(size_t)in_dim + k];
        a0 += scale0 * x0 * quant0;
        b0 += scale1 * x0 * quant1;
        a1 += scale0 * x1 * quant0;
        b1 += scale1 * x1 * quant1;
        if (Rows >= 3) {
            const float x2 = x[2 * (size_t)in_dim + k];
            a2 += scale0 * x2 * quant0;
            b2 += scale1 * x2 * quant1;
        }
        if (Rows == 4) {
            const float x3 = x[3 * (size_t)in_dim + k];
            a3 += scale0 * x3 * quant0;
            b3 += scale1 * x3 * quant1;
        }
    }

    const float total_a0 = simd_sum(a0);
    const float total_b0 = simd_sum(b0);
    const float total_a1 = simd_sum(a1);
    const float total_b1 = simd_sum(b1);
    const float total_a2 = Rows >= 3 ? simd_sum(a2) : 0.0f;
    const float total_b2 = Rows >= 3 ? simd_sum(b2) : 0.0f;
    const float total_a3 = Rows == 4 ? simd_sum(a3) : 0.0f;
    const float total_b3 = Rows == 4 ? simd_sum(b3) : 0.0f;
    if (lane == 0) {
        y[row] = total_a0;
        y[row + 1] = total_b0;
        y[(size_t)out_dim + row] = total_a1;
        y[(size_t)out_dim + row + 1] = total_b1;
        if (Rows >= 3) {
            y[2 * (size_t)out_dim + row] = total_a2;
            y[2 * (size_t)out_dim + row + 1] = total_b2;
        }
        if (Rows == 4) {
            y[3 * (size_t)out_dim + row] = total_a3;
            y[3 * (size_t)out_dim + row + 1] = total_b3;
        }
    }
}

// Two simdgroups each compute a pair of output channels for up to four tokens.
// The pair shares activation loads and retains a separate reduction per channel.
kernel void inkling2_resident_q8_projection_group_batch(
    device const uchar* model                          [[buffer(0)]],
    device const float* input                          [[buffer(1)]],
    device       float* output                         [[buffer(2)]],
    constant inkling2_q8_projection* projections       [[buffer(3)]],
    constant uint& in_dim                              [[buffer(4)]],
    constant uint& rows                                [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    uint first_group;
    const inkling2_q8_projection descriptor = inkling2_q8_group_descriptor(projections, group.x, first_group);
    const uint out_dim = (uint(descriptor.end_group) - first_group) * INKLING2_RESIDENT_TILE;
    const uint row = (group.x - first_group) * INKLING2_RESIDENT_TILE + 2 * (uint)simd;
    const uint nb = in_dim / Q8_0_QK;
    device const block_q8_0_56* w0 = (device const block_q8_0_56*)(model + descriptor.weight_offset)
        + (size_t)row * nb;
    device const block_q8_0_56* w1 = w0 + nb;
    device const float* x = input + descriptor.input_offset;
    device float* y = output + descriptor.output_offset;
    switch (rows) {
        case 2: inkling2_q8_project_fixed_pair<2>(w0, w1, x, y, in_dim, out_dim, row, nb, lane); break;
        case 3: inkling2_q8_project_fixed_pair<3>(w0, w1, x, y, in_dim, out_dim, row, nb, lane); break;
        case 4: inkling2_q8_project_fixed_pair<4>(w0, w1, x, y, in_dim, out_dim, row, nb, lane); break;
    }
}

inline float inkling2_resident_sigmoid(float value) {
    return 1.0f / (1.0f + exp(-value));
}

// One 32-thread group routes one token row. The host chunks the y dimension
// and supplies row_base so very long prefills do not rely on a huge grid.
kernel void inkling2_resident_moe_route(
    device const float* logits       [[buffer(0)]],
    device const float* bias         [[buffer(1)]],
    device       uint*  selected_ids [[buffer(2)]],
    device       float* routing_wts  [[buffer(3)]],
    constant     uint&  n_experts    [[buffer(4)]],
    constant     uint&  k            [[buffer(5)]],
    constant     float& scale        [[buffer(6)]],
    constant     uint&  has_bias     [[buffer(7)]],
    constant     uint&  rows         [[buffer(8)]],
    constant     uint&  row_base     [[buffer(9)]],
    threadgroup  float* scratch      [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]])
{
    const uint row = row_base + tgpig.y;
    if (row >= rows) return;

    const uint lane = (uint)tiisg;
    threadgroup float* probabilities = scratch;
    threadgroup float* selection_scores = scratch + n_experts;
    device const float* row_logits = logits + (size_t)row * n_experts;
    device uint* row_ids = selected_ids + (size_t)row * k;
    device float* row_weights = routing_wts + (size_t)row * k;

    for (uint expert = lane; expert < n_experts; expert += 32) {
        const float logit = row_logits[expert];
        const float probability = isfinite(logit)
            ? inkling2_resident_sigmoid(logit)
            : (logit > 0.0f ? 1.0f : 0.0f);
        probabilities[expert] = probability;

        float score = probability;
        if (has_bias != 0) score += bias[expert];
        selection_scores[expert] = isnan(score) ? -INFINITY : score;
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint no_expert = 0xffffffffu;
    float selected_probability_sum = 0.0f;
    for (uint rank = 0; rank < k; ++rank) {
        float local_score = -INFINITY;
        uint local_expert = no_expert;
        for (uint expert = lane; expert < n_experts; expert += 32) {
            const float score = selection_scores[expert];
            const bool consumed = as_type<uint>(score) == 0x7fc00000u;
            if (!consumed && (local_expert == no_expert || score > local_score)) {
                local_score = score;
                local_expert = expert;
            }
        }

        const float best_score = simd_max(local_score);
        const uint best_expert = simd_min(local_score == best_score ? local_expert : no_expert);

        // Each lane reads and consumes only its own strided scores.
        if ((best_expert & 31u) == lane) {
            selection_scores[best_expert] = as_type<float>(0x7fc00000u);
        }
        if (lane == 0) {
            row_ids[rank] = best_expert;
            selected_probability_sum += probabilities[best_expert];
        }
    }

    // Keep accumulation and normalization in the original rank order.
    if (lane == 0) {
        const float normalization = selected_probability_sum + 1.0e-20f;
        for (uint rank = 0; rank < k; ++rank) {
            const uint expert = row_ids[rank];
            row_weights[rank] = probabilities[expert] / normalization * scale;
        }
    }
}

// Each y group computes four output rows for one flattened (token, expert)
// route. routed_base keeps the grid bounded without changing row ordering.
kernel void inkling2_resident_moe_matvec_iq4_nl(
    device const uint8_t* expert_weights [[buffer(0)]],
    device const float*   x              [[buffer(1)]],
    device const uint*    selected_ids   [[buffer(2)]],
    device       float*   output         [[buffer(3)]],
    constant     uint&    in_dim         [[buffer(4)]],
    constant     uint&    out_dim        [[buffer(5)]],
    constant     uint&    expert_bytes   [[buffer(6)]],
    constant     uint&    input_stride   [[buffer(7)]],
    constant     uint&    top_k          [[buffer(8)]],
    constant     uint&    input_is_routed [[buffer(9)]],
    constant     uint&    routed_base    [[buffer(10)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const uint route = routed_base + tgpig.y;
    const uint first_row = (tgpig.x * 2 + (uint)sgitg) * 2;
    if (first_row >= out_dim) return;

    const uint expert_id = selected_ids[route];
    const size_t expert_offset = (size_t)expert_id * (size_t)expert_bytes;
    device const uint8_t* w_raw = expert_weights + expert_offset;
    const uint nb = in_dim / IQ4_NL_QK;
    const uint row_bytes = nb * 18;
    const uint input_row = input_is_routed != 0 ? route : route / top_k;
    device const float* y_base = x + (size_t)input_row * input_stride;
    float sumf[2] = {0.f, 0.f};

    const ushort ix = tiisg / 2;
    const ushort it = tiisg & 1;
    device const float* yb = y_base + ix * IQ4_NL_QK + it * 8;

    for (uint ib = ix; ib < nb; ib += 16) {
        device const float4* y4 = (device const float4*)yb;
        const float4 yl0 = y4[0];
        const float4 yl1 = y4[4];
        const float4 yl2 = y4[1];
        const float4 yl3 = y4[5];

        for (short row = 0; row < 2; ++row) {
            const uint row_id = first_row + row;
            if (row_id >= out_dim) continue;
            device const block_iq4_nl_56* block =
                (device const block_iq4_nl_56*)(w_raw + row_id * row_bytes) + ib;
            sumf[row] += (float)block->d * iq4_nl_dot_half(block, it, yl0, yl1, yl2, yl3);
        }
        yb += 16 * IQ4_NL_QK;
    }

    for (short row = 0; row < 2 && first_row + row < out_dim; ++row) {
        const float total = simd_sum(sumf[row]);
        if (tiisg == 0) output[(size_t)route * out_dim + first_row + row] = total;
    }
}

kernel void inkling2_resident_moe_matvec_q8_0(
    device const uint8_t* expert_weights [[buffer(0)]],
    device const float*   x              [[buffer(1)]],
    device const uint*    selected_ids   [[buffer(2)]],
    device       float*   output         [[buffer(3)]],
    constant     uint&    in_dim         [[buffer(4)]],
    constant     uint&    out_dim        [[buffer(5)]],
    constant     uint&    expert_bytes   [[buffer(6)]],
    constant     uint&    input_stride   [[buffer(7)]],
    constant     uint&    top_k          [[buffer(8)]],
    constant     uint&    input_is_routed [[buffer(9)]],
    constant     uint&    routed_base    [[buffer(10)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const uint route = routed_base + tgpig.y;
    const uint row_id = tgpig.x * MV8_NSG + (uint)sgitg;
    if (row_id >= out_dim) return;

    const uint expert_id = selected_ids[route];
    const size_t expert_offset = (size_t)expert_id * (size_t)expert_bytes;
    device const uint8_t* w_raw = expert_weights + expert_offset;
    const uint nb = in_dim / Q8_0_QK;
    const uint row_bytes = nb * 34;
    const uint input_row = input_is_routed != 0 ? route : route / top_k;
    device const float* y_base = x + (size_t)input_row * input_stride;
    float sum = 0.0f;

    for (uint ib = 0; ib < nb; ++ib) {
        const float y = y_base[ib * Q8_0_QK + tiisg];
        device const block_q8_0_56* block =
            (device const block_q8_0_56*)(w_raw + row_id * row_bytes) + ib;
        sum += (float)block->d * y * (float)block->qs[tiisg];
    }

    const float total = simd_sum(sum);
    if (tiisg == 0) output[(size_t)route * out_dim + row_id] = total;
}

inline float inkling2_resident_situ(float gate, float up, float beta, float linear_beta) {
    const float bounded_gate = beta * tanh(gate / beta);
    const float bounded_up = linear_beta * tanh(up / linear_beta);
    return bounded_gate * inkling2_resident_sigmoid(gate) * bounded_up;
}

kernel void inkling2_resident_moe_situ(
    device const float* gate_up [[buffer(0)]],
    device       float* gated   [[buffer(1)]],
    constant     uint&  width   [[buffer(2)]],
    constant     uint&  total   [[buffer(3)]],
    constant     uint&  base    [[buffer(4)]],
    constant     float& beta    [[buffer(5)]],
    constant     float& linear_beta [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    const uint element = base + tid;
    if (element >= total) return;

    const uint route = element / width;
    const uint column = element - route * width;
    const size_t row_base = (size_t)route * (size_t)(2 * width);
    const float gate = gate_up[row_base + column];
    const float up = gate_up[row_base + width + column];
    gated[element] = inkling2_resident_situ(gate, up, beta, linear_beta);
}

kernel void inkling2_resident_moe_combine(
    device const float* values         [[buffer(0)]],
    device const float* mixing_weights [[buffer(1)]],
    device       float* result         [[buffer(2)]],
    constant     uint&  dim            [[buffer(3)]],
    constant     uint&  k              [[buffer(4)]],
    constant     uint&  total          [[buffer(5)]],
    constant     uint&  base           [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    const uint element = base + tid;
    if (element >= total) return;

    const uint row = element / dim;
    const uint column = element - row * dim;
    float sum = 0.0f;
    for (uint slot = 0; slot < k; ++slot) {
        const uint route = row * k + slot;
        sum += mixing_weights[route] * values[(size_t)route * dim + column];
    }
    result[element] = sum;
}

// Load eight columns per lane ahead of the original ordered FP32 sum.
inline float inkling2_resident_f32_dot_u8(device const float* weights, device const float* input, uint in_dim, ushort lane)
{
    float sum = 0.0f;
    uint col = lane;
    const uint block_end = in_dim / 256 * 256;
    for (; col < block_end; col += 256) {
        const float w0 = weights[col];
        const float x0 = input[col];
        const float w1 = weights[col + 32];
        const float x1 = input[col + 32];
        const float w2 = weights[col + 64];
        const float x2 = input[col + 64];
        const float w3 = weights[col + 96];
        const float x3 = input[col + 96];
        const float w4 = weights[col + 128];
        const float x4 = input[col + 128];
        const float w5 = weights[col + 160];
        const float x5 = input[col + 160];
        const float w6 = weights[col + 192];
        const float x6 = input[col + 192];
        const float w7 = weights[col + 224];
        const float x7 = input[col + 224];
        sum += w0 * x0;
        sum += w1 * x1;
        sum += w2 * x2;
        sum += w3 * x3;
        sum += w4 * x4;
        sum += w5 * x5;
        sum += w6 * x6;
        sum += w7 * x7;
    }
    for (; col < in_dim; col += 32) {
        sum += weights[col] * input[col];
    }
    return sum;
}


kernel void inkling2_resident_f32_projection_u8(
    device const float*   w       [[buffer(0)]],
    device const float*   x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const uint first_row = (tgpig.x * MVF32_NSG + sgitg) * MVF32_NR0;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    device const float * y_base = x + n * in_dim;
    float tot = simd_sum(inkling2_resident_f32_dot_u8(w + first_row * in_dim, y_base, in_dim, tiisg));
    if (tiisg == 0) output[n * out_dim + first_row] = tot;
}

kernel void inkling2_resident_f32_projection_triplet_u8(
    device const uchar* model          [[buffer(0)]],
    device const float* input          [[buffer(1)]],
    device       float* output         [[buffer(2)]],
    constant     ulong* weight_offsets [[buffer(3)]],
    constant     uint&  in_dim         [[buffer(4)]],
    constant     uint&  out_dim        [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    const uint row = group.x * 4 + simd;
    if (row >= out_dim) return;
    device const float* weights = (device const float*)(model + weight_offsets[group.y]);
    device const float* x = input + (size_t)group.y * in_dim;
    float sum = inkling2_resident_f32_dot_u8(weights + row * in_dim, x, in_dim, lane);
    const float total = simd_sum(sum);
    if (lane == 0) output[(size_t)group.y * out_dim + row] = total;
}
