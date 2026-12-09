// Static causal convolution for a two- or four-row decode block.
// One lane owns a channel, including every read and write of its history.
// All output rows read the old prefix before the latest raw rows replace it.
inline void inkling2_static_convolution_rows(
    device const float* weights, device float* history, device float* output,
    float4 raw, uint channel, uint channels, uint taps, uint rows, uint start,
    uint history_slots)
{
    for (uint row = 0; row < rows; ++row) {
        const uint position = start + row;
        float static_sum = 0.0f;
        for (uint tap = 0; tap < taps; ++tap) {
            const int sample_position = (int)position - (int)(taps - 1 - tap);
            float sample = 0.0f;
            if (sample_position >= 0) {
                if ((uint)sample_position >= start) {
                    sample = raw[(uint)sample_position - start];
                } else {
                    sample = history[((uint)sample_position % history_slots) * channels + channel];
                }
            }
            static_sum += sample * weights[channel * taps + tap];
        }
        const float sum = raw[row] + static_sum + 0.0f;
        output[row * channels + channel] = sum / sqrt((float)taps + 1.0f);
    }
    const uint first = rows > history_slots ? rows - history_slots : 0;
    for (uint row = first; row < rows; ++row) {
        history[((start + row) % history_slots) * channels + channel] = raw[row];
    }
}

template <uint Rows>
inline void inkling2_q8_post_conv(
    device const uint8_t* weights, device const float* x, device float* output,
    device float* history, device const float* taps_weights, uint in_dim,
    uint channels, uint rows, uint start, uint taps, uint history_slots,
    uint group_x, ushort lane, ushort group)
{
    const uint channel = group_x * MV8_NSG + group;
    if (channel >= channels) return;

    const uint nb = in_dim / Q8_0_QK;
    device const block_q8_0_56* w_row =
        (device const block_q8_0_56*)(weights + (size_t)channel * nb * 34);
    // Keep the per-lane FP32 accumulation order at both widths.
    const size_t input_stride = in_dim;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint ib = 0; ib < nb; ++ib) {
        device const block_q8_0_56* block = w_row + ib;
        const float scale = (float)block->d;
        const float quant = (float)block->qs[lane];
        const size_t col = (size_t)ib * Q8_0_QK + lane;
        sum0 += scale * x[col] * quant;
        sum1 += scale * x[input_stride + col] * quant;
        if (Rows == 4) {
            sum2 += scale * x[2 * input_stride + col] * quant;
            sum3 += scale * x[3 * input_stride + col] * quant;
        }
    }
    const float4 totals = float4(simd_sum(sum0), simd_sum(sum1),
                                 Rows == 4 ? simd_sum(sum2) : 0.0f,
                                 Rows == 4 ? simd_sum(sum3) : 0.0f);
    if (lane == 0) {
        inkling2_static_convolution_rows(taps_weights, history, output, totals,
                                        channel, channels, taps, rows, start, history_slots);
    }
}

kernel void inkling2_resident_q8_post_conv_batch(
    device const uint8_t* weights         [[buffer(0)]],
    device const float*   x               [[buffer(1)]],
    device       float*   output          [[buffer(2)]],
    device       float*   history         [[buffer(3)]],
    device const float*   taps_weights    [[buffer(4)]],
    constant     uint&    in_dim          [[buffer(5)]],
    constant     uint&    channels        [[buffer(6)]],
    constant     uint&    rows            [[buffer(7)]],
    constant     uint&    start           [[buffer(8)]],
    constant     uint&    taps            [[buffer(9)]],
    constant     uint&    history_slots   [[buffer(10)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort lane  [[thread_index_in_simdgroup]],
    ushort group [[simdgroup_index_in_threadgroup]])
{
    inkling2_q8_post_conv<4>(weights, x, output, history, taps_weights, in_dim,
                             channels, rows, start, taps, history_slots, tgpig.x, lane, group);
}

kernel void inkling2_resident_q8_post_conv_pair(
    device const uint8_t* weights         [[buffer(0)]],
    device const float*   x               [[buffer(1)]],
    device       float*   output          [[buffer(2)]],
    device       float*   history         [[buffer(3)]],
    device const float*   taps_weights    [[buffer(4)]],
    constant     uint&    in_dim          [[buffer(5)]],
    constant     uint&    channels        [[buffer(6)]],
    constant     uint&    rows            [[buffer(7)]],
    constant     uint&    start           [[buffer(8)]],
    constant     uint&    taps            [[buffer(9)]],
    constant     uint&    history_slots   [[buffer(10)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort lane  [[thread_index_in_simdgroup]],
    ushort group [[simdgroup_index_in_threadgroup]])
{
    inkling2_q8_post_conv<2>(weights, x, output, history, taps_weights, in_dim,
                             channels, rows, start, taps, history_slots, tgpig.x, lane, group);
}

// At four rows, reuse each activation across two output channels.
// The dispatch uses this kernel only when all channel pairs are complete.
inline void inkling2_q8_post_conv_two_channels(
    device const uint8_t* weights, device const float* x, device float* output,
    device float* history, device const float* taps_weights, uint in_dim,
    uint channels, uint rows, uint start, uint taps, uint history_slots,
    uint group_x, ushort lane, ushort group)
{
    const uint channel = 2 * (group_x * MV8_NSG + group);
    if (channel >= channels) return;

    const uint nb = in_dim / Q8_0_QK;
    device const block_q8_0_56* first =
        (device const block_q8_0_56*)(weights + (size_t)channel * nb * 34);
    device const block_q8_0_56* second = first + nb;
    const size_t stride = in_dim;
    float4 sum_first = 0.0f;
    float4 sum_second = 0.0f;
    for (uint ib = 0; ib < nb; ++ib) {
        const size_t col = (size_t)ib * Q8_0_QK + lane;
        const float4 input = float4(x[col], x[stride + col],
            x[2 * stride + col],
            x[3 * stride + col]);
        const float first_scale = (float)first[ib].d;
        const float first_quant = (float)first[ib].qs[lane];
        const float second_scale = (float)second[ib].d;
        const float second_quant = (float)second[ib].qs[lane];
        sum_first += first_scale * input * first_quant;
        sum_second += second_scale * input * second_quant;
    }
    const float4 first_total = float4(simd_sum(sum_first.x), simd_sum(sum_first.y),
        simd_sum(sum_first.z), simd_sum(sum_first.w));
    const float4 second_total = float4(simd_sum(sum_second.x), simd_sum(sum_second.y),
        simd_sum(sum_second.z), simd_sum(sum_second.w));
    if (lane == 0) {
        inkling2_static_convolution_rows(taps_weights, history, output, first_total,
            channel, channels, taps, rows, start, history_slots);
        inkling2_static_convolution_rows(taps_weights, history, output, second_total,
            channel + 1, channels, taps, rows, start, history_slots);
    }
}

kernel void inkling2_resident_q8_post_conv_batch_nr2(
    device const uint8_t* weights         [[buffer(0)]],
    device const float*   x               [[buffer(1)]],
    device       float*   output          [[buffer(2)]],
    device       float*   history         [[buffer(3)]],
    device const float*   taps_weights    [[buffer(4)]],
    constant     uint&    in_dim          [[buffer(5)]],
    constant     uint&    channels        [[buffer(6)]],
    constant     uint&    rows            [[buffer(7)]],
    constant     uint&    start           [[buffer(8)]],
    constant     uint&    taps            [[buffer(9)]],
    constant     uint&    history_slots   [[buffer(10)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort lane  [[thread_index_in_simdgroup]],
    ushort group [[simdgroup_index_in_threadgroup]])
{
    inkling2_q8_post_conv_two_channels(weights, x, output, history, taps_weights, in_dim,
        channels, rows, start, taps, history_slots, tgpig.x, lane, group);
}
