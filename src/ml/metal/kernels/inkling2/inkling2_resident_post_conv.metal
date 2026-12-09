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
