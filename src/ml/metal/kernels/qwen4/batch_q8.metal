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
