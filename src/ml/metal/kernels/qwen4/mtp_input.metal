#include <metal_stdlib>
using namespace metal;

constant uint QWEN4_MTP_NORM_THREADS = 256;

// One RMSNorm row. The MTP input hnorm row spans all four residual streams;
// enorm uses the same kernel with width 2048 and is repeated during assembly.
kernel void qwen4_mtp_rms_norm(
    device const float* input [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant float& epsilon [[buffer(4)]],
    device const float* leading_row [[buffer(5)]],
    constant uint& has_leading_row [[buffer(6)]],
    uint lane [[thread_index_in_threadgroup]],
    uint3 group_position [[threadgroup_position_in_grid]]) {
    const uint row = group_position.y;
    device const float* row_input = has_leading_row && row == 0
        ? leading_row
        : input + (row - has_leading_row) * width;
    device float* row_output = output + row * width;
    threadgroup float partial[QWEN4_MTP_NORM_THREADS];
    float sum = 0.0f;
    for (uint i = lane; i < width; i += QWEN4_MTP_NORM_THREADS) {
        const float value = row_input[i];
        sum += value * value;
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = QWEN4_MTP_NORM_THREADS / 2; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inverse = rsqrt(partial[0] / float(width) + epsilon);
    for (uint i = lane; i < width; i += QWEN4_MTP_NORM_THREADS) {
        row_output[i] = row_input[i] * inverse * gamma[i];
    }
}

kernel void qwen4_mtp_prepare_eh_input(
    device const float* embedding_norm [[buffer(0)]],
    device const float* hidden_norm [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    const uint width = 2048u;
    const uint row_width = width * 2u;
    const uint token_width = 4u * row_width;
    const uint token = index / token_width;
    const uint within_token = index - token * token_width;
    const uint stream = within_token / row_width;
    const uint column = within_token - stream * row_width;
    if (stream >= 4u) return;
    output[index] = column < width
        ? embedding_norm[token * width + column]
        : hidden_norm[token * 4u * width + stream * width + column - width];
}
