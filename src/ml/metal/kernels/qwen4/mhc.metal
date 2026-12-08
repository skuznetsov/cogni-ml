#include <metal_stdlib>
using namespace metal;

constant uint QWEN4_MHC_THREADS = 256;

kernel void qwen4_mhc_normalize(
    device const float* streams [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* normalized [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint stream = tgpig.y;
    if (stream >= count) return;
    threadgroup float partial[QWEN4_MHC_THREADS];
    const uint gamma_base = stream * width;
    const uint base = tgpig.z * width * count + gamma_base;
    float local_max = 0.0f;
    for (uint channel = lane; channel < width; channel += QWEN4_MHC_THREADS) {
        local_max = max(local_max, abs(streams[base + channel]));
    }
    partial[lane] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = QWEN4_MHC_THREADS / 2; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] = max(partial[lane], partial[lane + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float scale = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float local_squares = 0.0f;
    if (scale > 1.0f) {
        for (uint channel = lane; channel < width; channel += QWEN4_MHC_THREADS) {
            const float scaled = streams[base + channel] / scale;
            local_squares += scaled * scaled;
        }
    } else {
        for (uint channel = lane; channel < width; channel += QWEN4_MHC_THREADS) {
            const float value = streams[base + channel];
            local_squares += value * value;
        }
    }
    partial[lane] = local_squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = QWEN4_MHC_THREADS / 2; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float mean_squares = partial[0] / float(width);
    const float inverse = scale > 1.0f
        ? rsqrt(mean_squares + ((eps / scale) / scale))
        : rsqrt(mean_squares + eps);
    for (uint channel = lane; channel < width; channel += QWEN4_MHC_THREADS) {
        const float value = streams[base + channel];
        const float unit = scale > 1.0f ? value / scale : value;
        normalized[base + channel] = unit * inverse * gamma[gamma_base + channel];
    }
}

// Specialization for the 2,048-channel model. Cache each activation for
// both reductions and the output pass.
kernel void qwen4_mhc_normalize_2048(
    device const float* streams [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* normalized [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    ushort simd_lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]])
{
    threadgroup float maxima[8];
    threadgroup float squares[256];
    const size_t gamma_base = size_t(group.y) * width;
    const size_t base = size_t(group.z) * width * count + gamma_base;
    float values[8];
    float local_max = 0.0f;
    #pragma unroll
    for (uint item = 0; item < 8; ++item) {
        const float value = streams[base + lane + item * 256];
        values[item] = value;
        local_max = max(local_max, abs(value));
    }
    const float group_max = simd_max(local_max);
    if (simd_lane == 0) maxima[simd_group] = group_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = simd_max(simd_lane < 8 ? maxima[simd_lane] : 0.0f);

    float local_squares = 0.0f;
    #pragma unroll
    for (uint item = 0; item < 8; ++item) {
        if (scale > 1.0f) values[item] /= scale;
        local_squares += values[item] * values[item];
    }
    squares[lane] = local_squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Match the generic reduction order: strides 128, 64 and 32 across
    // SIMD groups, followed by strides 16 through 1 within each group.
    const uint i = simd_lane;
    const float a = (squares[i] + squares[i + 128]) + (squares[i + 64] + squares[i + 192]);
    const float b = (squares[i + 32] + squares[i + 160]) + (squares[i + 96] + squares[i + 224]);
    float total = a + b;
    #pragma unroll
    for (ushort stride = 16; stride != 0; stride >>= 1) {
        total += simd_shuffle_xor(total, stride);
    }
    const float mean = total / float(width);
    const float inverse = scale > 1.0f ? rsqrt(mean + ((eps / scale) / scale)) : rsqrt(mean + eps);
    #pragma unroll
    for (uint item = 0; item < 8; ++item) {
        const uint channel = lane + item * 256;
        normalized[base + channel] = values[item] * inverse * gamma[gamma_base + channel];
    }
}

kernel void qwen4_mhc_prepare_down(
    device float* projected [[buffer(0)]],
    device float* inject [[buffer(1)]],
    constant uint& rank [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& merged [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index < rank) {
        projected[index] = projected[index] / float(count);
        projected[index] = projected[index] / (1.0f + exp(-projected[index]));
    }
    if (index < count) {
        inject[index] = merged != 0 ? projected[rank + index] / float(count) : 0.0f;
    }
}

kernel void qwen4_mhc_prepare_batch(
    device const float* projected [[buffer(0)]],
    device float* inject [[buffer(1)]],
    device float* prepared [[buffer(2)]],
    constant uint& rank [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint2 position [[thread_position_in_grid]])
{
    const uint index = position.x;
    const uint row = position.y;
    const uint base = row * (rank + count);
    if (index < rank) {
        const float scaled = projected[base + index] / float(count);
        prepared[row * rank + index] = scaled / (1.0f + exp(-scaled));
    }
    if (index < count) {
        inject[row * count + index] = projected[base + rank + index] / float(count);
    }
}

kernel void qwen4_mhc_mix(
    device const float* normalized [[buffer(0)]],
    device const float* gates [[buffer(1)]],
    device float* mixed [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint2 position [[thread_position_in_grid]])
{
    const uint channel = position.x;
    if (channel >= width) return;
    const uint base = position.y * width * count;
    float sum = 0.0f;
    for (uint stream = 0; stream < count; ++stream) {
        const uint index = base + stream * width + channel;
        const float gate = 1.0f / (1.0f + exp(-gates[index]));
        sum += normalized[index] * gate;
    }
    mixed[position.y * width + channel] = sum / float(count);
}

kernel void qwen4_mhc_combine(
    device const float* streams [[buffer(0)]],
    device const float* block [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant uint& count [[buffer(5)]],
    uint2 position [[thread_position_in_grid]])
{
    const uint index = position.x;
    if (index >= width * count) return;
    const uint stream = index / width;
    const uint channel = index - stream * width;
    const uint residual = position.y * width * count + index;
    const float scatter = 2.0f / (1.0f + exp(-inject[position.y * count + stream]));
    output[residual] = streams[residual] + block[position.y * width + channel] * scatter;
}
