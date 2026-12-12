#include <metal_stdlib>
using namespace metal;

static inline float ideogram46_vae_bf16(float value) {
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return value;
    }
    const uint rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(rounded);
}

kernel void ideogram46_vae_round_bf16(
    device float* values [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < count) {
        values[index] = ideogram46_vae_bf16(values[index]);
    }
}

kernel void ideogram46_vae_silu(
    device float* values [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < count) {
        const float x = values[index];
        float sigmoid;
        if (x >= 0.0f) {
            sigmoid = 1.0f / (1.0f + exp(-x));
        } else {
            const float exponential = exp(x);
            sigmoid = exponential / (1.0f + exponential);
        }
        const float sigmoid_bf16 = ideogram46_vae_bf16(sigmoid);
        values[index] = ideogram46_vae_bf16(x * sigmoid_bf16);
    }
}

kernel void ideogram46_vae_residual_add(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < count) {
        output[index] = ideogram46_vae_bf16(left[index] + right[index]);
    }
}

kernel void ideogram46_vae_group_norm(
    device const float* input [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& height [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& channels [[buffer(6)]],
    constant uint& groups [[buffer(7)]],
    constant float& epsilon [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint threads [[threads_per_threadgroup]])
{
    constexpr uint Threads = 256;
    constexpr uint Simdgroups = Threads / 32;
    threadgroup float partials[Simdgroups];
    threadgroup float mean_value;
    threadgroup float inverse_std;

    if (groups == 0 || channels % groups != 0 || group >= groups) {
        return;
    }

    const uint spatial = height * width;
    const uint channels_per_group = channels / groups;
    const uint elements = spatial * channels_per_group;
    const uint channel_start = group * channels_per_group;

    float local_sum = 0.0f;
    for (uint element = tid; element < elements; element += threads) {
        const uint pixel = element / channels_per_group;
        const uint channel = channel_start + element % channels_per_group;
        local_sum += input[pixel * channels + channel];
    }
    const float simd_sum_value = simd_sum(local_sum);
    if (lane == 0) {
        partials[simd] = simd_sum_value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float sum = simd_sum(lane < Simdgroups ? partials[lane] : 0.0f);
        if (lane == 0) {
            mean_value = sum / float(elements);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_variance = 0.0f;
    for (uint element = tid; element < elements; element += threads) {
        const uint pixel = element / channels_per_group;
        const uint channel = channel_start + element % channels_per_group;
        const float delta = input[pixel * channels + channel] - mean_value;
        local_variance += delta * delta;
    }
    const float simd_variance = simd_sum(local_variance);
    if (lane == 0) {
        partials[simd] = simd_variance;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float variance_sum = simd_sum(lane < Simdgroups ? partials[lane] : 0.0f);
        if (lane == 0) {
            inverse_std = rsqrt(variance_sum / float(elements) + epsilon);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint element = tid; element < elements; element += threads) {
        const uint pixel = element / channels_per_group;
        const uint channel = channel_start + element % channels_per_group;
        const float normalized = (input[pixel * channels + channel] - mean_value) * inverse_std;
        output[pixel * channels + channel] = ideogram46_vae_bf16(normalized * gamma[channel] + beta[channel]);
    }
}

kernel void ideogram46_vae_pad_bottom_right(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant uint &height [[buffer(2)]],
    constant uint &width [[buffer(3)]],
    constant uint &channels [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    uint padded_width = width + 1;
    if (index >= (height + 1) * padded_width * channels) {
        return;
    }
    uint pixel = index / channels;
    uint x = pixel % padded_width;
    uint y = pixel / padded_width;
    output[index] = (x < width && y < height)
        ? input[(y * width + x) * channels + index % channels]
        : 0.0f;
}
