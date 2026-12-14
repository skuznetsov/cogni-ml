#include <metal_stdlib>
using namespace metal;

kernel void qwen_image21_vae_silu(
    device float* values [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    const float x = values[index];
    float sigmoid;
    if (x >= 0.0f) {
        sigmoid = 1.0f / (1.0f + exp(-x));
    } else {
        const float exponential = exp(x);
        sigmoid = exponential / (1.0f + exponential);
    }
    values[index] = x * sigmoid;
}

kernel void qwen_image21_vae_rms_norm(
    device const float* input [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& height [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint pixel [[thread_position_in_grid]]) {
    const uint pixels = height * width;
    if (pixel >= pixels) return;

    const uint base = pixel * channels;
    float squared_norm = 0.0f;
    for (uint channel = 0; channel < channels; ++channel) {
        const float value = input[base + channel];
        squared_norm += value * value;
    }
    const float norm = max(sqrt(squared_norm), 1.0e-12f);
    for (uint channel = 0; channel < channels; ++channel) {
        const float normalized = input[base + channel] / norm;
        output[base + channel] = normalized * scale * gamma[channel];
    }
}

kernel void qwen_image21_vae_split_qkv(
    device const float* input [[buffer(0)]],
    device float* query [[buffer(1)]],
    device float* key [[buffer(2)]],
    device float* value [[buffer(3)]],
    constant uint& sequence [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= sequence * channels) return;
    const uint row = index / channels;
    const uint channel = index - row * channels;
    const uint input_base = row * channels * 3;
    query[index] = input[input_base + channel];
    key[index] = input[input_base + channels + channel];
    value[index] = input[input_base + channels * 2 + channel];
}

kernel void qwen_image21_vae_dup_upsample_add(
    device const float* input [[buffer(0)]],
    device const float* learned [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& height [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant uint& input_channels [[buffer(5)]],
    constant uint& output_channels [[buffer(6)]],
    constant uint& temporal_factor [[buffer(7)]],
    constant uint& repeats [[buffer(8)]],
    uint3 position [[thread_position_in_grid]]) {
    const uint output_width = width * 2;
    const uint output_height = height * 2;
    const uint x = position.x;
    const uint y = position.y;
    const uint channel = position.z;
    if (x >= output_width || y >= output_height || channel >= output_channels) return;

    const uint sub_x = x & 1u;
    const uint sub_y = y & 1u;
    const uint factor = temporal_factor * 4u;
    const uint temporal_index = temporal_factor - 1u;
    const uint expanded_channel = channel * factor + temporal_index * 4u + sub_y * 2u + sub_x;
    const uint source_channel = expanded_channel / repeats;
    if (source_channel >= input_channels) return;

    const uint source_y = y / 2u;
    const uint source_x = x / 2u;
    const uint source_index = (source_y * width + source_x) * input_channels + source_channel;
    const uint output_index = (y * output_width + x) * output_channels + channel;
    output[output_index] = input[source_index] + learned[output_index];
}

kernel void qwen_image21_vae_pad_right_bottom(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& height [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    const uint output_width = width + 1u;
    const uint output_height = height + 1u;
    const uint output_count = output_height * output_width * channels;
    if (index >= output_count) return;

    const uint channel = index % channels;
    const uint pixel = index / channels;
    const uint x = pixel % output_width;
    const uint y = pixel / output_width;
    if (x < width && y < height) {
        output[index] = input[(y * width + x) * channels + channel];
    } else {
        output[index] = 0.0f;
    }
}

kernel void qwen_image21_vae_avg_down3d_shortcut(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& height [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    constant uint& input_channels [[buffer(4)]],
    constant uint& output_channels [[buffer(5)]],
    constant uint& temporal_factor [[buffer(6)]],
    constant uint& spatial_factor [[buffer(7)]],
    constant uint& group_size [[buffer(8)]],
    uint3 position [[thread_position_in_grid]]) {
    const uint output_width = width / spatial_factor;
    const uint output_height = height / spatial_factor;
    const uint x = position.x;
    const uint y = position.y;
    const uint channel = position.z;
    if (x >= output_width || y >= output_height || channel >= output_channels) return;

    const uint factor = temporal_factor * spatial_factor * spatial_factor;
    float sum = 0.0f;
    for (uint group = 0; group < group_size; ++group) {
        const uint expanded = channel * group_size + group;
        const uint source_channel = expanded / factor;
        const uint within = expanded % factor;
        const uint temporal_slot = within / (spatial_factor * spatial_factor);
        const uint within_spatial = within % (spatial_factor * spatial_factor);
        const uint sub_y = within_spatial / spatial_factor;
        const uint sub_x = within_spatial % spatial_factor;

        // QwenImage21AvgDown3D pads one frame on the left before its reshape.
        if (temporal_factor == 2u && temporal_slot == 0u) continue;
        if (source_channel >= input_channels) continue;
        const uint source_y = y * spatial_factor + sub_y;
        const uint source_x = x * spatial_factor + sub_x;
        const uint source_index = (source_y * width + source_x) * input_channels + source_channel;
        sum += input[source_index];
    }

    output[(y * output_width + x) * output_channels + channel] = sum / float(group_size);
}

kernel void qwen_image21_vae_denormalize_latents(
    device const float* latents [[buffer(0)]],
    constant const float* means [[buffer(1)]],
    constant const float* stds [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (index >= count) return;
    const uint channel = index % channels;
    const float scaled = latents[index] * stds[channel];
    output[index] = scaled + means[channel];
}

kernel void qwen_image21_vae_posterior_mode_normalize(
    device const float* posterior [[buffer(0)]],
    device const float* means [[buffer(1)]],
    device const float* stds [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    constant uint& channels [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    const uint channel = index % channels;
    const uint pixel = index / channels;
    const float mode = posterior[pixel * channels * 2u + channel];
    output[index] = (mode - means[channel]) / stds[channel];
}
