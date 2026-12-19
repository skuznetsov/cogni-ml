#include <metal_stdlib>
using namespace metal;

inline float preview_bf16(float x) {
    uint b = as_type<uint>(x);
    return as_type<float>((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}

// Interpolate inside one VAE before its final activation. Ideogram rounds
// both the sigmoid and the product. The source features are never mutated.
kernel void studio_preview_features(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* scratch [[buffer(2)]],
    constant float& t [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= 512u * 512u * channels) return;
    const float x = mix(a[i], b[i], t);
    const float e = exp(-abs(x));
    const float sigmoid = (x >= 0.0f ? 1.0f : e) / (1.0f + e);
    scratch[i] = channels == 128 ? preview_bf16(x * preview_bf16(sigmoid)) : x * sigmoid;
}

// One SIMD group per output pixel, with up to four output channels in
// registers. This reduction order is for drafts only.
kernel void studio_preview_project(
    device const float* features [[buffer(0)]],
    device const float4* weights [[buffer(1)]],
    device uchar4* rgba [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint pixel = tid / 32;
    if (pixel >= 512u * 512u) return;
    const int x = int(pixel % 512), y = int(pixel / 512);
    float4 sum = 0.0f;
    for (int j = 0; j < 9; ++j) {
        const int xx = x + j % 3 - 1, yy = y + j / 3 - 1;
        if (uint(xx) >= 512u || uint(yy) >= 512u) continue;
        const uint base = (uint(yy) * 512u + uint(xx)) * channels;
        for (uint c = lane; c < channels; c += 32)
            sum = fma(weights[j * channels + c], float4(features[base + c]), sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        sum += weights[9 * channels];
        if (channels == 128) {
            sum = float4(preview_bf16(sum.r), preview_bf16(sum.g), preview_bf16(sum.b), 1.0f);
        }
        rgba[pixel] = uchar4(rint(clamp((sum + 1.0f) * 127.5f, 0.0f, 255.0f)));
    }
}

// The residual map is HWC with two contiguous channel vectors per pixel.
kernel void studio_preview_features_residual(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* scratch [[buffer(2)]],
    constant float& t [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    device const float* delta [[buffer(5)]],
    constant uint& interval [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= 512u * 512u * channels) return;
    float x = mix(a[i], b[i], t);
    if (t > 0.0f && t < 1.0f) {
        uint pixel = i / channels, channel = i % channels;
        x += (4.0f * t * (1.0f - t)) * delta[(pixel * 2u + interval) * channels + channel];
    }
    const float e = exp(-abs(x));
    const float sigmoid = (x >= 0.0f ? 1.0f : e) / (1.0f + e);
    scratch[i] = channels == 128 ? preview_bf16(x * preview_bf16(sigmoid)) : x * sigmoid;
}
