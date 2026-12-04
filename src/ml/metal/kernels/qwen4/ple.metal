#include <metal_stdlib>
using namespace metal;

struct PleParams {
    uint width;
    uint channels;
    uint taps;
    uint dilation;
    uint position;
    float eps;
};

kernel void qwen4_ple_gate(
    device const float *streams [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const float *values [[buffer(2)]],
    device const float *key_gamma [[buffer(3)]],
    device const float *query_gamma [[buffer(4)]],
    device float *gated [[buffer(5)]],
    constant PleParams &p [[buffer(6)]],
    uint stream [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint base = stream * p.width;
    float key_square = 0.0f;
    float query_square = 0.0f;
    float dot = 0.0f;
    for (uint i = lane; i < p.width; i += 32) {
        float k = keys[base + i];
        float q = streams[base + i];
        key_square += k * k;
        query_square += q * q;
        dot += (k * key_gamma[base + i]) * (q * query_gamma[base + i]);
    }
    float width = float(p.width);
    float key_scale = rsqrt(simd_sum(key_square) / width + p.eps);
    float query_scale = rsqrt(simd_sum(query_square) / width + p.eps);
    float score = simd_sum(dot) * key_scale * query_scale * rsqrt(width);
    float root = sign(score) * sqrt(max(abs(score), 1.0e-6f));
    float gate = 1.0f / (1.0f + exp(-root));
    for (uint i = lane; i < p.width; i += 32) {
        gated[base + i] = values[i] * gate;
    }
}

kernel void qwen4_ple_normalize(
    device const float *gated [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device float *history [[buffer(2)]],
    constant PleParams &p [[buffer(3)]],
    uint stream [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint base = stream * p.width;
    uint slots = (p.taps - 1) * p.dilation + 1;
    uint destination = (p.position % slots) * p.channels + base;
    float square = 0.0f;
    for (uint i = lane; i < p.width; i += 32) {
        float g = gated[base + i];
        square += g * g;
    }
    float scale = rsqrt(simd_sum(square) / float(p.width) + p.eps);
    for (uint i = lane; i < p.width; i += 32) {
        history[destination + i] = (gated[base + i] * scale) * gamma[base + i];
    }
}

kernel void qwen4_ple_convolve(
    device const float *streams [[buffer(0)]],
    device const float *gated [[buffer(1)]],
    device const float *history [[buffer(2)]],
    device const uchar *filter [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant PleParams &p [[buffer(5)]],
    constant uint &filter_f16 [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.channels) return;
    uint slots = (p.taps - 1) * p.dilation + 1;
    float conv = 0.0f;
    for (uint tap = 0; tap < p.taps; ++tap) {
        uint delay = (p.taps - 1 - tap) * p.dilation;
        if (delay > p.position) continue;
        uint offset = i * p.taps + tap;
        float weight = filter_f16 ? float(reinterpret_cast<device const half *>(filter)[offset])
                                  : reinterpret_cast<device const float *>(filter)[offset];
        uint slot = (p.position - delay) % slots;
        conv += history[slot * p.channels + i] * weight;
    }
    output[i] = (streams[i] + gated[i]) + conv / (1.0f + exp(-conv));
}
