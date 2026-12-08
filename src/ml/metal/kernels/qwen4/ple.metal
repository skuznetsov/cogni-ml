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
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint base = group.x * p.width;
    const uint batch_offset = group.y * p.channels;
    streams += batch_offset;
    keys += batch_offset;
    values += group.y * p.width;
    gated += batch_offset;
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

static inline void qwen4_ple_rms(
    device const float *gated,
    device const float *gamma,
    device float *destination,
    uint width,
    float eps,
    uint lane
) {
    float square = 0.0f;
    for (uint i = lane; i < width; i += 32) {
        float g = gated[i];
        square += g * g;
    }
    float scale = rsqrt(simd_sum(square) / float(width) + eps);
    for (uint i = lane; i < width; i += 32) {
        destination[i] = (gated[i] * scale) * gamma[i];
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
    qwen4_ple_rms(gated + base, gamma + base, history + destination, p.width, p.eps, lane);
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

kernel void qwen4_ple_normalize_batch(
    device const float *gated [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device float *normalized [[buffer(2)]],
    constant PleParams &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint base = group.x * p.width;
    uint destination = group.y * p.channels + base;
    gated += group.y * p.channels;
    qwen4_ple_rms(gated + base, gamma + base, normalized + destination, p.width, p.eps, lane);
}

kernel void qwen4_ple_convolve_batch(
    device const float *streams [[buffer(0)]],
    device const float *gated [[buffer(1)]],
    device const float *history [[buffer(2)]],
    device const uchar *filter [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant PleParams &p [[buffer(5)]],
    constant uint &filter_f16 [[buffer(6)]],
    device const float *normalized [[buffer(7)]],
    uint2 index [[thread_position_in_grid]]
) {
    const uint i = index.x;
    if (i >= p.channels) return;
    const uint position = p.position + index.y;
    const uint token_offset = index.y * p.channels;
    uint slots = (p.taps - 1) * p.dilation + 1;
    float conv = 0.0f;
    for (uint tap = 0; tap < p.taps; ++tap) {
        uint delay = (p.taps - 1 - tap) * p.dilation;
        if (delay > position) continue;
        uint offset = i * p.taps + tap;
        float weight = filter_f16 ? float(reinterpret_cast<device const half *>(filter)[offset])
                                  : reinterpret_cast<device const float *>(filter)[offset];
        const uint source = position - delay;
        // Until the tile commits, earlier positions are still in the ring.
        const float value = source < p.position
            ? history[(source % slots) * p.channels + i]
            : normalized[(source - p.position) * p.channels + i];
        conv += value * weight;
    }
    output[token_offset + i] = (streams[token_offset + i] + gated[token_offset + i]) +
        conv / (1.0f + exp(-conv));
}

kernel void qwen4_ple_commit_batch(
    device const float *normalized [[buffer(0)]],
    device float *history [[buffer(1)]],
    constant PleParams &p [[buffer(2)]],
    constant uint &tokens [[buffer(3)]],
    uint2 index [[thread_position_in_grid]]
) {
    if (index.x >= p.channels) return;
    const uint slots = (p.taps - 1) * p.dilation + 1;
    // Consecutive rows shorter than or equal to the ring have unique slots.
    const uint row = tokens - min(tokens, slots) + index.y;
    const uint slot = (p.position + row) % slots;
    history[slot * p.channels + index.x] = normalized[row * p.channels + index.x];
}
