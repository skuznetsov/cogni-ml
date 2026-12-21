#include <metal_stdlib>
using namespace metal;

// BF16 matrices are expanded inside Qwen4 BatchProjection. All activations,
// including the 72-wide attention heads, stay FP32 through the final merger.
kernel void q4v_norm(device const float *x [[buffer(0)]],
                     device const float *weight [[buffer(1)]],
                     device const float *bias [[buffer(2)]],
                     device float *y [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint base = row * 1152;
    float sum = 0.0f;
    for (uint j = lane; j < 1152; j += 32) sum += x[base+j];
    float mean = simd_sum(sum) / 1152.0f;
    float variance = 0.0f;
    for (uint j = lane; j < 1152; j += 32) {
        float v = x[base+j] - mean;
        variance += v*v;
    }
    float scale = rsqrt(simd_sum(variance) / 1152.0f + 1e-6f);
    for (uint j = lane; j < 1152; j += 32)
        y[base+j] = (x[base+j] - mean) * scale * weight[j] + bias[j];
}

// The merger uses erf GELU. The transformer MLP uses tanh GELU.
inline float q4v_erf(float x) {
    const float a = abs(x), t = 1.0f / (1.0f + 0.3275911f * a);
    const float p = (((((1.061405429f * t - 1.453152027f) * t)
                       + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return copysign(1.0f - p * exp(-a*a), x);
}

kernel void q4v_finish(device float *x [[buffer(0)]],
                       device const float *bias [[buffer(1)]],
                       device const float *skip [[buffer(2)]],
                       constant uint &width [[buffer(3)]],
                       constant uint &mode [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    float v = x[i] + bias[i % width];
    if (mode == 1) v += skip[i];
    if (mode == 2) v = abs(v) >= 10.0f ? max(v, 0.0f)
        : 0.5f * v * (1.0f + tanh(0.7978845608028654f * (v + 0.044715f * v*v*v)));
    if (mode == 3) v = 0.5f * v * (1.0f + q4v_erf(v * 0.7071067811865475f));
    x[i] = v;
}

// One thread owns a split-half pair in each of Q, K and V. Rotate Q in
// place. Store K as [head, channel, patch] so adjacent score lanes read
// adjacent keys. V uses [head, patch, channel] for the value reduction.
kernel void q4v_rope(device float *qkv [[buffer(0)]],
                     device const float *cs [[buffer(1)]],
                     device const float *sn [[buffer(2)]],
                     device float *keys [[buffer(3)]],
                     device float *values [[buffer(4)]],
                     constant uint &rows [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    const uint row = i / 576, j = i % 576, head = j / 36, d = j % 36;
    const uint p = row * 72 + d;
    const uint a = row * 3456 + head * 72 + d;
    const float x = qkv[a], y = qkv[a + 36];
    qkv[a] = x * cs[p] - y * sn[p];
    qkv[a + 36] = y * cs[p] + x * sn[p];
    const uint k = (head * 72 + d) * rows + row;
    const float u = qkv[a + 1152], v = qkv[a + 1152 + 36];
    keys[k] = u * cs[p] - v * sn[p];
    keys[k + 36 * rows] = v * cs[p] + u * sn[p];
    const uint dest = (head * rows + row) * 72 + d;
    values[dest] = qkv[a + 2304];
    values[dest + 36] = qkv[a + 2304 + 36];
}

// One threadgroup owns a bidirectional softmax row. All key positions
// participate even when the projection is split into multiple batches.
kernel void q4v_attention(device const float *qkv [[buffer(0)]],
                          device float *output [[buffer(1)]],
                          constant uint &rows [[buffer(2)]],
                          device const float *keys [[buffer(3)]],
                          device const float *values [[buffer(4)]],
                          threadgroup float *scores [[threadgroup(0)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint t [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float stats[4];
    const uint h = group.x * 72;
    const uint query = group.y * 3456 + h;
    float peak = -INFINITY;
    for (uint j = t; j < rows; j += 128) {
        uint key = h * rows + j;
        float s = 0.0f;
        for (uint k = 0; k < 72; ++k) s += qkv[query+k] * keys[key+k*rows];
        s *= 0.11785113019775793f;
        scores[j] = s;
        peak = max(peak, s);
    }
    peak = simd_max(peak);
    if (lane == 0) stats[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = simd_max(lane < 4 ? stats[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint j = t; j < rows; j += 128) {
        scores[j] = exp(scores[j] - peak);
        sum += scores[j];
    }
    sum = simd_sum(sum);
    if (lane == 0) stats[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < 4 ? stats[lane] : 0.0f);
    if (t < 72) {
        float v = 0.0f;
        for (uint j = 0; j < rows; ++j)
            v += scores[j] * values[h * rows + j * 72 + t];
        output[group.y * 1152 + h + t] = v / sum;
    }
}
