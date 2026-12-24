#include <metal_stdlib>
using namespace metal;

// Match the FP32 operations used by gdp.metal.
static inline float dory2_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + exp(-x));
    float e = exp(x);
    return e / (1.0f + e);
}

static inline float dory2_silu(float x) {
    return x * dory2_sigmoid(x);
}

static inline float dory2_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

// Each thread computes one (token, channel) from the original history and
// token-major input. History is read-only until the separate update dispatch.
kernel void dory2_gdp_prefill_conv(
    device const float *history [[buffer(0)]],
    device const float *mixed [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *conv [[buffer(3)]],
    constant uint &channels [[buffer(4)]],
    constant uint &width [[buffer(5)]],
    constant uint &count [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= count * channels) return;
    uint token = i / channels;
    uint ch = i % channels;
    uint history_width = width - 1;
    float sum = 0.0f;
    for (uint t = 0; t < history_width; ++t) {
        int source = int(token) + int(t) - int(history_width);
        float x = source < 0
            ? history[ch * history_width + uint(source + int(history_width))]
            : mixed[uint(source) * channels + ch];
        sum += x * weights[ch * width + t];
    }
    sum += mixed[token * channels + ch] * weights[ch * width + history_width];
    conv[i] = dory2_silu(sum);
}

// Run after convolution has consumed the old history. Within a channel the
// forward shift reads only later entries, so no thread reads a written entry.
kernel void dory2_gdp_prefill_history(
    device float *history [[buffer(0)]],
    device const float *mixed [[buffer(1)]],
    constant uint &channels [[buffer(2)]],
    constant uint &width [[buffer(3)]],
    constant uint &count [[buffer(4)]],
    uint ch [[thread_position_in_grid]])
{
    if (ch >= channels) return;
    uint history_width = width - 1;
    uint base = ch * history_width;
    for (uint t = 0; t < history_width; ++t) {
        uint source = t + count;
        history[base + t] = source < history_width
            ? history[base + source]
            : mixed[(source - history_width) * channels + ch];
    }
}

// The head-local accumulation order is identical to dory2_gdp_norm_qk.
kernel void dory2_gdp_prefill_norm_qk(
    device float *conv [[buffer(0)]],
    constant uint &channels [[buffer(1)]],
    constant uint &value_dim [[buffer(2)]],
    constant uint &key_size [[buffer(3)]],
    constant uint &key_heads [[buffer(4)]],
    constant uint &steps [[buffer(5)]],
    constant uint &count [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    uint heads = (steps + 1) * key_heads;
    if (index >= count * heads) return;
    uint token = index / heads;
    uint head = index % heads;
    uint start = token * channels + steps * value_dim + head * key_size;
    float sum = 0.0f;
    for (uint i = 0; i < key_size; ++i) {
        float x = conv[start + i];
        sum += x * x;
    }
    float inv = rsqrt(sum + 1e-6f);
    for (uint i = 0; i < key_size; ++i) conv[start + i] *= inv;
}

// One SIMD group owns a state row through every token and all three steps.
// The pair of per-lane FP32 registers follows dory2_gdp_delta_simd's arithmetic
// and SIMD reductions. Only the final state is written to persistent storage.
kernel void dory2_gdp_prefill_delta_simd(
    device float *state [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *alpha [[buffer(2)]],
    device const float *beta [[buffer(3)]],
    device const float *dt_bias [[buffer(4)]],
    device const float *ssm_a [[buffer(5)]],
    device float *core [[buffer(6)]],
    constant uint &channels [[buffer(7)]],
    constant uint &key_size [[buffer(8)]],
    constant uint &key_heads [[buffer(9)]],
    constant uint &value_size [[buffer(10)]],
    constant uint &value_heads [[buffer(11)]],
    constant uint &count [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint row [[threadgroup_position_in_grid]])
{
    uint vd = value_size * value_heads;
    if (row >= vd) return;
    uint kd = key_size * key_heads;
    uint head = row / value_size;
    uint kh = head / (value_heads / key_heads);
    uint base = row * key_size;
    uint i0 = lane;
    uint i1 = lane + 32;
    bool has0 = i0 < key_size;
    bool has1 = i1 < key_size;
    float s0 = has0 ? state[base + i0] : 0.0f;
    float s1 = has1 ? state[base + i1] : 0.0f;
    float scale = rsqrt(float(key_size));

    for (uint token = 0; token < count; ++token) {
        uint offset = token * channels;
        uint q = offset + 3 * vd + 3 * kd + kh * key_size;
        float q0 = has0 ? conv[q + i0] : 0.0f;
        float q1 = has1 ? conv[q + i1] : 0.0f;
        float decay = exp(dory2_softplus(alpha[token * value_heads + head] + dt_bias[head]) * ssm_a[head]);
        // A new single-token dispatch initializes absent lanes to zero.
        s0 = has0 ? s0 * decay : 0.0f;
        s1 = has1 ? s1 * decay : 0.0f;

        #pragma unroll
        for (uint step = 0; step < 3; ++step) {
            uint k = offset + 3 * vd + step * kd + kh * key_size;
            float k0 = has0 ? conv[k + i0] : 0.0f;
            float k1 = has1 ? conv[k + i1] : 0.0f;
            float dot = simd_sum(s0 * k0 + s1 * k1);
            float b = dory2_sigmoid(beta[(token * 3 + step) * value_heads + head]);
            float delta = (conv[offset + step * vd + row] - dot) * b;
            s0 += k0 * delta;
            s1 += k1 * delta;
            if (step == 2) {
                float out = simd_sum(s0 * q0 + s1 * q1) * scale;
                if (lane == 0) core[token * vd + row] = out;
            }
        }
    }
    if (has0) state[base + i0] = s0;
    if (has1) state[base + i1] = s1;
}

// Each threadgroup owns one token's normalization group. The reduction order
// and learned scale indexing match dory2_gdp_post.
kernel void dory2_gdp_prefill_post(
    device const float *core [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *norm [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &group_width [[buffer(4)]],
    constant uint &groups [[buffer(5)]],
    constant float &eps [[buffer(6)]],
    uint lane [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    threadgroup float partial[32];
    uint start = group * group_width;
    uint norm_start = (group % groups) * group_width;
    float sum = 0.0f;
    for (uint i = lane; i < group_width; i += 32) {
        float x = core[start + i] * dory2_silu(z[start + i]);
        sum += x * x;
    }
    partial[lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 16; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(partial[0] / float(group_width) + eps);
    for (uint i = lane; i < group_width; i += 32) {
        float x = core[start + i] * dory2_silu(z[start + i]);
        output[start + i] = x * inv * norm[norm_start + i];
    }
}
