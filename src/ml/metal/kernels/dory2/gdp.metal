#include <metal_stdlib>
using namespace metal;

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

kernel void dory2_gdp_zero(
    device float *dst [[buffer(0)]],
    constant uint &count [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    if (i < count) dst[i] = 0.0f;
}

// History is [channel, time], with oldest-first time contiguous as in ggml.
kernel void dory2_gdp_conv(
    device float *history [[buffer(0)]],
    device const float *mixed [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *conv [[buffer(3)]],
    constant uint &channels [[buffer(4)]],
    constant uint &width [[buffer(5)]],
    device float *trace [[buffer(6)]],
    constant uint &trace_enabled [[buffer(7)]],
    uint ch [[thread_position_in_grid]])
{
    if (ch >= channels) return;
    float sum = 0.0f;
    for (uint t = 0; t + 1 < width; ++t) {
        float x = history[ch * (width - 1) + t];
        sum += x * weights[ch * width + t];
        if (t > 0) history[ch * (width - 1) + t - 1] = x;
    }
    sum += mixed[ch] * weights[ch * width + width - 1];
    history[ch * (width - 1) + width - 2] = mixed[ch];
    float activated = dory2_silu(sum);
    conv[ch] = activated;
    if (trace_enabled) {
        trace[ch] = sum;
        trace[channels + ch] = activated;
    }
}

// Normalize each step-major K head and the single Q head set.
// ggml's RMSNorm(eps / key_size) followed by /sqrt(key_size) is
// x / sqrt(sum(x*x) + eps), with eps = 1e-6.
kernel void dory2_gdp_norm_qk(
    device float *conv [[buffer(0)]],
    constant uint &value_dim [[buffer(1)]],
    constant uint &key_dim [[buffer(2)]],
    constant uint &key_size [[buffer(3)]],
    constant uint &key_heads [[buffer(4)]],
    constant uint &steps [[buffer(5)]],
    uint head [[thread_position_in_grid]])
{
    if (head >= (steps + 1) * key_heads) return;
    uint start = steps * value_dim + head * key_size;
    float sum = 0.0f;
    for (uint i = 0; i < key_size; ++i) {
        float x = conv[start + i];
        sum += x * x;
    }
    float inv = rsqrt(sum + 1e-6f);
    for (uint i = 0; i < key_size; ++i) conv[start + i] *= inv;
}

// Each thread owns one contiguous state row [value_head, value, key].
// Separate dispatches preserve ordered updates. Decay applies only to step 0.
kernel void dory2_gdp_delta(
    device float *state [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *alpha [[buffer(2)]],
    device const float *beta [[buffer(3)]],
    device const float *dt_bias [[buffer(4)]],
    device const float *ssm_a [[buffer(5)]],
    device float *core [[buffer(6)]],
    device float *trace [[buffer(7)]],
    constant uint &key_size [[buffer(8)]],
    constant uint &key_heads [[buffer(9)]],
    constant uint &value_size [[buffer(10)]],
    constant uint &value_heads [[buffer(11)]],
    constant uint &steps [[buffer(12)]],
    constant uint &step [[buffer(13)]],
    constant uint &trace_enabled [[buffer(14)]],
    uint row [[thread_position_in_grid]])
{
    uint vd = value_size * value_heads;
    if (row >= vd) return;
    uint kd = key_size * key_heads;
    uint head = row / value_size;
    uint kh = head / (value_heads / key_heads);
    uint k = steps * vd + step * kd + kh * key_size;
    uint q = steps * vd + steps * kd + kh * key_size;
    uint v = step * vd + row;
    uint base = row * key_size;
    float decay = step == 0 ? exp(dory2_softplus(alpha[head] + dt_bias[head]) * ssm_a[head]) : 1.0f;
    float b = dory2_sigmoid(beta[step * value_heads + head]);
    float dot = 0.0f;
    for (uint i = 0; i < key_size; ++i) {
        float s = state[base + i] * decay;
        state[base + i] = s;
        dot += s * conv[k + i];
    }
    float delta = (conv[v] - dot) * b;
    float out = 0.0f;
    for (uint i = 0; i < key_size; ++i) {
        float s = state[base + i] + conv[k + i] * delta;
        state[base + i] = s;
        out += s * conv[q + i];
        if (trace_enabled) trace[step * vd * key_size + base + i] = s;
    }
    out *= rsqrt(float(key_size));
    core[row] = out;
    if (trace_enabled) trace[steps * vd * key_size + step * vd + row] = out;
}

// SiLU output gate precedes RMS normalization over contiguous value-head
// groups. The learned norm scale is per value channel.
kernel void dory2_gdp_post(
    device const float *core [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *norm [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &group_width [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    threadgroup float partial[32];
    uint start = group * group_width;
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
        output[start + i] = x * inv * norm[start + i];
    }
}
