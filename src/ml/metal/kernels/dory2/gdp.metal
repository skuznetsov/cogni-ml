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

// Scalar recurrence uses one auxiliary binding. Mode 1 records a trace.
// Mode 2 reads the previous bank and writes a complete successor bank.
constant uint DORY2_TRACE = 1u;
constant uint DORY2_PREVIOUS = 2u;

// History is [channel, time], with oldest-first time contiguous as in ggml.
kernel void dory2_gdp_conv(
    device float *history [[buffer(0)]],
    device const float *mixed [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *conv [[buffer(3)]],
    constant uint &channels [[buffer(4)]],
    constant uint &width [[buffer(5)]],
    device float *aux [[buffer(6)]],
    constant uint &mode [[buffer(7)]],
    constant uint &normalize_from [[buffer(8)]],
    uint ch [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]])
{
    if (ch >= channels) return;
    device const float *prior = mode == DORY2_PREVIOUS ? aux : history;
    float sum = 0.0f;
    for (uint t = 0; t + 1 < width; ++t) {
        float x = prior[ch * (width - 1) + t];
        sum += x * weights[ch * width + t];
        if (t > 0) history[ch * (width - 1) + t - 1] = x;
    }
    sum += mixed[ch] * weights[ch * width + width - 1];
    history[ch * (width - 1) + width - 2] = mixed[ch];
    float activated = dory2_silu(sum);
    // Aligned groups in the Q/K suffix each own exactly one head.
    // Redundant ordered sums preserve the scalar FP32 reduction without a
    // second grid or a second device-memory pass over the activations.
    threadgroup float qk[64];
    if (ch >= normalize_from) {
        qk[lane] = activated;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float squares = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 64; ++i) squares += qk[i] * qk[i];
        conv[ch] = activated * rsqrt(squares + 1e-6f);
    } else {
        conv[ch] = activated;
    }
    if (mode == DORY2_TRACE) {
        aux[ch] = sum;
        aux[channels + ch] = activated;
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

// One 32-lane SIMD group owns a state row. Each lane keeps up to two
// contiguous-key elements in registers across all three ordered updates.
// The normal path writes state only after the last update. Trace layout is
// identical to dory2_gdp_delta, including each intermediate state and output.
__attribute__((always_inline)) static inline void dory2_gdp_delta_row(
    device float *state, device const float *conv, device const float *alpha,
    device const float *beta, device const float *dt_bias, device const float *ssm_a,
    device float *core, device const float *previous, device float *trace,
    uint key_size, uint key_heads, uint value_size, uint value_heads, uint steps,
    uint mode, uint lane, uint row)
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
    uint q = steps * vd + steps * kd + kh * key_size;
    float q0 = has0 ? conv[q + i0] : 0.0f;
    float q1 = has1 ? conv[q + i1] : 0.0f;
    float decay = exp(dory2_softplus(alpha[head] + dt_bias[head]) * ssm_a[head]);
    device const float *prior = mode == DORY2_PREVIOUS ? previous : state;
    float s0 = has0 ? prior[base + i0] * decay : 0.0f;
    float s1 = has1 ? prior[base + i1] * decay : 0.0f;
    float scale = rsqrt(float(key_size));

    #pragma unroll
    for (uint step = 0; step < 3; ++step) {
        uint k = steps * vd + step * kd + kh * key_size;
        float k0 = has0 ? conv[k + i0] : 0.0f;
        float k1 = has1 ? conv[k + i1] : 0.0f;
        float dot = simd_sum(s0 * k0 + s1 * k1);
        float b = dory2_sigmoid(beta[step * value_heads + head]);
        float delta = (conv[step * vd + row] - dot) * b;
        s0 += k0 * delta;
        s1 += k1 * delta;
        if (mode == DORY2_TRACE) {
            uint trace_base = step * vd * key_size + base;
            if (has0) trace[trace_base + i0] = s0;
            if (has1) trace[trace_base + i1] = s1;
        }
        if (mode == DORY2_TRACE || step == 2) {
            float out = simd_sum(s0 * q0 + s1 * q1) * scale;
            if (lane == 0) {
                if (mode == DORY2_TRACE) trace[steps * vd * key_size + step * vd + row] = out;
                if (step == 2) core[row] = out;
            }
        }
    }
    if (has0) state[base + i0] = s0;
    if (has1) state[base + i1] = s1;
}

kernel void dory2_gdp_delta_simd(
    device float *state [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *alpha [[buffer(2)]],
    device const float *beta [[buffer(3)]],
    device const float *dt_bias [[buffer(4)]],
    device const float *ssm_a [[buffer(5)]],
    device float *core [[buffer(6)]],
    device float *aux [[buffer(7)]],
    constant uint &key_size [[buffer(8)]],
    constant uint &key_heads [[buffer(9)]],
    constant uint &value_size [[buffer(10)]],
    constant uint &value_heads [[buffer(11)]],
    constant uint &steps [[buffer(12)]],
    constant uint &mode [[buffer(13)]],
    uint lane [[thread_index_in_simdgroup]],
    uint row [[threadgroup_position_in_grid]])
{
    dory2_gdp_delta_row(state, conv, alpha, beta, dt_bias, ssm_a, core, aux, aux,
                        key_size, key_heads, value_size, value_heads, steps, mode, lane, row);
}

// Four SIMD groups per threadgroup, one row per SIMD group. The host only
// dispatches this entry for the exact canonical shape with a distinct prior
// bank and no trace. Each row writes a disjoint region of the successor.
kernel void dory2_gdp_delta_previous_64x8x32x96(
    device float *state [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *alpha [[buffer(2)]],
    device const float *beta [[buffer(3)]],
    device const float *dt_bias [[buffer(4)]],
    device const float *ssm_a [[buffer(5)]],
    device float *core [[buffer(6)]],
    device const float *previous [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    uint row = group * 4u + simd;
    dory2_gdp_delta_row(state, conv, alpha, beta, dt_bias, ssm_a, core, previous, nullptr,
                        64u, 8u, 32u, 96u, 3u, DORY2_PREVIOUS, lane, row);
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

// The default head has twelve values per lane. Cache the SiLU products
// and reproduce the lane-zero tree of dory2_gdp_post with SIMD shuffles.
kernel void dory2_gdp_post_384(
    device const float *core [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *norm [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &group_width [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    uint start = group * 384 + lane;
    float values[12];
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 12; ++i) {
        uint pos = start + i * 32;
        float x = core[pos] * dory2_silu(z[pos]);
        values[i] = x;
        sum += x * x;
    }
    for (ushort stride = 16; stride > 0; stride >>= 1) {
        sum += simd_shuffle_xor(sum, stride);
    }
    float inv = rsqrt(simd_broadcast(sum, 0) / float(group_width) + eps);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 12; ++i) {
        uint pos = start + i * 32;
        output[pos] = values[i] * inv * norm[pos];
    }
}

// A queued head has 384 channels. Share the gated values across SIMD
// groups, then repeat the same ordered 12-term fold and shuffle tree in
// each group. The barrier precedes every read of another group's values.
kernel void dory2_gdp_post_384_parallel(
    device const float *core [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *norm [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &group_width [[buffer(4)]],
    constant float &eps [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    threadgroup float values[384];
    const uint pos = group * 384u + tid;
    const float x = core[pos] * dory2_silu(z[pos]);
    values[tid] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 12; ++i) {
        float v = values[lane + i * 32u];
        sum += v * v;
    }
    for (ushort stride = 16; stride > 0; stride >>= 1) {
        sum += simd_shuffle_xor(sum, stride);
    }
    const float inv = rsqrt(simd_broadcast(sum, 0) / float(group_width) + eps);
    output[pos] = x * inv * norm[pos];
}
