#include <metal_stdlib>
using namespace metal;

kernel void qwen4_recurrent_zero(
    device float* state [[buffer(0)]],
    constant uint& elements [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < elements) state[gid] = 0.0f;
}

// One thread owns one projected Q/K/V channel. State is [conv_k - 1, qkv_dim]
// and the current projected channel is appended at the end of the filter.
kernel void qwen4_recurrent_conv(
    device float* state [[buffer(0)]],
    device const float* qkvz [[buffer(1)]],
    device const float* conv1d [[buffer(2)]],
    device float* qkv [[buffer(3)]],
    constant uint& qkv_dim [[buffer(4)]],
    constant uint& conv_k [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= qkv_dim) return;

    float acc = 0.0f;
    const uint weight_base = gid * conv_k;
    for (uint t = 0; t + 1 < conv_k; ++t) {
        const float cur = state[t * qkv_dim + gid];
        acc += cur * conv1d[weight_base + t];
        if (t > 0) state[(t - 1) * qkv_dim + gid] = cur;
    }
    const float mixed = qkvz[gid];
    acc += mixed * conv1d[weight_base + conv_k - 1];
    if (conv_k > 1) state[(conv_k - 2) * qkv_dim + gid] = mixed;

    const float sigmoid = 1.0f / (1.0f + exp(-acc));
    qkv[gid] = acc * sigmoid;
}

// Normalize each Q and K head independently. The dispatch uses one SIMD group
// for each (Q/K, head) pair and keeps the Qwen4 checkpoint's tiled head order.
kernel void qwen4_recurrent_norm_qk(
    device float* qkv [[buffer(0)]],
    constant uint& group_count [[buffer(1)]],
    constant uint& state_size [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint head = group % group_count;
    const uint which = group / group_count;
    const uint key_dim = group_count * state_size;
    const uint base = (which == 0 ? 0 : key_dim) + head * state_size;

    float sum_sq = 0.0f;
    for (uint d = lane; d < state_size; d += 32) {
        const float value = qkv[base + d];
        sum_sq += value * value;
    }
    const float inv_norm = rsqrt(simd_sum(sum_sq) + eps);
    for (uint d = lane; d < state_size; d += 32) {
        qkv[base + d] *= inv_norm;
    }
}

inline float qwen4_sigmoid(float value)
{
    return 1.0f / (1.0f + exp(-value));
}

inline float qwen4_softplus(float value)
{
    if (value > 20.0f) return value;
    if (value < -20.0f) return exp(value);
    return log(1.0f + exp(value));
}

// One thread owns one [value head, value row]. This preserves the CPU order:
// decay the row, predict from K, apply the beta correction, then read with Q.
// GGUF-converted Qwen4 weights are tiled, so each value head uses K/Q head h %
// group_count (not the grouped HF mapping h / (value_heads / group_count)).
kernel void qwen4_recurrent_delta_step(
    device float* state [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const float* beta_alpha [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* ssm_a [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint& recurrent_offset [[buffer(6)]],
    constant uint& group_count [[buffer(7)]],
    constant uint& value_heads [[buffer(8)]],
    constant uint& state_size [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total_rows = value_heads * state_size;
    if (gid >= total_rows) return;

    const uint head = gid / state_size;
    const uint row = gid - head * state_size;
    const uint key_head = head % group_count;
    const uint key_base = key_head * state_size;
    const uint value_base = 2 * group_count * state_size + head * state_size;
    const uint matrix_base = recurrent_offset + head * state_size * state_size + row * state_size;

    const float beta = qwen4_sigmoid(beta_alpha[head]);
    const float alpha = beta_alpha[value_heads + head] + dt_bias[head];
    const float decay = exp(qwen4_softplus(alpha) * ssm_a[head]);

    float predicted = 0.0f;
    for (uint col = 0; col < state_size; ++col) {
        const float decayed = state[matrix_base + col] * decay;
        state[matrix_base + col] = decayed;
        predicted += decayed * qkv[key_base + group_count * state_size + col];
    }

    const float correction = beta * (qkv[value_base + row] - predicted);
    for (uint col = 0; col < state_size; ++col) {
        state[matrix_base + col] += qkv[key_base + group_count * state_size + col] * correction;
    }

    float result = 0.0f;
    for (uint col = 0; col < state_size; ++col) {
        result += state[matrix_base + col] * qkv[key_base + col];
    }
    output[gid] = result * scale;
}

// One SIMD group handles one value head's RMS normalization and sigmoid gate.
kernel void qwen4_recurrent_post_norm_gate(
    device float* core [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm [[buffer(2)]],
    constant uint& state_size [[buffer(3)]],
    constant uint& value_heads [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint head [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    if (head >= value_heads) return;
    const uint base = head * state_size;

    float sum_sq = 0.0f;
    for (uint d = lane; d < state_size; d += 32) {
        const float value = core[base + d];
        sum_sq += value * value;
    }
    const float inv_rms = rsqrt(simd_sum(sum_sq) / float(state_size) + eps);
    for (uint d = lane; d < state_size; d += 32) {
        const uint index = base + d;
        core[index] *= inv_rms * norm[d] * qwen4_sigmoid(z[index]);
    }
}
