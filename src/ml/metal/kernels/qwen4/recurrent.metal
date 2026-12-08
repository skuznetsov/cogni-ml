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

// One channel per thread keeps the three history values in registers across
// the batch. No two threads read or update the same history slots.
template<bool verify>
static inline void qwen4_recurrent_conv_chunk4_impl(
    device float* state,
    device const float* qkvz,
    device const float* conv1d,
    device float* qkv,
    constant uint& qkv_dim,
    constant uint& projected_dim,
    constant uint& tokens,
    device float* alternate,
    uint channel)
{
    if (channel >= qkv_dim) return;

    device const float* channel_weights = conv1d + 4 * channel;
    const float4 weights = float4(channel_weights[0], channel_weights[1],
                                  channel_weights[2], channel_weights[3]);
    float oldest = state[channel];
    float middle = state[qkv_dim + channel];
    float newest = state[2 * qkv_dim + channel];

    for (uint token = 0; token < tokens; ++token) {
        const float current = qkvz[token * projected_dim + channel];
        float acc = 0.0f;
        acc += oldest * weights.x;
        acc += middle * weights.y;
        acc += newest * weights.z;
        acc += current * weights.w;
        qkv[token * qkv_dim + channel] = acc * (1.0f / (1.0f + exp(-acc)));
        oldest = middle;
        middle = newest;
        newest = current;
        if (verify && token == 0) {
            state[channel] = oldest;
            state[qkv_dim + channel] = middle;
            state[2 * qkv_dim + channel] = newest;
        }
    }

    device float* destination = verify ? alternate : state;
    destination[channel] = oldest;
    destination[qkv_dim + channel] = middle;
    destination[2 * qkv_dim + channel] = newest;
}

kernel void qwen4_recurrent_conv_chunk4(
    device float* state [[buffer(0)]],
    device const float* qkvz [[buffer(1)]],
    device const float* conv1d [[buffer(2)]],
    device float* qkv [[buffer(3)]],
    constant uint& qkv_dim [[buffer(4)]],
    constant uint& projected_dim [[buffer(5)]],
    constant uint& tokens [[buffer(6)]],
    uint channel [[thread_position_in_grid]])
{
    qwen4_recurrent_conv_chunk4_impl<false>(state, qkvz, conv1d, qkv, qkv_dim, projected_dim, tokens, state, channel);
}

kernel void qwen4_recurrent_conv_chunk4_verify(
    device float* state [[buffer(0)]],
    device const float* qkvz [[buffer(1)]],
    device const float* conv1d [[buffer(2)]],
    device float* qkv [[buffer(3)]],
    constant uint& qkv_dim [[buffer(4)]],
    constant uint& projected_dim [[buffer(5)]],
    constant uint& tokens [[buffer(6)]],
    device float* alternate [[buffer(7)]],
    uint channel [[thread_position_in_grid]])
{
    qwen4_recurrent_conv_chunk4_impl<true>(state, qkvz, conv1d, qkv, qkv_dim, projected_dim, tokens, alternate, channel);
}

// Normalize each Q and K head independently. The dispatch uses one SIMD group
// for each (Q/K, head) pair and keeps the Qwen4 checkpoint's tiled head order.
kernel void qwen4_recurrent_norm_qk(
    device float* qkv [[buffer(0)]],
    constant uint& state_size [[buffer(1)]],
    constant float& eps [[buffer(2)]],
    constant uint& qkv_dim [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint base = group.y * qkv_dim + group.x * state_size;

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

// Compute each token/head pair once before the per-state-row scan.
kernel void qwen4_recurrent_prepare_decay(
    device float* beta_alpha [[buffer(0)]],
    device const float* dt_bias [[buffer(1)]],
    device const float* ssm_a [[buffer(2)]],
    constant uint& value_heads [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= tokens * value_heads) return;
    const uint head = i % value_heads;
    device float* row = beta_alpha + 2 * (i - head);
    const float beta = qwen4_sigmoid(row[head]);
    const float alpha = row[value_heads + head] + dt_bias[head];
    const float decay = exp(qwen4_softplus(alpha) * ssm_a[head]);
    row[head] = beta;
    row[value_heads + head] = decay;
}

// One SIMD group owns one full 128-element state row for the entire causal
// scan. Adjacent lanes access adjacent columns and keep four columns each.
template<bool verify, bool prepared = false>
static inline void qwen4_recurrent_delta_chunk128_impl(
    device float* state,
    device const float* qkv,
    device const float* beta_alpha,
    device const float* dt_bias,
    device const float* ssm_a,
    device float* output,
    constant uint& recurrent_offset,
    constant uint& group_count,
    constant uint& value_heads,
    constant uint& qkv_dim,
    constant float& scale,
    constant uint& tokens,
    device float* alternate,
    uint2 group,
    ushort lane,
    ushort simd_group)
{
    const uint head = group.y;
    const uint row_index = group.x * 4 + simd_group;
    const uint key_dim = group_count * 128;
    const uint key_offset = (head % group_count) * 128 + lane;
    const uint value_index = head * 128 + row_index;
    device float* row = state + recurrent_offset + value_index * 128 + lane;
    float4 values = float4(row[0], row[32], row[64], row[96]);

    for (uint token = 0; token < tokens; ++token) {
        device const float* alpha_beta = beta_alpha + token * 2 * value_heads;
        float beta, decay;
        if (prepared) {
            beta = alpha_beta[head];
            decay = alpha_beta[value_heads + head];
        } else {
            beta = qwen4_sigmoid(alpha_beta[head]);
            const float alpha = alpha_beta[value_heads + head] + dt_bias[head];
            decay = exp(qwen4_softplus(alpha) * ssm_a[head]);
        }

        device const float* q = qkv + token * qkv_dim + key_offset;
        device const float* k = q + key_dim;
        const float4 keys = float4(k[0], k[32], k[64], k[96]);
        const float4 queries = float4(q[0], q[32], q[64], q[96]);

        values *= decay;
        const float predicted = simd_sum(dot(values, keys));
        const float v = qkv[token * qkv_dim + 2 * key_dim + value_index];
        values += keys * (beta * (v - predicted));

        const float result = simd_sum(dot(values, queries));
        if (lane == 0) output[token * value_heads * 128 + value_index] = result * scale;
        if (verify && token == 0) {
            row[0] = values.x;
            row[32] = values.y;
            row[64] = values.z;
            row[96] = values.w;
        }
    }

    device float* destination = verify ? alternate + recurrent_offset + value_index * 128 + lane : row;
    destination[0] = values.x;
    destination[32] = values.y;
    destination[64] = values.z;
    destination[96] = values.w;
}

kernel void qwen4_recurrent_delta_chunk128(
    device float* state [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const float* beta_alpha [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* ssm_a [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint& recurrent_offset [[buffer(6)]],
    constant uint& group_count [[buffer(7)]],
    constant uint& value_heads [[buffer(8)]],
    constant uint& qkv_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& tokens [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]])
{
    qwen4_recurrent_delta_chunk128_impl<false>(state, qkv, beta_alpha, dt_bias, ssm_a, output, recurrent_offset, group_count, value_heads,
        qkv_dim, scale, tokens, state, group, lane, simd_group);
}

kernel void qwen4_recurrent_delta_chunk128_prepared(
    device float* state [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const float* beta_alpha [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* ssm_a [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint& recurrent_offset [[buffer(6)]],
    constant uint& group_count [[buffer(7)]],
    constant uint& value_heads [[buffer(8)]],
    constant uint& qkv_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& tokens [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]])
{
    qwen4_recurrent_delta_chunk128_impl<false, true>(state, qkv, beta_alpha, dt_bias, ssm_a, output, recurrent_offset, group_count, value_heads,
        qkv_dim, scale, tokens, state, group, lane, simd_group);
}

// Each SIMD group shares Q/K and the prepared decay across four state rows.
// The recurrence and SIMD reduction order within each row are unchanged.
kernel void qwen4_recurrent_delta_chunk128_prepared_wide(
    device float* state [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const float* beta_alpha [[buffer(2)]],
    device float* output [[buffer(5)]],
    constant uint& recurrent_offset [[buffer(6)]],
    constant uint& group_count [[buffer(7)]],
    constant uint& value_heads [[buffer(8)]],
    constant uint& qkv_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& tokens [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]])
{
    constexpr uint rows_per_simd = 4;
    const uint head = group.y;
    const uint first_row = head * 128 + (group.x * 2 + simd_group) * rows_per_simd;
    const uint key_dim = group_count * 128;
    const uint q_offset = (head % group_count) * 128 + lane;
    device float* state_rows = state + recurrent_offset + first_row * 128 + lane;
    float4 values[rows_per_simd];
    #pragma unroll
    for (uint r = 0; r < rows_per_simd; ++r) {
        device const float* row = state_rows + r * 128;
        values[r] = float4(row[0], row[32], row[64], row[96]);
    }

    for (uint t = 0; t < tokens; ++t) {
        const float beta = beta_alpha[t * value_heads * 2 + head];
        const float decay = beta_alpha[t * value_heads * 2 + value_heads + head];
        device const float* q = qkv + t * qkv_dim + q_offset;
        device const float* k = q + key_dim;
        const float4 keys = float4(k[0], k[32], k[64], k[96]);
        const float4 queries = float4(q[0], q[32], q[64], q[96]);
        const uint vi = t * qkv_dim + 2 * key_dim + first_row;
        const uint oi = t * value_heads * 128 + first_row;

        #pragma unroll
        for (uint r = 0; r < rows_per_simd; ++r) {
            values[r] *= decay;
            const float predicted = simd_sum(dot(values[r], keys));
            values[r] += keys * (beta * (qkv[vi + r] - predicted));
            const float result = simd_sum(dot(values[r], queries));
            if (lane == 0) output[oi + r] = result * scale;
        }
    }
    #pragma unroll
    for (uint r = 0; r < rows_per_simd; ++r) {
        device float* row = state_rows + r * 128;
        row[0] = values[r].x;
        row[32] = values[r].y;
        row[64] = values[r].z;
        row[96] = values[r].w;
    }
}

kernel void qwen4_recurrent_delta_chunk128_verify(
    device float* state [[buffer(0)]],
    device const float* qkv [[buffer(1)]],
    device const float* beta_alpha [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* ssm_a [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint& recurrent_offset [[buffer(6)]],
    constant uint& group_count [[buffer(7)]],
    constant uint& value_heads [[buffer(8)]],
    constant uint& qkv_dim [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    constant uint& tokens [[buffer(11)]],
    device float* alternate [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]])
{
    qwen4_recurrent_delta_chunk128_impl<true>(state, qkv, beta_alpha, dt_bias, ssm_a, output, recurrent_offset, group_count, value_heads,
        qkv_dim, scale, tokens, alternate, group, lane, simd_group);
}

// One SIMD group handles one value head's RMS normalization and sigmoid gate.
kernel void qwen4_recurrent_post_norm_gate(
    device float* core [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm [[buffer(2)]],
    constant uint& state_size [[buffer(3)]],
    constant uint& value_heads [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& projected_dim [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    const uint base = (group.y * value_heads + group.x) * state_size;
    const uint gate_base = group.y * projected_dim + group.x * state_size;

    float sum_sq = 0.0f;
    for (uint d = lane; d < state_size; d += 32) {
        const float value = core[base + d];
        sum_sq += value * value;
    }
    const float inv_rms = rsqrt(simd_sum(sum_sq) / float(state_size) + eps);
    for (uint d = lane; d < state_size; d += 32) {
        const uint index = base + d;
        core[index] *= inv_rms * norm[d] * qwen4_sigmoid(z[gate_base + d]);
    }
}
