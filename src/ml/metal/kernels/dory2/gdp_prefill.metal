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

// Fixed Dory2 convolution shape. Each thread advances a short token tile
// while retaining the three preceding input values in registers.
kernel void dory2_gdp_prefill_conv_slide16(
    device const float *history [[buffer(0)]],
    device const float *mixed [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *conv [[buffer(3)]],
    constant uint &channels [[buffer(4)]],
    constant uint &width [[buffer(5)]],
    constant uint &count [[buffer(6)]],
    uint2 pos [[thread_position_in_grid]])
{
    constexpr uint C = 11264u;
    constexpr uint T = 16u;
    const uint ch = pos.x;
    const uint first = pos.y * T;
    if (channels != C || width != 4u || ch >= C || first >= count) return;
    const float w0 = weights[ch * 4u];
    const float w1 = weights[ch * 4u + 1u];
    const float w2 = weights[ch * 4u + 2u];
    const float w3 = weights[ch * 4u + 3u];
    float a = first == 0u ? history[ch * 3u] : mixed[(first - 3u) * C + ch];
    float b = first == 0u ? history[ch * 3u + 1u] : mixed[(first - 2u) * C + ch];
    float c = first == 0u ? history[ch * 3u + 2u] : mixed[(first - 1u) * C + ch];
    #pragma unroll
    for (uint r = 0u; r < T; ++r) {
        const uint token = first + r;
        if (token < count) {
            float d = mixed[token * C + ch];
            float sum = 0.0f;
            sum += a * w0;
            sum += b * w1;
            sum += c * w2;
            sum += d * w3;
            conv[token * C + ch] = dory2_silu(sum);
            a = b;
            b = c;
            c = d;
        }
    }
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
    // Views can start at any float offset. Read each 64-wide head once
    // with four-byte alignment and keep the scalar accumulation order.
    if (key_size == 64u) {
        device packed_float4 *v = reinterpret_cast<device packed_float4 *>(conv + start);
        float sum = 0.0f;
        float4 values[16];
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            float4 x = v[i];
            values[i] = x;
            sum += x.x * x.x;
            sum += x.y * x.y;
            sum += x.z * x.z;
            sum += x.w * x.w;
        }
        float inv = rsqrt(sum + 1e-6f);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) v[i] = values[i] * inv;
        return;
    }
    float sum = 0.0f;
    for (uint i = 0; i < key_size; ++i) {
        float x = conv[start + i];
        sum += x * x;
    }
    float inv = rsqrt(sum + 1e-6f);
    for (uint i = 0; i < key_size; ++i) conv[start + i] *= inv;
}

// Rows within the same value head share Q, K, decay and beta. Keep two
// FP32 state elements per row in each lane across the complete chunk.
// The unrolled reductions keep the order of dory2_gdp_delta_simd.
template<uint R>
kernel void dory2_gdp_prefill_delta(
    device float *state [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *alpha [[buffer(2)]],
    device const float *beta [[buffer(3)]],
    device const float *dt_bias [[buffer(4)]],
    device const float *ssm_a [[buffer(5)]],
    device float *core [[buffer(6)]],
    constant uint &channels [[buffer(7)]],
    constant uint &key_width [[buffer(8)]],
    constant uint &key_heads [[buffer(9)]],
    constant uint &value_size [[buffer(10)]],
    constant uint &value_heads [[buffer(11)]],
    constant uint &count [[buffer(12)]],
    uint lane [[thread_index_in_simdgroup]],
    uint row [[threadgroup_position_in_grid]])
{
    static_assert(3u * R <= 32u, "All three V steps must fit in one SIMD group");
    if (R > 1u && (key_width != 64u || value_size % R != 0u)) return;
    const uint key_size = R > 1u ? 64u : key_width;
    uint vd = value_size * value_heads;
    uint first = row * R;
    if (first >= vd) return;

    uint kd = key_size * key_heads;
    uint head = first / value_size;
    uint kh = head / (value_heads / key_heads);
    uint i0 = lane;
    uint i1 = lane + 32;
    bool has0 = i0 < key_size;
    bool has1 = i1 < key_size;
    float s0[R];
    float s1[R];
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint base = (first + r) * key_size;
        s0[r] = has0 ? state[base + i0] : 0.0f;
        s1[r] = has1 ? state[base + i1] : 0.0f;
    }
    float scale = rsqrt(float(key_size));
    // Each lane prepares one token's decay and three gates. Only these
    // input-dependent coefficients run ahead. State advances in token order.
    float decay_lane = 0.0f;
    float gate_lanes[3] = {0.0f, 0.0f, 0.0f};
    for (uint token = 0; token < count; ++token) {
        if (R > 1u && token % 32u == 0u && token + lane < count) {
            const uint future = token + lane;
            const float dt = alpha[future * value_heads + head] + dt_bias[head];
            decay_lane = exp(dory2_softplus(dt) * ssm_a[head]);
            #pragma unroll
            for (uint j = 0; j < 3u; ++j)
                gate_lanes[j] = dory2_sigmoid(beta[(future * 3u + j) * value_heads + head]);
        }
        uint offset = token * channels;
        float result = 0.0f;
        uint q = offset + 3 * vd + 3 * kd + kh * key_size;
        float q0 = has0 ? conv[q + i0] : 0.0f;
        float q1 = has1 ? conv[q + i1] : 0.0f;
        const ushort source_lane = ushort(token % 32u);
        float decay = R > 1u ? simd_broadcast(decay_lane, source_lane) :
            exp(dory2_softplus(alpha[token * value_heads + head] + dt_bias[head]) * ssm_a[head]);
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            s0[r] = has0 ? s0[r] * decay : 0.0f;
            s1[r] = has1 ? s1[r] * decay : 0.0f;
        }
        // Eight rows x three steps fit in 24 lanes. Load each V once.
        const float value = R > 1u && lane < 3u * R ?
            conv[offset + (lane / R) * vd + first + lane % R] : 0.0f;

        #pragma unroll
        for (uint step = 0; step < 3; ++step) {
            uint k = offset + 3 * vd + step * kd + kh * key_size;
            float k0 = has0 ? conv[k + i0] : 0.0f;
            float k1 = has1 ? conv[k + i1] : 0.0f;
            float b = R > 1u ? simd_broadcast(gate_lanes[step], source_lane) :
                               dory2_sigmoid(beta[(token * 3 + step) * value_heads + head]);
            float dots[R];
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                dots[r] = simd_sum(s0[r] * k0 + s1[r] * k1);
            }
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float v = R > 1u ? simd_broadcast(value, ushort(step * R + r)) :
                                   conv[offset + step * vd + first];
                float delta = (v - dots[r]) * b;
                s0[r] += k0 * delta;
                s1[r] += k1 * delta;
                if (step == 2) {
                    float out = simd_sum(s0[r] * q0 + s1[r] * q1) * scale;
                    if (lane == r) result = out;
                }
            }
        }
        // Write adjacent rows together after the last reduction.
        if (lane < R) core[token * vd + first + lane] = result;
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        uint base = (first + r) * key_size;
        if (has0) state[base + i0] = s0[r];
        if (has1) state[base + i1] = s1[r];
    }
}

using Dory2Delta = void(device float*, device const float*, device const float*,
    device const float*, device const float*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, constant uint&, constant uint&,
    constant uint&, uint, uint);
template [[host_name("dory2_gdp_prefill_delta_simd")]] kernel Dory2Delta dory2_gdp_prefill_delta<1>;
template [[host_name("dory2_gdp_prefill_delta_simd8")]] kernel Dory2Delta dory2_gdp_prefill_delta<8>;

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

// Cache the gated values and preserve the original reduction tree.
kernel void dory2_gdp_prefill_post_384(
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
    const uint start = group * 384u + lane;
    const uint norm_start = (group % groups) * 384u + lane;
    float values[12];
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 12u; ++i) {
        const uint pos = start + i * 32u;
        const float x = core[pos] * dory2_silu(z[pos]);
        values[i] = x;
        sum += x * x;
    }
    for (ushort stride = 16; stride > 0; stride >>= 1) {
        const float peer = simd_shuffle_down(sum, stride);
        if (lane < stride) sum += peer;
    }
    const float inv = rsqrt(simd_broadcast(sum, 0u) / float(group_width) + eps);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 12u; ++i) {
        const uint pos = start + i * 32u;
        output[pos] = values[i] * inv * norm[norm_start + i * 32u];
    }
}
