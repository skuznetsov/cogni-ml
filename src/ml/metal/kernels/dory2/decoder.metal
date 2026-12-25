#include <metal_stdlib>
using namespace metal;

// The host admits only the pinned 3072-wide model. One row per token.
kernel void dory2_embedding(device const ushort *table [[buffer(0)]], device float *out [[buffer(1)]],
                            constant uint *tokens [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = as_type<float>(uint(table[tokens[i / 3072] * 3072 + i % 3072]) << 16);
}

kernel void dory2_frequencies(device float *out [[buffer(0)]], constant uint &iteration [[buffer(1)]],
                              constant uint &loops [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float fraction = i < 256 ? float(iteration + 1) / float(loops) : float(loops) / 4.0f;
    const float angle = (100.0f * fraction) * precise::exp((-precise::log(100.0f) / 128.0f) * float(i % 128));
    out[i] = (i % 256 < 128) ? precise::cos(angle) : precise::sin(angle);
}

static inline float dory2_rms_inverse(float s, threadgroup float *sums,
                                      uint lane, uint sg) {
    s = simd_sum(s);
    if (!lane) sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return 1.0f / precise::sqrt(simd_sum(lane < 8 ? sums[lane] : 0.0f) / 3072.0f + 1e-5f);
}

kernel void dory2_rms(device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                      device float *out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint row [[threadgroup_position_in_grid]]) {
    x += row * 3072;
    out += row * 3072;
    threadgroup float sums[8];
    float sum = 0.0f;
    for (uint i = tid; i < 3072; i += 256) sum += x[i] * x[i];
    const float inv = dory2_rms_inverse(sum, sums, lane, sg);
    for (uint i = tid; i < 3072; i += 256) out[i] = (x[i] * inv) * weight[i];
}

kernel void dory2_rms_mod(device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                          device float *out [[buffer(2)]], device const float *gamma [[buffer(3)]],
                          device const float *beta [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint row [[threadgroup_position_in_grid]]) {
    x += row * 3072;
    out += row * 3072;
    threadgroup float sums[8];
    // Each of the 256 threads owns twelve elements. Retain them across
    // the reduction so modulation does not reload the input row.
    float values[12], sum = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 12; ++j) {
        const float value = x[tid + j * 256];
        values[j] = value;
        sum += value * value;
    }
    const float inv = dory2_rms_inverse(sum, sums, lane, sg);
    #pragma unroll
    for (uint j = 0; j < 12; ++j) {
        const uint i = tid + j * 256;
        const float normalized = (values[j] * inv) * weight[i];
        out[i] = normalized * (1.0f + gamma[i]) + beta[i];
    }
}

// A decode row has only one threadgroup. Issue the coefficient loads
// before the reduction barrier and retain the same twelve FP32 terms.
template<bool Modulated>
static inline void dory2_rms_one(device const float *x, device const float *weight, device float *out,
                                  device const float *gamma, device const float *beta,
                                  threadgroup float *sums, uint tid, uint lane, uint sg) {
    float values[12], weights[12], gammas[12], betas[12], sum = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 12; ++j) {
        const uint i = tid + j * 256;
        values[j] = x[i];
        weights[j] = weight[i];
        if (Modulated) {
            gammas[j] = gamma[i];
            betas[j] = beta[i];
        }
        sum += values[j] * values[j];
    }
    const float inv = dory2_rms_inverse(sum, sums, lane, sg);
    #pragma unroll
    for (uint j = 0; j < 12; ++j) {
        const float normalized = (values[j] * inv) * weights[j];
        out[tid + j * 256] = Modulated ? normalized * (1.0f + gammas[j]) + betas[j] : normalized;
    }
}

kernel void dory2_rms_decode(device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                             device float *out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[8];
    dory2_rms_one<false>(x, weight, out, nullptr, nullptr, sums, tid, lane, sg);
}

kernel void dory2_rms_mod_decode(device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                                 device float *out [[buffer(2)]], device const float *gamma [[buffer(3)]],
                                 device const float *beta [[buffer(4)]], uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[8];
    dory2_rms_one<true>(x, weight, out, gamma, beta, sums, tid, lane, sg);
}

kernel void dory2_add(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) { dst[i] += x[i]; }
kernel void dory2_add_bias(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) { dst[i] += x[i % 3072]; }
kernel void dory2_mul(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) { dst[i] *= x[i % 256]; }
kernel void dory2_copy(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) { dst[i] = x[i]; }
kernel void dory2_silu(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    x[i] /= 1.0f + precise::exp(-x[i]);
}
kernel void dory2_relu2(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const float v = max(x[i], 0.0f);
    x[i] = v * v;
}
kernel void dory2_modulate(device float *x [[buffer(0)]], device const float *gamma [[buffer(1)]],
                           device const float *beta [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    x[i] = x[i] * (1.0f + gamma[i % 3072]) + beta[i % 3072];
}
kernel void dory2_residual(device float *dst [[buffer(0)]], device const float *delta [[buffer(1)]],
                          device const float *gate [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    dst[i] += (1.0f + gate[i % 3072]) * delta[i];
}
kernel void dory2_mix(device float *dst [[buffer(0)]], device const float *h [[buffer(1)]],
                      device const float *mix [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    dst[i] += h[i] * mix[i % 3072];
}
// Initialize the first loop and retain the exact sum used by state_update.
kernel void dory2_loop_init(device float *hidden [[buffer(0)]], device float *h [[buffer(1)]],
                            device float *state [[buffer(2)]], device float *input [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    const float x = hidden[i];
    const float sum = x + x;
    h[i] = x;
    state[i] = x;
    input[i] = sum;
    hidden[i] = sum;
}

kernel void dory2_loop_input(device float *input [[buffer(0)]], device const float *state [[buffer(1)]],
                             device const float *h [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    input[i] = state[i] + h[i];
}

kernel void dory2_loop_exit(device float *state [[buffer(0)]], device float *cur [[buffer(1)]],
                            device const float *update [[buffer(2)]], device const float *alpha [[buffer(3)]],
                            device const float *exit_gate [[buffer(4)]], constant uint &iteration [[buffer(5)]],
                            constant uint &export_state [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const float a = alpha[i % 3072];
    const float beta = (max(a, 0.0f) + precise::log(1.0f + precise::exp(-abs(a)))) /
                       (1.0f + precise::exp(-update[i]));
    const float s = state[i];
    const float target = s + beta * (cur[i] - s);
    const float next = s + (target - s) * (exit_gate[i % 3072] + (iteration == 0 ? 1.0f : 0.0f));
    state[i] = next;
    if (export_state != 0u) cur[i] = next;
}

kernel void dory2_kv_append(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                            device half *cache [[buffer(2)]], constant uint &pos [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    const uint row = i / 1024;
    const uint src = row * 11264 + i % 1024;
    const uint dst = (pos + row) * 2048 + i % 1024;
    cache[dst] = half(k[src]);
    cache[dst + 1024] = half(v[src]);
}

// Decode and verification. Each SIMD group handles one contiguous part of the
// causal prefix. The 32 float4 numerators and one float4 of statistics form
// one FP32 partial. Sixteen parts per head are merged with a shared maximum.
constant uint dory2_attention_parts = 16u;
constant uint dory2_attention_part_stride = 33u;

// One of the two softmax factors is exp(0). Compute only the other
// factor, preserving the serial maximum, numerator and denominator updates.
static inline void dory2_attention_step(float score, float4 value, thread float &peak,
                                         thread float &denom, thread float4 &acc) {
    const bool rises = score > peak;
    const float factor = precise::exp(-abs(peak - score));
    const float keep = rises ? factor : 1.0f;
    const float add = rises ? 1.0f : factor;
    acc = acc * keep + value * add;
    denom = denom * keep + add;
    peak = max(peak, score);
}

struct Dory2AttentionState {
    float4 acc;
    float peak;
    float denom;
};

// A short prefix is one range. A long prefix keeps its 16 original
// partitions. Only the K/V reads overlap, the softmax stays in key order.
static inline Dory2AttentionState dory2_attention_range(float4 query, device const half4 *cache,
                                                        uint head, uint begin, uint end) {
    float4 acc = 0.0f;
    float peak = -INFINITY;
    float denom = 0.0f;
    // Load four independent K/V pairs ahead of the serial softmax.
    uint t = begin;
    for (; t + 4u <= end; t += 4u) {
        float scores[4];
        float4 values[4];
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            const uint base = (t + i) * 512u + head;
            scores[i] = simd_sum(dot(query, float4(cache[base]))) * 0.08838834764831845f;
            values[i] = float4(cache[base + 256u]);
        }
        #pragma unroll
        for (uint i = 0; i < 4u; ++i)
            dory2_attention_step(scores[i], values[i], peak, denom, acc);
    }
    for (; t < end; ++t) {
        const uint base = t * 512u + head;
        const float score = simd_sum(dot(query, float4(cache[base]))) * 0.08838834764831845f;
        dory2_attention_step(score, float4(cache[base + 256u]), peak, denom, acc);
    }
    return {acc, peak, denom};
}

static inline Dory2AttentionState dory2_attention_merge_block(Dory2AttentionState sum, Dory2AttentionState block) {
    const float peak = max(sum.peak, block.peak);
    const float keep = precise::exp(sum.peak - peak);
    const float add = precise::exp(block.peak - peak);
    sum.acc = sum.acc * keep + block.acc * add;
    sum.denom = sum.denom * keep + block.denom * add;
    sum.peak = peak;
    return sum;
}

// A 16-way split can still leave 16384 consecutive additions. A small
// probability added to a large running denominator can round away on every
// step. Normalize blocks independently and merge in the same max domain.
// The original split at <=4096 keys already has at most 256 keys per part.
static inline Dory2AttentionState dory2_attention_blocks(float4 query, device const half4 *cache,
                                                         uint head, uint begin, uint end) {
    auto sum = dory2_attention_range(query, cache, head, begin, min(begin + 256u, end));
    for (uint t = begin + 256u; t < end; t += 256u) {
        const auto block = dory2_attention_range(query, cache, head, t, min(t + 256u, end));
        sum = dory2_attention_merge_block(sum, block);
    }
    return sum;
}

// One SIMD group per query head. No positional rotation or Q/K normalization.
// All chunk KV rows are resident. A query can only see its own prefix.
kernel void dory2_attention(device const float4 *q [[buffer(0)]],
                            device const half4 *cache [[buffer(1)]],
                            device float4 *out [[buffer(2)]],
                            constant uint &pos [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group.x, row = group.y;
    const float4 query = q[row * (11264 / 4) + h * 32 + lane];
    if (pos + row >= 4096u) {
        const auto state = dory2_attention_blocks(query, cache, (h / 3u) * 32u + lane, 0u, pos + row + 1u);
        out[row * (3072u / 4u) + h * 32u + lane] = state.acc / state.denom;
        return;
    }
    float4 acc = 0.0f;
    float peak = -INFINITY;
    float denom = 0.0f;
    for (uint t = 0; t <= pos + row; ++t) {
        const uint base = t * 512 + (h / 3) * 32 + lane;
        const float score = simd_sum(dot(query, float4(cache[base]))) * 0.08838834764831845f;
        const float next = max(peak, score);
        const float keep = precise::exp(peak - next);
        const float add = precise::exp(score - next);
        acc = acc * keep + float4(cache[base + 256]) * add;
        denom = denom * keep + add;
        peak = next;
    }
    out[row * (3072 / 4) + h * 32 + lane] = acc / denom;
}

kernel void dory2_attention_short(device const float4 *q [[buffer(0)]],
                                  device const half4 *cache [[buffer(1)]],
                                  device float4 *out [[buffer(2)]],
                                  constant uint &pos [[buffer(3)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group.x, row = group.y;
    const float4 query = q[row * (11264u / 4u) + h * 32u + lane];
    const auto state = dory2_attention_range(query, cache, (h / 3u) * 32u + lane, 0u, pos + row + 1u);
    // The serial reference evaluates exp(+inf - +inf) on overflow.
    const float denom = state.peak == INFINITY ? NAN : state.denom;
    out[row * (3072u / 4u) + h * 32u + lane] = state.acc / denom;
}

kernel void dory2_attention_split(device const float4 *q [[buffer(0)]],
                                  device const half4 *cache [[buffer(1)]],
                                  device float4 *partials [[buffer(2)]],
                                  constant uint &pos [[buffer(3)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group.x, part = group.y, row = group.z;
    const uint count = pos + row + 1u;
    const uint begin = count * part / dory2_attention_parts;
    const uint end = count * (part + 1u) / dory2_attention_parts;
    const float4 query = q[row * (11264u / 4u) + h * 32u + lane];
    const auto state = dory2_attention_blocks(query, cache, (h / 3u) * 32u + lane, begin, end);
    const uint offset = ((row * 24u + h) * dory2_attention_parts + part) * dory2_attention_part_stride;
    partials[offset + lane] = state.acc;
    if (lane == 0u) partials[offset + 32u] = float4(state.peak, state.denom, 0.0f, 0.0f);
}

kernel void dory2_attention_merge(device const float4 *partials [[buffer(0)]],
                                  device float4 *out [[buffer(1)]],
                                  uint h [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[16];
    const uint base = h * dory2_attention_parts * dory2_attention_part_stride;
    const bool valid = lane < dory2_attention_parts;
    const float4 stats = valid ? partials[base + lane * dory2_attention_part_stride + 32u] : float4(-INFINITY, 0.0f, 0.0f, 0.0f);
    const float peak = simd_max(stats.x);
    const float weight = valid ? precise::exp(stats.x - peak) : 0.0f;
    const float denom = simd_sum(weight * stats.y);
    if (valid) weights[lane] = weight / denom;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float4 acc = 0.0f;
    for (uint part = 0u; part < dory2_attention_parts; ++part) {
        acc += partials[base + part * dory2_attention_part_stride + lane] * weights[part];
    }
    out[h * 32u + lane] = acc;
}
