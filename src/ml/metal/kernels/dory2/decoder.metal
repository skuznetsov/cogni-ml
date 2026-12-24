#include <metal_stdlib>
using namespace metal;

// The host admits only the pinned 3072-wide model. One row per token.
kernel void dory2_embedding(device const ushort *table [[buffer(0)]], device float *out [[buffer(1)]],
                            constant uint &token [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = as_type<float>(uint(table[token * 3072 + i]) << 16);
}

kernel void dory2_frequencies(device float *out [[buffer(0)]], constant uint &iteration [[buffer(1)]],
                              constant uint &loops [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    const float fraction = i < 256 ? float(iteration + 1) / float(loops) : float(loops) / 4.0f;
    const float angle = (100.0f * fraction) * precise::exp((-precise::log(100.0f) / 128.0f) * float(i % 128));
    out[i] = (i % 256 < 128) ? precise::cos(angle) : precise::sin(angle);
}

kernel void dory2_rms(device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],
                      device float *out [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[8];
    float s = 0.0f;
    for (uint i = tid; i < 3072; i += 256) s += x[i] * x[i];
    s = simd_sum(s);
    if (!lane) sums[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = 1.0f / precise::sqrt(simd_sum(lane < 8 ? sums[lane] : 0.0f) / 3072.0f + 1e-5f);
    for (uint i = tid; i < 3072; i += 256) out[i] = (x[i] * inv) * weight[i];
}

kernel void dory2_add(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) { dst[i] += x[i]; }
kernel void dory2_mul(device float *dst [[buffer(0)]], device const float *x [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) { dst[i] *= x[i]; }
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
    x[i] = x[i] * (1.0f + gamma[i]) + beta[i];
}
kernel void dory2_residual(device float *dst [[buffer(0)]], device const float *delta [[buffer(1)]],
                          device const float *gate [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    dst[i] += (1.0f + gate[i]) * delta[i];
}
kernel void dory2_mix(device float *dst [[buffer(0)]], device const float *h [[buffer(1)]],
                      device const float *mix [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    dst[i] += h[i] * mix[i];
}
kernel void dory2_loop_exit(device float *state [[buffer(0)]], device const float *cur [[buffer(1)]],
                            device const float *update [[buffer(2)]], device const float *alpha [[buffer(3)]],
                            device const float *exit_gate [[buffer(4)]], constant uint &iteration [[buffer(5)]],
                            uint i [[thread_position_in_grid]]) {
    const float a = alpha[i];
    const float beta = (max(a, 0.0f) + precise::log(1.0f + precise::exp(-abs(a)))) /
                       (1.0f + precise::exp(-update[i]));
    const float s = state[i];
    const float target = s + beta * (cur[i] - s);
    state[i] = s + (target - s) * (exit_gate[i] + (iteration == 0 ? 1.0f : 0.0f));
}

kernel void dory2_kv_append(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                            device half *cache [[buffer(2)]], constant uint &pos [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    cache[pos * 2048 + i] = half(k[i]);
    cache[pos * 2048 + 1024 + i] = half(v[i]);
}

// One SIMD group per query head. No positional rotation or Q/K normalization.
// A serial encoder places the KV write before every group reads the new row.
kernel void dory2_attention(device const float4 *q [[buffer(0)]],
                            device const half4 *cache [[buffer(1)]],
                            device float4 *out [[buffer(2)]],
                            constant uint &pos [[buffer(3)]],
                            uint h [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const float4 query = q[h * 32 + lane];
    float4 acc = 0.0f;
    float peak = -INFINITY;
    float denom = 0.0f;
    for (uint t = 0; t <= pos; ++t) {
        const uint base = t * 512 + (h / 3) * 32 + lane;
        const float score = simd_sum(dot(query, float4(cache[base]))) * 0.08838834764831845f;
        const float next = max(peak, score);
        const float keep = precise::exp(peak - next);
        const float add = precise::exp(score - next);
        acc = acc * keep + float4(cache[base + 256]) * add;
        denom = denom * keep + add;
        peak = next;
    }
    out[h * 32 + lane] = acc / denom;
}
