#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)
#pragma METAL fp contract(off)

struct FloatPair {
    float hi;
    float lo;
};

static inline FloatPair sum_pair(float a, float b) {
    const float hi = a + b;
    const float split = hi - a;
    return {hi, (a - (hi - split)) + (b - split)};
}

static inline FloatPair mul_pair(FloatPair a, FloatPair b) {
    const float hi = a.hi * b.hi;
    float lo = fma(a.hi, b.hi, -hi);
    lo = fma(a.hi, b.lo, lo);
    lo = fma(a.lo, b.hi, lo);
    return sum_pair(hi, lo);
}

static inline FloatPair add_pair(FloatPair a, FloatPair b) {
    const FloatPair leading = sum_pair(a.hi, b.hi);
    return sum_pair(leading.hi, leading.lo + (a.lo + b.lo));
}

// Ordinary Metal exp can cross a float rounding boundary and change BF16
// attention. Evaluate the reduced polynomial with two Float32 components.
// A midpoint inside the error budget must use the original CPU libm result.
static inline float rounded_exp(float x, thread bool &uncertain) {
    if (x < -32.0f || !isfinite(x)) {
        uncertain = true;
        return 0.0f;
    }
    if (x >= -0x1p-26f) return 1.0f;
    constexpr FloatPair coefficients[] = {
        {1.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, 0.0f},
        {0x1.555556p-3f, -0x1.555556p-28f},
        {0x1.555556p-5f, -0x1.555556p-30f},
        {0x1.111112p-7f, -0x1.dddddep-32f},
        {0x1.6c16c2p-10f, -0x1.27d27ep-35f},
        {0x1.a01a02p-13f, -0x1.7f97fap-39f},
        {0x1.a01a02p-16f, -0x1.7f97fap-42f},
        {0x1.71de3ap-19f, 0x1.55b1ccp-45f},
        {0x1.27e4fcp-22f, -0x1.10ec14p-47f},
        {0x1.ae6456p-26f, 0x1.fd5138p-52f},
    };
    const float exponent = rint(x * 0x1.715476p+0f);
    const FloatPair reduced = add_pair({x, 0.0f},
        mul_pair({-exponent, 0.0f}, {0x1.62e430p-1f, -0x1.05c610p-29f}));
    FloatPair approximation = coefficients[11];
#pragma unroll
    for (int degree = 10; degree >= 0; --degree) {
        approximation = add_pair(coefficients[degree], mul_pair(approximation, reduced));
    }
    const uint bits = as_type<uint>(approximation.hi);
    const float neighbor = as_type<float>(approximation.lo < 0.0f ? bits - 1u : bits + 1u);
    const float margin = 0.5f * abs(approximation.hi - neighbor) - abs(approximation.lo);
    // |reduced| < 0.35. The degree-11 Taylor remainder is < 2^-46
    // here. 2^-38 also covers the paired operations and the CPU libm
    // rounding in reduced coordinates.
    uncertain = margin <= 0x1p-38f;
    // Both the reduced value and final result are normal for x >= -32.
    return as_type<float>(bits + uint(int(exponent) * 0x00800000));
}

// One group per query and query head. Lanes parallelize independent keys
// for QK and independent output channels for PV. The order inside each dot,
// softmax denominator, and value sum is the same as the CPU SDPA route.
kernel void qwen3vl_text_gqa(
    device const float *q [[buffer(0)]],
    device const float *k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const uchar *mask [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant float &scale [[buffer(5)]],
    device uchar *fallback [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    constexpr uint channels = 128;
    constexpr uint heads = 32;
    constexpr uint kv_heads = 8;
    threadgroup float scores[256];
    threadgroup uchar uncertain_scores[256];
    threadgroup float maximum;
    threadgroup float denominator;
    threadgroup bool uncertain_row;
    const uint query = group.x;
    const uint q_offset = (query * heads + group.y) * channels;
    const uint kv_head = group.y / (heads / kv_heads);
    for (uint key = lane; key <= query; key += channels) {
        if (mask[key]) {
            const uint offset = (key * kv_heads + kv_head) * channels;
            float dot = 0.0f;
            for (uint column = 0; column < channels; ++column) {
                dot += q[q_offset + column] * k[offset + column];
            }
            scores[key] = dot * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        maximum = -INFINITY;
        for (uint key = 0; key <= query; ++key) {
            if (mask[key]) maximum = max(maximum, scores[key]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint key = lane; key <= query; key += channels) {
        if (mask[key]) {
            bool uncertain = false;
            scores[key] = rounded_exp(scores[key] - maximum, uncertain);
            uncertain_scores[key] = uncertain;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        denominator = 0.0f;
        uncertain_row = false;
        for (uint key = 0; key <= query; ++key) {
            if (mask[key]) {
                denominator += scores[key];
                uncertain_row = uncertain_row || uncertain_scores[key];
            }
        }
        fallback[query * heads + group.y] = uncertain_row;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uncertain_row) return;
    for (uint key = lane; key <= query; key += channels) {
        if (mask[key]) scores[key] = precise::divide(scores[key], denominator);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint key = 0; key <= query; ++key) {
        if (mask[key]) sum += scores[key] * v[(key * kv_heads + kv_head) * channels + lane];
    }
    const uint bits = as_type<uint>(sum);
    output[q_offset + lane] = as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}
