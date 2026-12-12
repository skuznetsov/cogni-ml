#include <metal_stdlib>
using namespace metal;

constant uint IdeogramBoundaryHidden = 4608u;
constant uint IdeogramBoundaryLLMDim = 53248u;
constant float IdeogramBoundaryLog10000 = 9.210340371976184f;

static inline float ideogram46_boundary_bf16(float value) {
    const uint bits = as_type<uint>(value);
    const uint rounded = (bits + 0x7fffu + ((bits >> 16u) & 1u)) & 0xffff0000u;
    return as_type<float>((bits & 0x7f800000u) == 0x7f800000u ? bits : rounded);
}

static inline float ideogram46_boundary_bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

// RMSNorm on the model-facing BF16 text tensor. The full 53,248-channel input
// is the concatenation of the 13 Qwen3-VL hidden layers used by upstream.
kernel void ideogram46_boundary_llm_rms_norm(
    device const float* input [[buffer(0)]],
    device const ushort* gamma [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& tokens [[buffer(3)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (token >= tokens) {
        return;
    }
    constexpr uint Threads = 256u;
    const ulong row = ulong(token) * IdeogramBoundaryLLMDim;
    threadgroup float partials[Threads / 32u];
    threadgroup float inverse_rms;
    float squares = 0.0f;
    for (uint col = tid; col < IdeogramBoundaryLLMDim; col += Threads) {
        const float value = ideogram46_boundary_bf16(input[row + col]);
        squares += value * value;
    }
    const float subtotal = simd_sum(squares);
    if (lane == 0u) {
        partials[simd] = subtotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float total = simd_sum(lane < Threads / 32u ? partials[lane] : 0.0f);
        if (lane == 0u) {
            inverse_rms = rsqrt(total / float(IdeogramBoundaryLLMDim) + 1.0e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = tid; col < IdeogramBoundaryLLMDim; col += Threads) {
        const float value = ideogram46_boundary_bf16(input[row + col]);
        const float weight = ideogram46_boundary_bf16_value(gamma[col]);
        output[row + col] = ideogram46_boundary_bf16((value * inverse_rms) * weight);
    }
}

// Upstream creates sin(phase) followed by cos(phase), then casts the vector to
// the model dtype before the first timestep MLP projection.
kernel void ideogram46_boundary_timestep_embedding(
    device float* output [[buffer(0)]],
    constant float& timestep [[buffer(1)]],
    uint index [[thread_position_in_grid]]) {
    if (index < IdeogramBoundaryHidden) {
        const uint half_dim = IdeogramBoundaryHidden / 2u;
        const uint frequency_index = index < half_dim ? index : index - half_dim;
        const float exponent = -IdeogramBoundaryLog10000 / float(half_dim - 1u);
        const float frequency = exp(float(frequency_index) * exponent);
        // Transformer.forward casts t to BF16 before EmbedScalar promotes it
        // back to FP32 to construct the sinusoidal vector.
        const float model_timestep = ideogram46_boundary_bf16(timestep);
        const float phase = (model_timestep * 1.0e4f) * frequency;
        const float value = index < half_dim ? sin(phase) : cos(phase);
        output[index] = ideogram46_boundary_bf16(value);
    }
}

kernel void ideogram46_boundary_copy_bf16(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    if (index < count) {
        output[index] = ideogram46_boundary_bf16(input[index]);
    }
}

kernel void ideogram46_boundary_silu(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    if (index < count) {
        const float value = ideogram46_boundary_bf16(input[index]);
        output[index] = ideogram46_boundary_bf16(value / (1.0f + exp(-value)));
    }
}

// Adds both indicator tables in upstream order, preserving the BF16 cast after
// each addition. Only output and reference tokens use their respective row 1.
kernel void ideogram46_boundary_add_indicators(
    device float* hidden [[buffer(0)]],
    device const ushort* image_indicator [[buffer(1)]],
    device const ushort* reference_indicator [[buffer(2)]],
    constant uint& text_tokens [[buffer(3)]],
    constant uint& reference_tokens [[buffer(4)]],
    constant uint& total_tokens [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    const uint count = total_tokens * IdeogramBoundaryHidden;
    if (index < count) {
        const uint token = index / IdeogramBoundaryHidden;
        const uint dim = index % IdeogramBoundaryHidden;
        const uint reference_start = text_tokens;
        const uint output_start = text_tokens + reference_tokens;
        const uint image_row = token >= output_start ? 1u : 0u;
        const uint reference_row = token >= reference_start && token < output_start ? 1u : 0u;
        const float first = ideogram46_boundary_bf16(
            ideogram46_boundary_bf16(hidden[index]) +
            ideogram46_boundary_bf16_value(image_indicator[image_row * IdeogramBoundaryHidden + dim])
        );
        hidden[index] = ideogram46_boundary_bf16(
            first + ideogram46_boundary_bf16_value(reference_indicator[reference_row * IdeogramBoundaryHidden + dim])
        );
    }
}

kernel void ideogram46_boundary_scale_from_modulation(
    device const float* modulation [[buffer(0)]],
    device float* scale [[buffer(1)]],
    uint index [[thread_position_in_grid]]) {
    if (index < IdeogramBoundaryHidden) {
        scale[index] = ideogram46_boundary_bf16(
            1.0f + ideogram46_boundary_bf16(modulation[index])
        );
    }
}

// Affine-free final LayerNorm followed by the per-channel AdaLN scale. The
// first cast matches LayerNorm's BF16 result; the second matches its product
// with the BF16 scale vector.
kernel void ideogram46_boundary_final_norm_scale(
    device const float* input [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& tokens [[buffer(3)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (token >= tokens) {
        return;
    }
    constexpr uint Threads = 256u;
    const ulong row = ulong(token) * IdeogramBoundaryHidden;
    threadgroup float partials[Threads / 32u];
    threadgroup float mean;
    threadgroup float inverse_std;
    float sum = 0.0f;
    for (uint col = tid; col < IdeogramBoundaryHidden; col += Threads) {
        sum += ideogram46_boundary_bf16(input[row + col]);
    }
    const float subtotal = simd_sum(sum);
    if (lane == 0u) {
        partials[simd] = subtotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float total = simd_sum(lane < Threads / 32u ? partials[lane] : 0.0f);
        if (lane == 0u) {
            mean = total / float(IdeogramBoundaryHidden);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float centered_squares = 0.0f;
    for (uint col = tid; col < IdeogramBoundaryHidden; col += Threads) {
        const float centered = ideogram46_boundary_bf16(input[row + col]) - mean;
        centered_squares += centered * centered;
    }
    const float square_subtotal = simd_sum(centered_squares);
    if (lane == 0u) {
        partials[simd] = square_subtotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u) {
        const float total = simd_sum(lane < Threads / 32u ? partials[lane] : 0.0f);
        if (lane == 0u) {
            inverse_std = rsqrt(total / float(IdeogramBoundaryHidden) + 1.0e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint col = tid; col < IdeogramBoundaryHidden; col += Threads) {
        const float value = ideogram46_boundary_bf16(input[row + col]);
        const float normalized = ideogram46_boundary_bf16((value - mean) * inverse_std);
        const float multiplier = ideogram46_boundary_bf16(scale[col]);
        output[row + col] = ideogram46_boundary_bf16(normalized * multiplier);
    }
}
