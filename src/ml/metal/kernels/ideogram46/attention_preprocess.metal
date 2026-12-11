#include <metal_stdlib>
using namespace metal;

constant uint IdeogramHeads = 18u;
constant uint IdeogramHeadDim = 256u;
constant uint IdeogramHidden = IdeogramHeads * IdeogramHeadDim;
constant uint IdeogramQKVWidth = 3u * IdeogramHidden;
constant float IdeogramEpsilon = 1.0e-5f;
constant float IdeogramRopeTheta = 5000000.0f;

static inline float ideogram46_bf16_value(ushort bits) {
    return as_type<float>(uint(bits) << 16u);
}

static inline ushort ideogram46_bf16_bits(float value) {
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return ushort(bits >> 16u);
    }
    return ushort((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

// One 256-thread group owns a token/head. z=0/1 applies Q/K RMSNorm and
// interleaved 3-axis MRoPE; z=2 only expands V from BF16 to FP32. Upstream
// produces BF16 norm outputs, casts cos/sin to BF16, and rounds both rotary
// products and their sum to BF16 before the separate FP32 SDPA inputs.
kernel void ideogram46_attention_preprocess_bf16(
    device const ushort* qkv [[buffer(0)]],
    device const ushort* q_norm [[buffer(1)]],
    device const ushort* k_norm [[buffer(2)]],
    device const int* position_ids [[buffer(3)]],
    device float* q_out [[buffer(4)]],
    device float* k_out [[buffer(5)]],
    device float* v_out [[buffer(6)]],
    constant uint& tokens [[buffer(7)]],
    constant uint& qkv_prefix [[buffer(8)]],
    constant uint& q_norm_prefix [[buffer(9)]],
    constant uint& k_norm_prefix [[buffer(10)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    const uint token = group.x;
    const uint head = group.y;
    const uint component = group.z;
    const uint dimension = lane;
    const ulong output_index =
        (ulong(token) * IdeogramHeads + head) * IdeogramHeadDim + dimension;
    const ulong input_base = ulong(qkv_prefix) + ulong(token) * IdeogramQKVWidth +
        ulong(component) * IdeogramHidden + ulong(head) * IdeogramHeadDim;

    if (component == 2u) {
        v_out[output_index] = ideogram46_bf16_value(qkv[input_base + dimension]);
        return;
    }

    const float x = ideogram46_bf16_value(qkv[input_base + dimension]);
    threadgroup float square_sums[IdeogramHeadDim];
    square_sums[dimension] = x * x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = IdeogramHeadDim / 2u; stride > 0u; stride >>= 1u) {
        if (dimension < stride) {
            square_sums[dimension] += square_sums[dimension + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inverse_rms = rsqrt(square_sums[0] / float(IdeogramHeadDim) + IdeogramEpsilon);
    const uint norm_prefix = component == 0u ? q_norm_prefix : k_norm_prefix;
    device const ushort* norm_weight = component == 0u ? q_norm : k_norm;
    const float weight = ideogram46_bf16_value(norm_weight[ulong(norm_prefix) + dimension]);
    const ushort normalized_bits = ideogram46_bf16_bits((x * inverse_rms) * weight);
    const float normalized = ideogram46_bf16_value(normalized_bits);

    const uint phase_index = dimension < 128u ? dimension : dimension - 128u;
    uint axis = 0u;
    if (phase_index < 60u) {
        const uint selector = phase_index % 3u;
        axis = selector == 1u ? 1u : (selector == 2u ? 2u : 0u);
    }
    const float exponent = float(phase_index) / 128.0f;
    const float inverse_frequency = 1.0f / pow(IdeogramRopeTheta, exponent);
    const float phase = float(position_ids[ulong(token) * 3u + axis]) * inverse_frequency;
    const float cosine = ideogram46_bf16_value(ideogram46_bf16_bits(cos(phase)));
    const float sine = ideogram46_bf16_value(ideogram46_bf16_bits(sin(phase)));

    const uint rotated_dimension = dimension < 128u ? dimension + 128u : dimension - 128u;
    const float other_input = ideogram46_bf16_value(qkv[input_base + rotated_dimension]);
    const float other_weight = ideogram46_bf16_value(
        norm_weight[ulong(norm_prefix) + rotated_dimension]
    );
    const float other = ideogram46_bf16_value(
        ideogram46_bf16_bits((other_input * inverse_rms) * other_weight)
    );
    const float rotated = dimension < 128u ? -other : other;
    const float first_product = ideogram46_bf16_value(
        ideogram46_bf16_bits(normalized * cosine)
    );
    const float second_product = ideogram46_bf16_value(
        ideogram46_bf16_bits(rotated * sine)
    );
    const float embedded = ideogram46_bf16_value(
        ideogram46_bf16_bits(first_product + second_product)
    );
    if (component == 0u) {
        q_out[output_index] = embedded;
    } else {
        k_out[output_index] = embedded;
    }
}
