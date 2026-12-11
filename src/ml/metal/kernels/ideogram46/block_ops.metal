#include <metal_stdlib>
using namespace metal;

static inline float ideogram46_bf16(float value) {
    const uint bits = as_type<uint>(value);
    const uint rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>((bits & 0x7f800000u) == 0x7f800000u ? bits : rounded);
}

template <bool Residual>
kernel void ideogram46_norm(
    device const float* input [[buffer(0)]],
    device const ushort* gamma [[buffer(1)]],
    device const float* modulation [[buffer(2)]],
    device const float* residual [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint Threads = 256;
    const ulong start = ulong(token) * dim;
    threadgroup float partials[Threads / 32];
    threadgroup float inverse_rms;
    float squares = 0.0f;
    for (uint col = tid; col < dim; col += Threads) {
        const float x = ideogram46_bf16(input[start + col]);
        squares += x * x;
    }
    const float total = simd_sum(squares);
    if (lane == 0) {
        partials[simd] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float value = simd_sum(lane < Threads / 32 ? partials[lane] : 0.0f);
        if (lane == 0) {
            inverse_rms = rsqrt(value / float(dim) + 1.0e-5f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint col = tid; col < dim; col += Threads) {
        const ulong index = start + col;
        const float x = ideogram46_bf16(input[index]);
        const float weight = as_type<float>(uint(gamma[col]) << 16);
        const float normalized = ideogram46_bf16((x * inverse_rms) * weight);
        const float mod = ideogram46_bf16(modulation[col]);
        // Metal fast tanh can overflow for large finite gates. Outside this
        // interval the correctly rounded BF16 tanh is already exactly ±1.
        const float multiplier = ideogram46_bf16(Residual ? tanh(clamp(mod, -8.0f, 8.0f)) : 1.0f + mod);
        const float scaled = ideogram46_bf16(normalized * multiplier);
        output[index] = Residual ? ideogram46_bf16(residual[index] + scaled) : scaled;
    }
}

template [[host_name("ideogram46_norm_scale")]] kernel void ideogram46_norm<false>(
    device const float*, device const ushort*, device const float*, device const float*,
    device float*, constant uint&, uint, uint, uint, uint);
template [[host_name("ideogram46_norm_residual")]] kernel void ideogram46_norm<true>(
    device const float*, device const ushort*, device const float*, device const float*,
    device float*, constant uint&, uint, uint, uint, uint);

kernel void ideogram46_swiglu(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < size) {
        const float g = ideogram46_bf16(gate[index]);
        const float silu = ideogram46_bf16(g / (1.0f + exp(-g)));
        output[index] = ideogram46_bf16(silu * ideogram46_bf16(up[index]));
    }
}

kernel void ideogram46_round_activation(
    device float* activation [[buffer(0)]],
    constant uint& size [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < size) {
        activation[index] = ideogram46_bf16(activation[index]);
    }
}

kernel void ideogram46_add_bias(
    device float* activation [[buffer(0)]],
    device const ushort* bias [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < count) {
        const float value = as_type<float>(uint(bias[index % dim]) << 16);
        activation[index] = ideogram46_bf16(activation[index] + value);
    }
}
