// BF16 projections with F32 input and output. Each SIMD group owns several
// consecutive rows. The caller dispatches two SIMD groups per threadgroup.
#include <metal_stdlib>
using namespace metal;

#ifndef DORY2_GEMV_ROWS
#define DORY2_GEMV_ROWS 2
#endif

kernel void dory2_bf16_gemv(
    device const ushort4* w [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = (tgpig.x * 2 + sg) * DORY2_GEMV_ROWS;
    if (row + DORY2_GEMV_ROWS > out_dim) return;

    const uint stride = in_dim / 4;
    float4 acc[DORY2_GEMV_ROWS];
    #pragma unroll
    for (uint r = 0; r < DORY2_GEMV_ROWS; ++r) acc[r] = float4(0.0f);

    for (uint col = lane; col < stride; col += 32) {
        const float4 v = x[col];
        #pragma unroll
        for (uint r = 0; r < DORY2_GEMV_ROWS; ++r) {
            const ushort4 bits = w[ulong(row + r) * stride + col];
            const float4 a = as_type<float4>(uint4(bits) << 16);
            acc[r] = fma(a, v, acc[r]);
        }
    }

    #pragma unroll
    for (uint r = 0; r < DORY2_GEMV_ROWS; ++r) {
        const float sum = simd_sum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));
        if (lane == 0) output[row + r] = sum;
    }
}

// Reuse a BF16 weight vector across eight tokens without rounding the FP32
// activations. Accumulate each row in the same order as single-token GEMV.
kernel void dory2_bf16_prefill(
    device const ushort4* w [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    constant uint& out_stride [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = group.x * 2 + sg;
    const uint start = group.y * 8;
    const uint stride = in_dim / 4;
    if (row >= out_dim || start >= tokens) return;
    float4 acc[8] = {};
    for (uint col = lane; col < stride; col += 32) {
        const float4 a = as_type<float4>(uint4(w[row * stride + col]) << 16);
        #pragma unroll
        for (uint t = 0; t < 8; ++t) {
            if (start + t < tokens) acc[t] = fma(a, x[(start + t) * stride + col], acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0; t < 8; ++t) {
        if (start + t < tokens) {
            const float sum = simd_sum((acc[t].x + acc[t].y) + (acc[t].z + acc[t].w));
            if (lane == 0) output[(start + t) * out_stride + row] = sum;
        }
    }
}
