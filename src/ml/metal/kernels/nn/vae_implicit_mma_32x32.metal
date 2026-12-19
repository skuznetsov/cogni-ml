#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// One threadgroup computes 32 NHWC pixels by 32 HWIO channels. Each of
// four SIMD groups owns a 16x16 block. Scan ky, kx, then channels in
// increasing K8 order. Both K8 fragments share a single K16 panel.
// Pad incomplete spatial and channel tiles before the uniform barriers.
kernel void conv2d_channel_contiguous_implicit_mma_32x32(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& in_h [[buffer(5)]],
    constant uint& in_w [[buffer(6)]],
    constant uint& in_channels [[buffer(7)]],
    constant uint& out_channels [[buffer(8)]],
    constant uint& kernel_h [[buffer(9)]],
    constant uint& kernel_w [[buffer(10)]],
    constant uint& stride [[buffer(11)]],
    constant uint& padding [[buffer(12)]],
    constant uint& use_bias [[buffer(13)]],
    constant uint& first_output_row [[buffer(14)]],
    constant uint& output_rows [[buffer(15)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    if (batch != 1 || kernel_h != 3 || kernel_w != 3 || stride != 1 ||
        padding != 1 || in_channels == 0 || in_channels % 16 != 0 ||
        out_channels == 0 || out_channels % 16 != 0) return;
    if (first_output_row >= in_h || output_rows > in_h - first_output_row) return;
    const uint active_pixels = output_rows * in_w;
    const uint tile_pixel = group.y * 32;
    const uint first_channel = group.x * 32;
    if (tile_pixel >= active_pixels || first_channel >= out_channels) return;
    const uint first_pixel = first_output_row * in_w + tile_pixel;

    threadgroup float4 a4[128];
    threadgroup float4 b4[128];
    threadgroup float* a = reinterpret_cast<threadgroup float*>(a4);
    threadgroup float* b = reinterpret_cast<threadgroup float*>(b4);
    threadgroup float c[32 * 32];
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    const uint mr = (simd >> 1) * 16;
    const uint mc = (simd & 1u) * 16;

    const uint ar = tid / 4;
    const uint ac = (tid % 4) * 4;
    const uint pixel = first_pixel + ar;
    const bool active = tile_pixel + ar < active_pixels;
    const int center_y = int(pixel / in_w);
    const int center_x = int(pixel % in_w);
    const uint br = tid / 8;
    const uint bc = (tid % 8) * 4;
    const uint oc = first_channel + bc;

    for (uint ky = 0; ky < 3; ++ky) {
        for (uint kx = 0; kx < 3; ++kx) {
            const int y = center_y + int(ky) - 1;
            const int x = center_x + int(kx) - 1;
            const bool valid = active && y >= 0 && y < int(in_h) && x >= 0 && x < int(in_w);
            const uint input_base = valid ? (uint(y) * in_w + uint(x)) * in_channels : 0;
            const uint weight_base = ((ky * 3 + kx) * in_channels) * out_channels;
            for (uint ic = 0; ic < in_channels; ic += 16) {
                float4 av = float4(0.0f);
                if (valid) {
                    av = *reinterpret_cast<device const float4*>(input + input_base + ic + ac);
                }
                a4[tid] = av;
                float4 bv = float4(0.0f);
                if (oc < out_channels) {
                    bv = *reinterpret_cast<device const float4*>(weight + weight_base + (ic + br) * out_channels + oc);
                }
                b4[tid] = bv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k = 0; k < 16; k += 8) {
                    simdgroup_float8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, a + mr * 16 + k, 16);
                    simdgroup_load(a1, a + (mr + 8) * 16 + k, 16);
                    simdgroup_load(b0, b + k * 32 + mc, 32);
                    simdgroup_load(b1, b + k * 32 + mc + 8, 32);
                    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    simdgroup_store(acc00, c + mr * 32 + mc, 32);
    simdgroup_store(acc01, c + mr * 32 + mc + 8, 32);
    simdgroup_store(acc10, c + (mr + 8) * 32 + mc, 32);
    simdgroup_store(acc11, c + (mr + 8) * 32 + mc + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 32 * 32; i += 128) {
        const uint row = i / 32;
        const uint col = i % 32;
        if (tile_pixel + row < active_pixels && first_channel + col < out_channels) {
            float value = c[i];
            if (use_bias != 0) value += bias[first_channel + col];
            output[(first_pixel + row) * out_channels + first_channel + col] = value;
        }
    }
}
