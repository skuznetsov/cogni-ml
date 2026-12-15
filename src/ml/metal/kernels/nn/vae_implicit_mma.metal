#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Four SIMD groups compute 16 output pixels by 16 or 32 output channels.
// Each group owns one 8x8 output fragment per 16-channel half.
// The activation operand is gathered into threadgroup memory from NHWC for
// each K panel. The HWIO weight panel is loaded directly from its stored
// representation into threadgroup memory. No image-sized im2col is created.
#if defined(COGNI_VAE_IMPLICIT_MMA_WIDE)
kernel void conv2d_channel_contiguous_implicit_mma_wide(
#else
kernel void conv2d_channel_contiguous_implicit_mma(
#endif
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
    constexpr uint TileM = 16;
#if defined(COGNI_VAE_IMPLICIT_MMA_WIDE)
    constexpr uint TileN = 32;
    constexpr uint TileK = 32;
#else
    constexpr uint TileN = 16;
    constexpr uint TileK = 16;
#endif
    constexpr uint Fragment = 8;
    constexpr uint MatrixElements = TileM * TileN;
    constexpr uint ActivationElements = TileM * TileK;
    constexpr uint WeightElements = TileK * TileN;
    if (batch != 1 || kernel_h != 3 || kernel_w != 3 || stride == 0 || in_channels == 0) {
        return;
    }
    const uint out_h = (in_h + 2 * padding - kernel_h) / stride + 1;
    const uint out_w = (in_w + 2 * padding - kernel_w) / stride + 1;
    if (first_output_row >= out_h || output_rows > out_h - first_output_row) return;
    const uint active_pixels = output_rows * out_w;
    const uint active_pixel_end = first_output_row * out_w + active_pixels;
    const uint first_pixel = first_output_row * out_w + group.y * TileM;
    const uint first_channel = group.x * TileN;
    if (group.y * TileM >= active_pixels || first_channel >= out_channels) return;

    const uint reduction = kernel_h * kernel_w * in_channels;
    threadgroup float activation_tile[ActivationElements];
    threadgroup float weight_tile[WeightElements];
    threadgroup float output_tile[MatrixElements];
#if defined(COGNI_VAE_IMPLICIT_MMA_WIDE)
    // Each SIMD group owns the same 8x8 fragment in both 16-channel halves.
    simdgroup_float8x8 accumulators[2];
    for (uint i = 0; i < 2; ++i) {
        accumulators[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
#else
    simdgroup_float8x8 accumulator = make_filled_simdgroup_matrix<float, 8>(0.0f);
#endif
    const uint first_matrix_row = (simd >> 1) * Fragment;
    const uint first_matrix_column = (simd & 1u) * Fragment;

    // Flatten K as (kh, kw, ic), matching the contiguous HWIO weight layout.
    // Out-of-image activation values and the final partial K panel are zeroed
    // in the local tile. Model weights are finite; see notes for NaN padding
    // semantics that cannot be represented by an unmasked matrix product.
    for (uint k_base = 0; k_base < reduction; k_base += TileK) {
        for (uint element = tid; element < ActivationElements; element += 128) {
            const uint row = element / TileK;
            const uint column = element % TileK;

            const uint activation_k = k_base + column;
            float activation_value = 0.0f;
            const uint output_pixel = first_pixel + row;
            const bool valid_output_pixel = output_pixel < active_pixel_end;
            if (valid_output_pixel && activation_k < reduction) {
                const uint tap = activation_k / in_channels;
                const uint input_channel = activation_k % in_channels;
                const uint kh = tap / kernel_w;
                const uint kw = tap % kernel_w;
                const uint output_y = output_pixel / out_w;
                const uint output_x = output_pixel % out_w;
                const int input_y = int(output_y * stride + kh) - int(padding);
                const int input_x = int(output_x * stride + kw) - int(padding);
                if (input_y >= 0 && input_y < int(in_h) &&
                    input_x >= 0 && input_x < int(in_w)) {
                    const uint input_index =
                        (uint(input_y) * in_w + uint(input_x)) * in_channels + input_channel;
                    activation_value = input[input_index];
                }
            }
            activation_tile[row * TileK + column] = activation_value;
        }

        for (uint element = tid; element < WeightElements; element += 128) {
            const uint row = element / TileN;
            const uint column = element % TileN;
            const uint weight_k = k_base + row;
            const uint output_channel = first_channel + column;
            float weight_value = 0.0f;
            if (weight_k < reduction && output_channel < out_channels) {
                weight_value = weight[weight_k * out_channels + output_channel];
            }
            weight_tile[row * TileN + column] = weight_value;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint fragment_k = 0; fragment_k < TileK; fragment_k += Fragment) {
#if defined(COGNI_VAE_IMPLICIT_MMA_WIDE)
            simdgroup_float8x8 activation_matrix0;
            simdgroup_load(activation_matrix0,
                activation_tile + first_matrix_row * TileK + fragment_k, TileK);
            simdgroup_float8x8 weight_matrix0;
            simdgroup_load(weight_matrix0,
                weight_tile + fragment_k * TileN + first_matrix_column, TileN);
            simdgroup_float8x8 weight_matrix1;
            simdgroup_load(weight_matrix1,
                weight_tile + fragment_k * TileN + first_matrix_column + 16, TileN);
            simdgroup_multiply_accumulate(
                accumulators[0], activation_matrix0, weight_matrix0,
                accumulators[0]);
            simdgroup_multiply_accumulate(
                accumulators[1], activation_matrix0, weight_matrix1,
                accumulators[1]);
#else
            simdgroup_float8x8 activation_matrix;
            simdgroup_float8x8 weight_matrix;
            simdgroup_load(activation_matrix,
                activation_tile + first_matrix_row * TileK + fragment_k, TileK);
            simdgroup_load(weight_matrix,
                weight_tile + fragment_k * TileN + first_matrix_column, TileN);
            simdgroup_multiply_accumulate(
                accumulator, activation_matrix, weight_matrix, accumulator);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if defined(COGNI_VAE_IMPLICIT_MMA_WIDE)
    simdgroup_store(accumulators[0],
        output_tile + first_matrix_row * TileN + first_matrix_column, TileN);
    simdgroup_store(accumulators[1],
        output_tile + first_matrix_row * TileN + first_matrix_column + 16, TileN);
#else
    simdgroup_store(accumulator,
        output_tile + first_matrix_row * TileN + first_matrix_column, TileN);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint element = tid; element < MatrixElements; element += 128) {
        const uint row = element / TileN;
        const uint column = element % TileN;
        const uint output_pixel = first_pixel + row;
        const uint output_channel = first_channel + column;
        if (output_pixel < active_pixel_end &&
            output_channel < out_channels) {
            const uint output_y = output_pixel / out_w;
            if (output_y < out_h) {
                float value = output_tile[element];
                if (use_bias != 0) value += bias[output_channel];
                output[output_pixel * out_channels + output_channel] = value;
            }
        }
    }
}
