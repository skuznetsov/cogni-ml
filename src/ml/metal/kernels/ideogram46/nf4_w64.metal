// Specialist for full 64-channel tiles. Stage K32 panels and accumulate each
// output in ascending K8 order. The epilogue reuses both operand panels.
template <typename Output>
kernel void ideogram46_nf4_w64_m64(
    device const uchar* weights [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device Output* output [[buffer(3)]],
    constant uint& in_dim [[buffer(4)]],
    constant uint& out_dim [[buffer(5)]],
    constant uint& tokens [[buffer(6)]],
    constant float* codebook [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    constexpr uint Channels = 64;
    constexpr uint Tokens = 64;
    constexpr uint Tile = 32;
    constexpr uint Fragment = 8;
    constexpr uint FragmentSize = 64;
    const uint first_out = group.x * Channels;
    const uint first_token = group.y * Tokens;
    const uint token_count = min(tokens - first_token, Tokens);
    const uint out_base = 32 * (simd & 1u);
    const uint token_base = 16 * (simd >> 1);

    threadgroup float scratch[Channels * Tokens];
    threadgroup float* weights_tile = scratch;
    threadgroup float* input_tile = scratch + Channels * Tile;
    const uint row = tid / 4;
    const uint col = (tid % 4) * 8;
    const bool valid_input = row < token_count;
    const ulong weight_start = ulong(first_out + row) * in_dim;
    const ulong input_start = ulong(first_token + row) * in_dim;
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint m = 0; m < 2; ++m) {
        #pragma unroll
        for (uint n = 0; n < 4; ++n) {
            acc[m][n] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    for (uint k = 0; k < in_dim; k += Tile) {
        const float scale = scales[(weight_start + k) / 64];
        const uchar4 packed = *reinterpret_cast<device const packed_uchar4*>(weights + (weight_start + k + col) / 2);
        const float4 decoded_low = ideogram46_round_bf16(ideogram46_nf4(packed.x, packed.y, codebook) * scale);
        const float4 decoded_high = ideogram46_round_bf16(ideogram46_nf4(packed.z, packed.w, codebook) * scale);
        const uint weight_fragment = col / Fragment * (Channels / Fragment) + row / Fragment;
        const uint weight_slot = weight_fragment * FragmentSize + row % Fragment;
        #pragma unroll
        for (uint element = 0; element < 4; ++element) {
            weights_tile[weight_slot + element * Fragment] = decoded_low[element];
            weights_tile[weight_slot + (element + 4) * Fragment] = decoded_high[element];
        }

        const uint input_fragment = col / Fragment * (Tokens / Fragment) + row / Fragment;
        const uint input_slot = input_fragment * FragmentSize + row % Fragment * Fragment;
        const float4 low = valid_input
            ? float4(*reinterpret_cast<device const packed_float4*>(input + input_start + k + col))
            : float4(0.0f);
        const float4 high = valid_input
            ? float4(*reinterpret_cast<device const packed_float4*>(input + input_start + k + col + 4))
            : float4(0.0f);
        *reinterpret_cast<threadgroup packed_float4*>(input_tile + input_slot) = packed_float4(low);
        *reinterpret_cast<threadgroup packed_float4*>(input_tile + input_slot + 4) = packed_float4(high);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (token_base < token_count) {
            #pragma unroll
            for (uint step = 0; step < Tile; step += Fragment) {
                simdgroup_float8x8 a0, a1;
                const uint input_index = (step / Fragment * (Tokens / Fragment) + token_base / Fragment) * FragmentSize;
                simdgroup_load(a0, input_tile + input_index, Fragment);
                simdgroup_load(a1, input_tile + input_index + FragmentSize, Fragment);
                #pragma unroll
                for (uint n = 0; n < 4; ++n) {
                    simdgroup_float8x8 b;
                    const uint weight_index = (step / Fragment * (Channels / Fragment) + out_base / Fragment + n) * FragmentSize;
                    simdgroup_load(b, weights_tile + weight_index, Fragment);
                    simdgroup_multiply_accumulate(acc[0][n], a0, b, acc[0][n]);
                    simdgroup_multiply_accumulate(acc[1][n], a1, b, acc[1][n]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (token_base < token_count) {
        #pragma unroll
        for (uint m = 0; m < 2; ++m) {
            #pragma unroll
            for (uint n = 0; n < 4; ++n) {
                simdgroup_store(acc[m][n], scratch + (token_base + m * Fragment) * Channels + out_base + n * Fragment, Channels);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < token_count * Channels; i += 256) {
        const uint token = i / Channels;
        const uint channel = i % Channels;
        ideogram46_store(output[ulong(first_token + token) * out_dim + first_out + channel], scratch[i]);
    }
}

template [[host_name("ideogram46_nf4_w64_m64_f32")]] kernel void ideogram46_nf4_w64_m64<float>(
    device const uchar*, device const float*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, constant float*, uint2, uint, uint);
template [[host_name("ideogram46_nf4_w64_m64_bf16")]] kernel void ideogram46_nf4_w64_m64<ushort>(
    device const uchar*, device const float*, device const float*, device ushort*,
    constant uint&, constant uint&, constant uint&, constant float*, uint2, uint, uint);
