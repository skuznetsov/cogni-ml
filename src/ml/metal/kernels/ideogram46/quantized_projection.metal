#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float4 ideogram46_round_bf16(float4 value) {
    const uint4 bits = as_type<uint4>(value);
    const uint4 rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    return as_type<float4>(select(rounded, bits, (bits & 0x7f800000u) == 0x7f800000u));
}

static inline float4 ideogram46_e4m3fn(uint4 code) {
    const uint4 magnitude = code & 0x7fu;
    const uint4 sign = (code & 0x80u) << 24;
    const uint4 normal = 0x3c000000u + (magnitude << 20);
    const uint4 subnormal = as_type<uint4>(float4(magnitude) * 0x1p-9f);
    const uint4 finite = select(normal, subnormal, magnitude < 8u);
    return as_type<float4>(select(finite, uint4(0x7fc00000u), magnitude == 0x7fu) | sign);
}

static inline float4 ideogram46_nf4(uchar a, uchar b, constant const float* codebook) {
    return float4(codebook[a >> 4], codebook[a & 0xfu], codebook[b >> 4], codebook[b & 0xfu]);
}

static inline void ideogram46_store(device float& output, float value) {
    output = value;
}

static inline void ideogram46_store(device ushort& output, float value) {
    const float rounded = ideogram46_round_bf16(float4(value)).x;
    const uint bits = as_type<uint>(rounded);
    // Keep NaNs as NaNs even when they carry their payload in the low bits.
    output = ushort((bits & 0x7fffffffu) > 0x7f800000u ? (bits >> 16) | 0x40u : bits >> 16);
}

// Four SIMD groups compute a 64-token by 32-channel output tile. Only a panel is
// unpacked into threadgroup memory. No expanded weights are written to VRAM.
template <bool NF4, typename Output, bool Contiguous = false>
kernel void ideogram46_low_precision_projection(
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
    constexpr uint Tile = 32;
#if defined(IDEOGRAM46_NF4_WIDE_TILE)
    constexpr uint TokenTile = 128;
    constexpr uint Threads = 256;
#else
    constexpr uint TokenTile = 64;
    constexpr uint Threads = 128;
#endif
    constexpr uint Fragment = 8;
    constexpr uint FragmentSize = Fragment * Fragment;
    constexpr uint WeightFragments = Tile / Fragment;
    constexpr uint TokenFragments = TokenTile / Fragment;
    const uint first_out = group.x * Tile;
    const uint first_token = group.y * TokenTile;
    const uint out_count = min(out_dim - first_out, Tile);
    const uint token_count = min(tokens - first_token, TokenTile);
#if defined(IDEOGRAM46_NF4_WIDE_TILE)
    // Consecutive SIMD groups process adjacent token blocks for the same channel half.
    const uint out_base = 16 * (simd >> 2);
    const uint token_base = 32 * (simd & 3u);
#else
    const uint out_base = 16 * (simd & 1u);
    const uint token_base = 32 * (simd >> 1);
#endif
    const bool active = out_base < out_count && token_base < token_count;

    threadgroup float weights_tile[Tile * Tile];
    threadgroup float input_tile[TokenTile * Tile];
#if defined(IDEOGRAM46_NF4_WIDE_TILE)
    const uint row = tid / 8;
    const uint column = (tid % 8) * 4;
    const bool valid_weight = row < out_count;
#else
    const uint row = tid / 4;
    const uint column = (tid % 4) * 8;
    const bool valid_weight = row < out_count;
    const bool valid_input = row < token_count;
    const bool valid_input_tail = row + Tile < token_count;
#endif
    // The reference casts the row scale to BF16 before its BF16 product.
    const float row_scale = !NF4 && valid_weight ? ideogram46_round_bf16(float4(scales[first_out + row])).x : 0.0f;
    const ulong weight_start = ulong(first_out + row) * in_dim;
    const ulong input_start = ulong(first_token + row) * in_dim;
    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint panel = 0; panel < 4; ++panel) {
        acc[panel][0] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        acc[panel][1] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (uint k = 0; k < in_dim; k += Tile) {
        const float scale = NF4 && valid_weight ? scales[(weight_start + k) / 64] : row_scale;
#if defined(IDEOGRAM46_NF4_WIDE_TILE)
        // Eight SIMD groups share a panel across 128 tokens. Each group
        // retains its 32-token by 16-channel tile and K8 accumulation order.
        const uint col = column;
        float4 value(0.0f);
        if (valid_weight) {
            const ulong index = weight_start + k + col;
            if (NF4) {
                value = ideogram46_nf4(weights[index / 2], weights[index / 2 + 1], codebook);
            } else {
                const packed_uchar4 codes = *reinterpret_cast<device const packed_uchar4*>(weights + index);
                value = ideogram46_e4m3fn(uint4(uchar4(codes)));
            }
        }
        const float4 decoded = ideogram46_round_bf16(value * scale);
        {
            // Organize both operands by K fragment. Within each fragment,
            // weights are [K][channel] and activations are [token][K].
            const uint weight_fragment = col / Fragment * WeightFragments + row / Fragment;
            const uint weight_slot = weight_fragment * FragmentSize + row % Fragment;
            #pragma unroll
            for (uint lane = 0; lane < 4; ++lane) {
                weights_tile[weight_slot + (col % Fragment + lane) * Fragment] = decoded[lane];
            }
        }

        #pragma unroll
        for (uint segment = 0; segment < TokenTile / Tile; ++segment) {
            const uint segment_row = row + segment * Tile;
            const bool valid_input_segment = segment_row < token_count;
            const float4 activation = valid_input_segment
                ? float4(*reinterpret_cast<device const packed_float4*>(input + input_start +
                    ulong(segment) * Tile * in_dim + k + col))
                : float4(0.0f);
            {
                // Four 32-token segments extend the token-fragment sequence
                // without changing the matrix-load order within any segment.
                const uint input_fragment = col / Fragment * TokenFragments + row / Fragment;
                const uint input_slot = input_fragment * FragmentSize + row % Fragment * Fragment + col % Fragment;
                const uint segment_offset = segment * (Tile / Fragment) * FragmentSize;
                *reinterpret_cast<threadgroup packed_float4*>(input_tile + input_slot + segment_offset) =
                    packed_float4(activation);
            }
        }
#else
        #pragma unroll
        for (uint j = 0; j < 8; j += 4) {
            const uint col = column + j;
            const uint slot = row * Tile + col;
            float4 value(0.0f);
            if (valid_weight) {
                const ulong index = weight_start + k + col;
                if (NF4) {
                    value = ideogram46_nf4(weights[index / 2], weights[index / 2 + 1], codebook);
                } else {
                    const packed_uchar4 codes = *reinterpret_cast<device const packed_uchar4*>(weights + index);
                    value = ideogram46_e4m3fn(uint4(uchar4(codes)));
                }
            }
            const float4 activation = valid_input
                ? float4(*reinterpret_cast<device const packed_float4*>(input + input_start + k + col))
                : float4(0.0f);
            const float4 activation_tail = valid_input_tail
                ? float4(*reinterpret_cast<device const packed_float4*>(input + input_start + ulong(Tile) * in_dim + k + col))
                : float4(0.0f);
            const float4 decoded = ideogram46_round_bf16(value * scale);
            if (Contiguous) {
                // Organize both operands by K fragment. Within each fragment,
                // weights are [K][channel] and activations are [token][K].
                const uint weight_fragment = col / Fragment * WeightFragments + row / Fragment;
                const uint input_fragment = col / Fragment * TokenFragments + row / Fragment;
                const uint weight_slot = weight_fragment * FragmentSize + row % Fragment;
                const uint input_slot = input_fragment * FragmentSize + row % Fragment * Fragment + col % Fragment;
                #pragma unroll
                for (uint lane = 0; lane < 4; ++lane) {
                    weights_tile[weight_slot + (col % Fragment + lane) * Fragment] = decoded[lane];
                }
                *reinterpret_cast<threadgroup packed_float4*>(input_tile + input_slot) = packed_float4(activation);
                *reinterpret_cast<threadgroup packed_float4*>(input_tile + input_slot + Tile * Fragment) =
                    packed_float4(activation_tail);
            } else {
                *reinterpret_cast<threadgroup packed_float4*>(weights_tile + slot) = packed_float4(decoded);
                *reinterpret_cast<threadgroup packed_float4*>(input_tile + slot) = packed_float4(activation);
                *reinterpret_cast<threadgroup packed_float4*>(input_tile + slot + Tile * Tile) = packed_float4(activation_tail);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            #pragma unroll
            for (uint step = 0; step < Tile; step += 8) {
                simdgroup_float8x8 b0, b1;
                if (Contiguous) {
                    const uint weight_fragment = step / Fragment * WeightFragments + out_base / Fragment;
                    simdgroup_load(b0, weights_tile + weight_fragment * FragmentSize, Fragment);
                    simdgroup_load(b1, weights_tile + (weight_fragment + 1) * FragmentSize, Fragment);
                } else {
                    simdgroup_load(b0, weights_tile + out_base * Tile + step, Tile, 0, true);
                    simdgroup_load(b1, weights_tile + (out_base + 8) * Tile + step, Tile, 0, true);
                }
                #pragma unroll
                for (uint panel = 0; panel < 4; ++panel) {
                    simdgroup_float8x8 a;
                    if (Contiguous) {
                        const uint input_fragment = step / Fragment * TokenFragments + token_base / Fragment + panel;
                        simdgroup_load(a, input_tile + input_fragment * FragmentSize, Fragment);
                    } else {
                        simdgroup_load(a, input_tile + (token_base + 8 * panel) * Tile + step, Tile);
                    }
                    simdgroup_multiply_accumulate(acc[panel][0], a, b0, acc[panel][0]);
                    simdgroup_multiply_accumulate(acc[panel][1], a, b1, acc[panel][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        threadgroup float* target = input_tile + token_base * Tile + out_base;
        #pragma unroll
        for (uint panel = 0; panel < 4; ++panel) {
            simdgroup_store(acc[panel][0], target + 8 * panel * Tile, Tile);
            simdgroup_store(acc[panel][1], target + 8 * panel * Tile + 8, Tile);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = tid; index < token_count * out_count; index += Threads) {
        const uint token = index / out_count;
        const uint channel = index % out_count;
        ideogram46_store(output[ulong(first_token + token) * out_dim + first_out + channel],
            input_tile[token * Tile + channel]);
    }
}

#if defined(IDEOGRAM46_NF4_WIDE_TILE)
template [[host_name("ideogram46_nf4_projection_contiguous_wide")]] kernel void ideogram46_low_precision_projection<true, float, true>(
    device const uchar*, device const float*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, constant float*, uint2, uint, uint);
template [[host_name("ideogram46_nf4_projection_contiguous_wide_bf16")]] kernel void ideogram46_low_precision_projection<true, ushort, true>(
    device const uchar*, device const float*, device const float*, device ushort*,
    constant uint&, constant uint&, constant uint&, constant float*, uint2, uint, uint);
#else
template [[host_name("ideogram46_fp8_projection")]] kernel void ideogram46_low_precision_projection<false, float>(
    device const uchar*, device const float*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, constant float*, uint2, uint, uint);
template [[host_name("ideogram46_nf4_projection")]] kernel void ideogram46_low_precision_projection<true, float>(
    device const uchar*, device const float*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, constant float*, uint2, uint, uint);
template [[host_name("ideogram46_fp8_projection_bf16")]] kernel void ideogram46_low_precision_projection<false, ushort>(
    device const uchar*, device const float*, device const float*, device ushort*,
    constant uint&, constant uint&, constant uint&, constant float*, uint2, uint, uint);
template [[host_name("ideogram46_nf4_projection_bf16")]] kernel void ideogram46_low_precision_projection<true, ushort>(
    device const uchar*, device const float*, device const float*, device ushort*,
    constant uint&, constant uint&, constant uint&, constant float*, uint2, uint, uint);
template [[host_name("ideogram46_nf4_projection_contiguous")]] kernel void ideogram46_low_precision_projection<true, float, true>(
    device const uchar*, device const float*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, constant float*, uint2, uint, uint);
template [[host_name("ideogram46_nf4_projection_contiguous_bf16")]] kernel void ideogram46_low_precision_projection<true, ushort, true>(
    device const uchar*, device const float*, device const float*, device ushort*,
    constant uint&, constant uint&, constant uint&, constant float*, uint2, uint, uint);
#endif
