#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

static inline ushort qwen4_w64_load_u16_le(device const uchar* bytes, ulong offset) {
    return ushort(bytes[offset]) | (ushort(bytes[offset + 1ul]) << 8u);
}

static inline float qwen4_w64_load_f16_le(device const uchar* bytes, ulong offset) {
    return float(as_type<half>(qwen4_w64_load_u16_le(bytes, offset)));
}

static inline uchar2 qwen4_w64_q4k_scale_min(uint sub_block, device const uchar* scales) {
    if (sub_block < 4u) {
        return uchar2{
            uchar(scales[sub_block] & 0x3fu),
            uchar(scales[sub_block + 4u] & 0x3fu)
        };
    }
    return uchar2{
        uchar((scales[sub_block + 4u] & 0x0fu) | ((scales[sub_block - 4u] >> 6u) << 4u)),
        uchar((scales[sub_block + 4u] >> 4u) | ((scales[sub_block] >> 6u) << 4u))
    };
}

// An aligned K64 slice covers both nibble groups of a Q4_K sub-block pair.
static inline void qwen4_w64_decode_q4k_pair(
    device const uchar* weights,
    ulong row_block_offset,
    uint sub_block,
    uint lane_base,
    threadgroup half* destination) {
    const float d = qwen4_w64_load_f16_le(weights, row_block_offset);
    const float dmin = qwen4_w64_load_f16_le(weights, row_block_offset + 2ul);
    const device uchar* scales = weights + row_block_offset + 4ul;
    const uchar2 lo = qwen4_w64_q4k_scale_min(sub_block, scales);
    const uchar2 hi = qwen4_w64_q4k_scale_min(sub_block + 1u, scales);
    const uchar4 packed = *reinterpret_cast<device const uchar4*>(
        weights + row_block_offset + 16ul + ulong(sub_block / 2u) * 32ul + ulong(lane_base));
    const float scale_lo = d * float(lo.x);
    const float min_lo = dmin * float(lo.y);
    const float scale_hi = d * float(hi.x);
    const float min_hi = dmin * float(hi.y);
    for (uint i = 0u; i < 4u; ++i) {
        destination[i] = half(scale_lo * float(packed[i] & 0x0fu) - min_lo);
        destination[i + 32u] = half(scale_hi * float(packed[i] >> 4u) - min_hi);
    }
}

static inline half4 qwen4_moe_down_load(const device float* input) {
    return half4(float4(*reinterpret_cast<device const packed_float4*>(input)));
}

static inline half4 qwen4_moe_down_load(const device half* input) {
    return half4(*reinterpret_cast<device const packed_half4*>(input));
}

// W64xM32 tile: four route fragments each serve two SIMD groups. Each SIMD
// group owns 32 outputs (four 8-column MMA accumulators), so one staged
// activation fragment feeds four output fragments. A K64 stage unpacks
// both halves of one Q4_K nibble pair before the next group barrier.
template<typename Scalar>
kernel void qwen4_moe_wide_down_m32(
    device const uchar* weights [[buffer(0)]],
    device const Scalar* input [[buffer(1)]],
    device const uint* groups [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint ROUTES = 32u;
    constexpr uint OUTPUTS = 64u;
    constexpr uint K = 64u;
    constexpr uint THREADS = 256u;
    constexpr uint stage_bytes = (ROUTES + OUTPUTS) * K * sizeof(half);
    constexpr uint result_bytes = ROUTES * OUTPUTS * sizeof(float);
    constexpr uint scratch_bytes = stage_bytes > result_bytes ? stage_bytes : result_bytes;
    static_assert(scratch_bytes <= 16u * 1024u, "threadgroup footprint under shader validation");
    threadgroup uint scratch[scratch_bytes / sizeof(uint)];
    threadgroup half* activation_tile = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* weight_tile = activation_tile + ROUTES * K;

    const uint blocks_per_row = params[0];
    const uint output_dim = params[1];
    const uint expert_count = params[2];
    const uint route_count = params[3];
    const uint input_dim = blocks_per_row * 256u;
    const device uint* descriptor = groups + ulong(group.y) * 34ul;
    const uint expert = descriptor[0];
    const uint count = descriptor[1];
    if (expert >= expert_count || count == 0u || count > ROUTES || group.x * OUTPUTS >= output_dim) return;

    const uint first_output = group.x * OUTPUTS;
    const uint route_fragment = uint(simd) / 2u;
    const uint output_fragment = uint(simd) & 1u;
    const ulong row_bytes = ulong(blocks_per_row) * 144ul;
    const ulong expert_bytes = ulong(output_dim) * row_bytes;
    const uint route_base = route_fragment * 8u;
    const bool active = route_base < count;
    const uint tile_output_base = output_fragment * 32u;
    simdgroup_float8x8 accumulator0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accumulator1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accumulator2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accumulator3 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    // Each thread stages up to two rows of packed activations per K slice.
    constexpr uint vectors_per_row = K / 4u;
    constexpr uint rows_per_pass = THREADS / vectors_per_row;
    const uint first_input = uint(tid) / vectors_per_row;
    const uint second_input = first_input + rows_per_pass;
    const uint input_k = (uint(tid) % vectors_per_row) * 4u;
    const uint active_rows = (count + 7u) & ~7u;
    const uint route0 = first_input < count ? descriptor[2u + first_input] : route_count;
    const uint route1 = second_input < count ? descriptor[2u + second_input] : route_count;
    for (uint k_base = 0u; k_base < input_dim; k_base += K) {
        for (uint slot = first_input; slot < active_rows; slot += rows_per_pass) {
            const uint route = slot == first_input ? route0 : route1;
            half4 values = 0.0h;
            if (route < route_count) {
                values = qwen4_moe_down_load(
                    input + ulong(route) * ulong(input_dim) + ulong(k_base + input_k));
            }
            threadgroup packed_half4* destination = reinterpret_cast<threadgroup packed_half4*>(
                activation_tile + slot * K + input_k);
            *destination = packed_half4(values);
        }

        // Each packed vector supplies four values to each of the two K32 halves.
        for (uint vector_index = uint(tid); vector_index < OUTPUTS * 8u; vector_index += THREADS) {
            const uint output_local = vector_index / 8u;
            const uint vector_in_row = vector_index & 7u;
            const uint lane_base = vector_in_row * 4u;
            const uint output_channel = first_output + output_local;
            const uint absolute_k = k_base + lane_base;
            threadgroup half* destination = weight_tile + output_local * K + lane_base;
            if (output_channel < output_dim && absolute_k < input_dim) {
                const uint block = absolute_k / 256u;
                const uint sub_block = (absolute_k & 255u) / 32u;
                const ulong row_block_offset = ulong(expert) * expert_bytes +
                    ulong(output_channel) * row_bytes + ulong(block) * 144ul;
                qwen4_w64_decode_q4k_pair(weights, row_block_offset, sub_block, lane_base, destination);
            } else {
                for (uint i = 0u; i < 4u; ++i) destination[i] = destination[i + 32u] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            simdgroup_half8x8 activations, weights0, weights1, weights2, weights3;
            for (uint k_local = 0u; k_local < K; k_local += 8u) {
                simdgroup_load(activations, activation_tile + route_base * K + k_local, K);
                simdgroup_load(weights0, weight_tile + tile_output_base * K + k_local, K, 0, true);
                simdgroup_load(weights1, weight_tile + (tile_output_base + 8u) * K + k_local, K, 0, true);
                simdgroup_load(weights2, weight_tile + (tile_output_base + 16u) * K + k_local, K, 0, true);
                simdgroup_load(weights3, weight_tile + (tile_output_base + 24u) * K + k_local, K, 0, true);
                simdgroup_multiply_accumulate(accumulator0, activations, weights0, accumulator0);
                simdgroup_multiply_accumulate(accumulator1, activations, weights1, accumulator1);
                simdgroup_multiply_accumulate(accumulator2, activations, weights2, accumulator2);
                simdgroup_multiply_accumulate(accumulator3, activations, weights3, accumulator3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The last K iteration has finished reading both operand tiles.
    threadgroup float* result_tile = reinterpret_cast<threadgroup float*>(scratch);
    if (active) {
        simdgroup_store(accumulator0, result_tile + route_base * OUTPUTS + tile_output_base, OUTPUTS);
        simdgroup_store(accumulator1, result_tile + route_base * OUTPUTS + tile_output_base + 8u, OUTPUTS);
        simdgroup_store(accumulator2, result_tile + route_base * OUTPUTS + tile_output_base + 16u, OUTPUTS);
        simdgroup_store(accumulator3, result_tile + route_base * OUTPUTS + tile_output_base + 24u, OUTPUTS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint index = uint(tid); index < count * OUTPUTS; index += THREADS) {
        const uint route_slot = index / OUTPUTS;
        const uint output_local = index % OUTPUTS;
        const uint output_channel = first_output + output_local;
        if (output_channel < output_dim) {
            const uint route = descriptor[2u + route_slot];
            if (route < route_count) {
                output[ulong(route) * ulong(output_dim) + ulong(output_channel)] = result_tile[index];
            }
        }
    }
}

template<typename Scalar>
using Qwen4WideDown = void(device const uchar*, device const Scalar*, device const uint*,
                          device float*, constant uint*, uint3, ushort, ushort);

template [[host_name("qwen4_moe_mma_q4k_down_w64")]] kernel Qwen4WideDown<float>
qwen4_moe_wide_down_m32<float>;

template [[host_name("qwen4_moe_mma_q4k_down_w64_compact")]] kernel Qwen4WideDown<half>
qwen4_moe_wide_down_m32<half>;
