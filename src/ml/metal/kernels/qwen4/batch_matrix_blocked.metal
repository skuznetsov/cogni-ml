enum Qwen4BlockedMatrixFormat { Qwen4BlockedF32, Qwen4BlockedBF16, Qwen4BlockedQ8,
                               Qwen4BlockedQ5K, Qwen4BlockedQ6K };

template<Qwen4BlockedMatrixFormat Format, uint Vectors>
static inline void qwen4_blocked_decode(
    const device uchar* weight_data, uint k, uint weight_k, thread float4 (&decoded)[Vectors])
{
    if (Format == Qwen4BlockedQ5K) {
        const uint sub = k % 256u / 32u;
        const device uchar* block = weight_data + (k / 256u) * 176ul;
        const uchar2 scale_min = qwen4_batch_q5k_scale_min(sub, block + 4ul);
        const float scale = qwen4_batch_load_f16_le(block, 0ul) * float(scale_min.x);
        const float minimum = qwen4_batch_load_f16_le(block, 2ul) * float(scale_min.y);
        const device packed_uchar4* low = reinterpret_cast<device const packed_uchar4*>(
            block + 48u + (sub / 2u) * 32u + weight_k);
        const device packed_uchar4* high = reinterpret_cast<device const packed_uchar4*>(
            block + 16u + weight_k);
        #pragma unroll
        for (uint v = 0; v < Vectors; ++v) {
            decoded[v] = qwen4_batch_q5k_values(
                uchar4(low[v]), uchar4(high[v]), (sub % 2u) * 4u, sub, scale, minimum);
        }
    } else if (Format == Qwen4BlockedQ6K) {
        const uint within = (k + weight_k) % 256u;
        const uint half_index = within / 128u;
        const uint quarter = (within / 32u) & 3u;
        const uint lane = within & 31u;
        const device uchar* block = weight_data + (k / 256u) * 210ul;
        const device char* scales = reinterpret_cast<device const char*>(block + 192u);
        const float scale = qwen4_batch_load_f16_le(block, 208ul) * float(scales[within / 16u]);
        const device packed_uchar4* low = reinterpret_cast<device const packed_uchar4*>(
            block + half_index * 64u + (quarter & 1u) * 32u + lane);
        const device packed_uchar4* high = reinterpret_cast<device const packed_uchar4*>(
            block + 128u + half_index * 32u + lane);
        #pragma unroll
        for (uint v = 0; v < Vectors; ++v) {
            decoded[v] = qwen4_batch_q6k_values(uchar4(low[v]), uchar4(high[v]),
                (quarter / 2u) * 4u, quarter * 2u, scale);
        }
    } else if (Format == Qwen4BlockedQ8) {
        const device uchar* block = weight_data + (k / 32u) * 34ul;
        const float scale = qwen4_batch_load_f16_le(block, 0ul);
        const device packed_char4* codes = reinterpret_cast<device const packed_char4*>(block + 2u + weight_k);
        #pragma unroll
        for (uint v = 0; v < Vectors; ++v) decoded[v] = scale * float4(char4(codes[v]));
    } else if (Format == Qwen4BlockedBF16) {
        const device packed_ushort4* codes = reinterpret_cast<device const packed_ushort4*>(
            weight_data + 2ul * (k + weight_k));
        #pragma unroll
        for (uint v = 0; v < Vectors; ++v) decoded[v] = as_type<float4>(uint4(ushort4(codes[v])) << 16u);
    } else {
        const device packed_float4* values = reinterpret_cast<device const packed_float4*>(
            weight_data + sizeof(float) * (k + weight_k));
        #pragma unroll
        for (uint v = 0; v < Vectors; ++v) decoded[v] = float4(values[v]);
    }
}

// 64-channel tiles with 32 or 64 tokens. Each SIMD group accumulates 32 channels
// over 16 tokens, using K32 stages laid out as contiguous 8x8 fragments.
template<Qwen4BlockedMatrixFormat Format, bool Tail = false, uint Rows = 32>
kernel void qwen4_dense_blocked_w64_fp32(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]])
{
    constexpr uint channels = 64;
    constexpr uint rows = Rows;
    constexpr uint row_fragments = rows / 8u;
    constexpr uint step = 32;
    constexpr uint weights_per_thread = rows == 64u ? 8u : 16u;
    constexpr uint threads_per_channel = step / weights_per_thread;
    constexpr uint weight_vectors = weights_per_thread / 4u;
    constexpr uint matrix_dim = 8;
    constexpr uint fragment_elements = matrix_dim * matrix_dim;
    constexpr uint scratch_bytes = (channels + rows) * step * sizeof(float);
    static_assert(scratch_bytes <= 16u * 1024u, "Qwen4 blocked matrix threadgroup budget");
    threadgroup float weight_tiles[channels * step];
    threadgroup float input_tiles[rows * step];

    const uint first_channel = group.x * channels;
    const uint first_row = group.y * rows;
    const uint weight_row = tid / threads_per_channel;
    const uint weight_k = tid % threads_per_channel * weights_per_thread;
    const uint input_row = tid / 4u;
    const uint input_k = tid % 4u * matrix_dim;
    const uint channel_base = (simd % 2u) * 32u;
    const uint row_base = (simd / 2u) * 16u;

    const ulong row_bytes =
        Format == Qwen4BlockedQ5K ? ulong(in_dim / 256u) * 176ul :
        Format == Qwen4BlockedQ6K ? ulong(in_dim / 256u) * 210ul :
        Format == Qwen4BlockedQ8 ? ulong(in_dim / 32u) * 34ul :
        ulong(in_dim) * (Format == Qwen4BlockedBF16 ? 2ul : 4ul);
    const uint weight_channel = first_channel + weight_row;
    const bool valid_channel = !Tail || weight_channel < out_dim;
    const device uchar* weight_data = weights + ulong(valid_channel ? weight_channel : 0u) * row_bytes;
    const device float* input_data = input + ulong(first_row + input_row) * in_dim + input_k;
    threadgroup float* weight_stage = weight_tiles
        + (weight_k / matrix_dim * 8u + weight_row / matrix_dim) * fragment_elements
        + weight_row % matrix_dim;
    threadgroup float* input_stage = input_tiles
        + (input_k / matrix_dim * row_fragments + input_row / matrix_dim) * fragment_elements
        + input_row % matrix_dim * matrix_dim;

    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    for (uint k = 0; k < in_dim; k += step) {
        // Decode adjacent weights before reusing the operand scratch.
        float4 decoded[weight_vectors];
        if (valid_channel) {
            qwen4_blocked_decode<Format>(weight_data, k, weight_k, decoded);
        } else {
            #pragma unroll
            for (uint i = 0; i < weight_vectors; ++i) decoded[i] = float4(0.0f);
        }
        const device packed_float4* activations = reinterpret_cast<device const packed_float4*>(input_data + k);
        const float4 left = float4(activations[0]);
        const float4 right = float4(activations[1]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint v = 0; v < weight_vectors; ++v) {
            #pragma unroll
            for (uint lane = 0; lane < 4u; ++lane) {
                weight_stage[(v / 2u) * 8u * fragment_elements + (v % 2u * 4u + lane) * matrix_dim] =
                    decoded[v][lane];
            }
        }
        *reinterpret_cast<threadgroup packed_float4*>(input_stage) = packed_float4(left);
        *reinterpret_cast<threadgroup packed_float4*>(input_stage + 4u) = packed_float4(right);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint part = 0; part < step / matrix_dim; ++part) {
            simdgroup_float8x8 w[4], x[2];
            const threadgroup float* weight_source = weight_tiles
                + (part * 8u + channel_base / matrix_dim) * fragment_elements;
            const threadgroup float* input_source = input_tiles
                + (part * row_fragments + row_base / matrix_dim) * fragment_elements;
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                simdgroup_load(w[i], weight_source + i * fragment_elements, matrix_dim);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 2u; ++i) {
                simdgroup_load(x[i], input_source + i * fragment_elements, matrix_dim);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                simdgroup_multiply_accumulate(acc[i], x[i / 4u], w[i % 4u], acc[i]);
            }
        }
    }

    if (Tail && first_channel + channels > out_dim) {
        // Reuse the weight tile for the masked write after every SIMD group
        // has finished consuming the last K fragment.
        static_assert(!Tail || rows <= step, "Qwen4 blocked matrix tail scratch");
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            simdgroup_store(acc[i], weight_tiles + (row_base + i / 4u * matrix_dim) * channels
                + channel_base + i % 4u * matrix_dim, channels);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint valid_width = out_dim - first_channel;
        for (uint i = tid; i < rows * valid_width; i += 128u) {
            const uint row = i / valid_width;
            const uint channel = i % valid_width;
            output[ulong(first_row + row) * out_dim + first_channel + channel] =
                weight_tiles[row * channels + channel];
        }
        return;
    }
    device float* dest = output + ulong(first_row + row_base) * out_dim + first_channel + channel_base;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
        simdgroup_store(acc[i], dest + ulong(i / 4u * matrix_dim) * out_dim + i % 4u * matrix_dim, out_dim);
    }
}

using Qwen4BlockedMatrixKernel = void(
    device const uchar*, device const float*, device float*, constant uint&, constant uint&,
    uint2, uint, uint);
template [[host_name("qwen4_q5k_blocked_w64_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedQ5K>;
template [[host_name("qwen4_q8_blocked_w64_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedQ8>;
template [[host_name("qwen4_q6k_blocked_w64_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedQ6K>;
template [[host_name("qwen4_bf16_blocked_w64_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedBF16>;
template [[host_name("qwen4_f32_blocked_w64_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedF32>;

template [[host_name("qwen4_q8_blocked_w64_mhc_down_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedQ8, true>;

template [[host_name("qwen4_f32_blocked_w64_m64_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedF32, false, 64>;

template [[host_name("qwen4_bf16_blocked_w64_m64_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedBF16, false, 64>;

template [[host_name("qwen4_q8_blocked_w64_m64_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedQ8, false, 64>;

template [[host_name("qwen4_q5k_blocked_w64_m64_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedQ5K, false, 64>;

template [[host_name("qwen4_q6k_blocked_w64_m64_fp32")]] kernel Qwen4BlockedMatrixKernel
qwen4_dense_blocked_w64_fp32<Qwen4BlockedQ6K, false, 64>;
