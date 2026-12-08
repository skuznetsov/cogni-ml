// W64xM64 tile: eight SIMD groups each own eight routes and all 64 outputs.
// The two 64x64 half tiles occupy 16 KiB; after the last K iteration, that
// storage is reused for the 64x64 FP32 result tile.
template<typename Scalar>
kernel void qwen4_moe_wide_down_m64(
    device const uchar* weights [[buffer(0)]],
    device const Scalar* input [[buffer(1)]],
    device const uint* groups [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint ROUTES = 64u;
    constexpr uint OUTPUTS = 64u;
    constexpr uint K = 64u;
    constexpr uint THREADS = 256u;
    constexpr uint stage_bytes = (ROUTES + OUTPUTS) * K * sizeof(half);
    constexpr uint result_bytes = ROUTES * OUTPUTS * sizeof(float);
    constexpr uint scratch_bytes = stage_bytes > result_bytes ? stage_bytes : result_bytes;
    static_assert(scratch_bytes == 16u * 1024u, "W64xM64 K64 scratch layout");
    static_assert(scratch_bytes <= 16u * 1024u, "threadgroup footprint under shader validation");
    threadgroup uint scratch[scratch_bytes / sizeof(uint)];
    threadgroup half* activation_tile = reinterpret_cast<threadgroup half*>(scratch);
    threadgroup half* weight_tile = activation_tile + ROUTES * K;

    const uint blocks_per_row = params[0];
    const uint output_dim = params[1];
    const uint expert_count = params[2];
    const uint route_count = params[3];
    const uint input_dim = blocks_per_row * 256u;
    const device uint* descriptor = groups + ulong(group.y) * 66ul;
    const uint expert = descriptor[0];
    const uint count = descriptor[1];
    if (expert >= expert_count || count == 0u || count > ROUTES || group.x * OUTPUTS >= output_dim) return;

    const uint first_output = group.x * OUTPUTS;
    const ulong row_bytes = ulong(blocks_per_row) * 144ul;
    const ulong expert_bytes = ulong(output_dim) * row_bytes;
    const uint route_base = uint(simd) * 8u;
    const bool active = route_base < count;
    const uint active_rows = (count + 7u) & ~7u;

    simdgroup_float8x8 accumulator0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accumulator1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accumulator2 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accumulator3 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accumulator4 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accumulator5 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accumulator6 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 accumulator7 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    // Four rows are staged by each thread per K64 pass.
    constexpr uint vectors_per_row = K / 4u;
    constexpr uint rows_per_pass = THREADS / vectors_per_row;
    const uint first_route = uint(tid) / vectors_per_row;
    const uint input_k = (uint(tid) % vectors_per_row) * 4u;
    for (uint k_base = 0u; k_base < input_dim; k_base += K) {
        for (uint route_slot = first_route; route_slot < active_rows; route_slot += rows_per_pass) {
            half4 values = 0.0h;
            if (route_slot < count) {
                const uint route = descriptor[2u + route_slot];
                if (route < route_count) {
                    values = qwen4_moe_down_load(
                        input + ulong(route) * ulong(input_dim) + ulong(k_base + input_k));
                }
            }
            threadgroup packed_half4* destination = reinterpret_cast<threadgroup packed_half4*>(
                activation_tile + route_slot * K + input_k);
            *destination = packed_half4(values);
        }

        // Every packed vector supplies four values to each half of a Q4_K pair.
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
            simdgroup_half8x8 weights4, weights5, weights6, weights7;
            for (uint k_local = 0u; k_local < K; k_local += 8u) {
                simdgroup_load(activations, activation_tile + route_base * K + k_local, K);
                simdgroup_load(weights0, weight_tile + 0u * K + k_local, K, 0, true);
                simdgroup_load(weights1, weight_tile + 8u * K + k_local, K, 0, true);
                simdgroup_load(weights2, weight_tile + 16u * K + k_local, K, 0, true);
                simdgroup_load(weights3, weight_tile + 24u * K + k_local, K, 0, true);
                simdgroup_load(weights4, weight_tile + 32u * K + k_local, K, 0, true);
                simdgroup_load(weights5, weight_tile + 40u * K + k_local, K, 0, true);
                simdgroup_load(weights6, weight_tile + 48u * K + k_local, K, 0, true);
                simdgroup_load(weights7, weight_tile + 56u * K + k_local, K, 0, true);
                simdgroup_multiply_accumulate(accumulator0, activations, weights0, accumulator0);
                simdgroup_multiply_accumulate(accumulator1, activations, weights1, accumulator1);
                simdgroup_multiply_accumulate(accumulator2, activations, weights2, accumulator2);
                simdgroup_multiply_accumulate(accumulator3, activations, weights3, accumulator3);
                simdgroup_multiply_accumulate(accumulator4, activations, weights4, accumulator4);
                simdgroup_multiply_accumulate(accumulator5, activations, weights5, accumulator5);
                simdgroup_multiply_accumulate(accumulator6, activations, weights6, accumulator6);
                simdgroup_multiply_accumulate(accumulator7, activations, weights7, accumulator7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // All operands are dead. Reuse the same 16 KiB for the FP32 epilogue tile.
    threadgroup float* result_tile = reinterpret_cast<threadgroup float*>(scratch);
    if (active) {
        simdgroup_store(accumulator0, result_tile + route_base * OUTPUTS + 0u, OUTPUTS);
        simdgroup_store(accumulator1, result_tile + route_base * OUTPUTS + 8u, OUTPUTS);
        simdgroup_store(accumulator2, result_tile + route_base * OUTPUTS + 16u, OUTPUTS);
        simdgroup_store(accumulator3, result_tile + route_base * OUTPUTS + 24u, OUTPUTS);
        simdgroup_store(accumulator4, result_tile + route_base * OUTPUTS + 32u, OUTPUTS);
        simdgroup_store(accumulator5, result_tile + route_base * OUTPUTS + 40u, OUTPUTS);
        simdgroup_store(accumulator6, result_tile + route_base * OUTPUTS + 48u, OUTPUTS);
        simdgroup_store(accumulator7, result_tile + route_base * OUTPUTS + 56u, OUTPUTS);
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

template [[host_name("qwen4_moe_mma_q4k_down_w64_m64")]] kernel Qwen4WideDown<float>
qwen4_moe_wide_down_m64<float>;

template [[host_name("qwen4_moe_mma_q4k_down_w64_m64_compact")]] kernel Qwen4WideDown<half>
qwen4_moe_wide_down_m64<half>;
