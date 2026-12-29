// Concatenate after GDP_MV: shared Q4_K helpers and block_q4_K are defined
// there. This opt-in decode kernel fuses modulated RMS with adapter-down.
//
// Launch 256 threads per group. Each group computes the same 3072-wide RMS
// row; its eight SIMD groups each produce DORY2_RMS_ADAPTER_ROWS adapter
// outputs. Only group.x == 0 publishes the normalized row; every group keeps
// its private normalized copy in threadgroup memory for the Q4 dot.
#ifndef DORY2_RMS_ADAPTER_ROWS
#define DORY2_RMS_ADAPTER_ROWS 1
#endif
#if DORY2_RMS_ADAPTER_ROWS != 1 && DORY2_RMS_ADAPTER_ROWS != 2 && DORY2_RMS_ADAPTER_ROWS != 4
#error "DORY2_RMS_ADAPTER_ROWS must be 1, 2, or 4"
#endif
constant uint DORY2_RMS_ADAPTER_HIDDEN = 3072u;
constant uint DORY2_RMS_ADAPTER_RANK = 256u;
constant uint DORY2_RMS_ADAPTER_VALUES_PER_THREAD = 12u;
constant uint DORY2_RMS_ADAPTER_SIMDGROUPS = 8u;
constant uint DORY2_RMS_ADAPTER_ROWS_PER_SIMDGROUP = DORY2_RMS_ADAPTER_ROWS;

kernel void dory2_rms_adapter_down(
    device const float *x [[buffer(0)]],
    device const float *norm_weight [[buffer(1)]],
    device float *norm_out [[buffer(2)]],
    device const float *gamma [[buffer(3)]],
    device const float *beta [[buffer(4)]],
    device const uchar *wdn [[buffer(5)]],
    device float *down [[buffer(6)]],
    device const float *adapter_gate [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    threadgroup float sums[DORY2_RMS_ADAPTER_SIMDGROUPS];
    threadgroup float normalized_row[DORY2_RMS_ADAPTER_HIDDEN];

    float values[DORY2_RMS_ADAPTER_VALUES_PER_THREAD];
    float weights[DORY2_RMS_ADAPTER_VALUES_PER_THREAD];
    float gammas[DORY2_RMS_ADAPTER_VALUES_PER_THREAD];
    float betas[DORY2_RMS_ADAPTER_VALUES_PER_THREAD];
    float sum = 0.0f;

    // Preserve dory2_rms_one<true>'s per-thread element and accumulation order.
    #pragma unroll
    for (uint j = 0; j < DORY2_RMS_ADAPTER_VALUES_PER_THREAD; ++j) {
        const uint i = tid + j * 256u;
        values[j] = x[i];
        weights[j] = norm_weight[i];
        gammas[j] = gamma[i];
        betas[j] = beta[i];
        sum += values[j] * values[j];
    }

    sum = simd_sum(sum);
    if (lane == 0u) sums[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = 1.0f / precise::sqrt(
        simd_sum(lane < DORY2_RMS_ADAPTER_SIMDGROUPS ? sums[lane] : 0.0f) /
        float(DORY2_RMS_ADAPTER_HIDDEN) + 1e-5f);

    #pragma unroll
    for (uint j = 0; j < DORY2_RMS_ADAPTER_VALUES_PER_THREAD; ++j) {
        const uint i = tid + j * 256u;
        const float normalized = (values[j] * inverse) * weights[j];
        const float modulated = normalized * (1.0f + gammas[j]) + betas[j];
        normalized_row[i] = modulated;
        if (group == 0u) norm_out[i] = modulated;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The shared Q4 helper uses MV_NSG=2. Map each physical SIMD group onto a
    // distinct logical two-SIMD dispatch slot so all eight groups in this
    // threadgroup work on disjoint adapter output tiles.
    threadgroup const float *normalized_input = normalized_row;
    const uint logical_group = group * (DORY2_RMS_ADAPTER_SIMDGROUPS / 2u) + simd / 2u;
    simd_mv_q4k_f32_impl<Q4KMatVec::AdapterDown, false,
                         DORY2_RMS_ADAPTER_ROWS_PER_SIMDGROUP, true>(
        wdn, normalized_input, down, DORY2_RMS_ADAPTER_HIDDEN,
        DORY2_RMS_ADAPTER_RANK, 1u, uint3(logical_group, 0u, 0u),
        ushort(lane), ushort(simd % 2u), adapter_gate);
}
