// 128 tokens by 32 channels, with independent K8 accumulators for both
// projections. Store only the BF16-rounded SwiGLU result.
kernel void ideogram46_nf4_fused_gate_up(
    device const uchar* gate_weights [[buffer(0)]],
    device const float* gate_scales [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& in_dim [[buffer(4)]],
    constant uint& out_dim [[buffer(5)]],
    constant uint& tokens [[buffer(6)]],
    constant float* gate_codebook [[buffer(7)]],
    device const uchar* up_weights [[buffer(8)]],
    device const float* up_scales [[buffer(9)]],
    constant float* up_codebook [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint Tile = 32;
    constexpr uint TokenTile = 128;
    constexpr uint Fragment = 8;
    constexpr uint FragmentSize = 64;
    constexpr uint WeightFragments = Tile / Fragment;
    constexpr uint TokenFragments = TokenTile / Fragment;
    const uint first_out = group.x * Tile;
    const uint first_token = group.y * TokenTile;
    const uint out_base = 16 * (simd >> 2);
    const uint token_base = 32 * (simd & 3u);
    const uint token_count = min(tokens - first_token, TokenTile);
    const uint row = tid / 8;
    const uint col = (tid % 8) * 4;
    const ulong weight_start = ulong(first_out + row) * in_dim;
    const ulong input_start = ulong(first_token + row) * in_dim;
    threadgroup float gate_tile[Tile * Tile];
    threadgroup float up_tile[Tile * Tile];
    threadgroup float input_tile[TokenTile * Tile];
    simdgroup_float8x8 gate[4][2], up[4][2];
    #pragma unroll
    for (uint panel = 0; panel < 4; ++panel) {
        #pragma unroll
        for (uint part = 0; part < 2; ++part) {
            gate[panel][part] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            up[panel][part] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }
    for (uint k = 0; k < in_dim; k += Tile) {
        const ulong index = (weight_start + k + col) / 2;
        const ulong scale_index = (weight_start + k) / 64;
        const float4 g = ideogram46_round_bf16(
            ideogram46_nf4(gate_weights[index], gate_weights[index + 1], gate_codebook) * gate_scales[scale_index]);
        const float4 u = ideogram46_round_bf16(
            ideogram46_nf4(up_weights[index], up_weights[index + 1], up_codebook) * up_scales[scale_index]);
        const uint weight_fragment = col / Fragment * WeightFragments + row / Fragment;
        const uint weight_slot = weight_fragment * FragmentSize + row % Fragment;
        #pragma unroll
        for (uint element = 0; element < 4; ++element) {
            const uint slot = weight_slot + (col % Fragment + element) * Fragment;
            gate_tile[slot] = g[element];
            up_tile[slot] = u[element];
        }
        #pragma unroll
        for (uint segment = 0; segment < TokenTile / Tile; ++segment) {
            const float4 activation = row + segment * Tile < token_count
                ? float4(*reinterpret_cast<device const packed_float4*>(input + input_start +
                    ulong(segment) * Tile * in_dim + k + col))
                : float4(0.0f);
            const uint input_fragment = col / Fragment * TokenFragments + row / Fragment;
            const uint input_slot = input_fragment * FragmentSize + row % Fragment * Fragment + col % Fragment;
            const uint segment_offset = segment * (Tile / Fragment) * FragmentSize;
            *reinterpret_cast<threadgroup packed_float4*>(input_tile + input_slot + segment_offset) =
                packed_float4(activation);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (token_base < token_count) {
            #pragma unroll
            for (uint step = 0; step < Tile; step += Fragment) {
                simdgroup_float8x8 g0, g1, u0, u1;
                const uint slot = (step / Fragment * WeightFragments + out_base / Fragment) * FragmentSize;
                simdgroup_load(g0, gate_tile + slot, Fragment);
                simdgroup_load(g1, gate_tile + slot + FragmentSize, Fragment);
                simdgroup_load(u0, up_tile + slot, Fragment);
                simdgroup_load(u1, up_tile + slot + FragmentSize, Fragment);
                #pragma unroll
                for (uint panel = 0; panel < 4; ++panel) {
                    simdgroup_float8x8 a;
                    const uint input_fragment_index = step / Fragment * TokenFragments + token_base / Fragment + panel;
                    simdgroup_load(a, input_tile + input_fragment_index * FragmentSize, Fragment);
                    simdgroup_multiply_accumulate(gate[panel][0], a, g0, gate[panel][0]);
                    simdgroup_multiply_accumulate(gate[panel][1], a, g1, gate[panel][1]);
                    simdgroup_multiply_accumulate(up[panel][0], a, u0, up[panel][0]);
                    simdgroup_multiply_accumulate(up[panel][1], a, u1, up[panel][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint fragment_row = ((lane / 4) & 4) + ((lane / 2) % 4);
    const uint fragment_col = (((lane / 4) & 2) * 2) + (lane % 2) * 2;
    #pragma unroll
    for (uint panel = 0; panel < 4; ++panel) {
        const uint token = token_base + panel * Fragment + fragment_row;
        if (token < token_count) {
            #pragma unroll
            for (uint part = 0; part < 2; ++part) {
                #pragma unroll
                for (uint element = 0; element < 2; ++element) {
                    const float g = ideogram46_round_bf16(float4(gate[panel][part].thread_elements()[element])).x;
                    const float silu = ideogram46_round_bf16(float4(g / (1.0f + exp(-g)))).x;
                    const float u = ideogram46_round_bf16(float4(up[panel][part].thread_elements()[element])).x;
                    const uint channel = out_base + part * Fragment + fragment_col + element;
                    output[ulong(first_token + token) * out_dim + first_out + channel] = ideogram46_round_bf16(float4(silu * u)).x;
                }
            }
        }
    }
}
