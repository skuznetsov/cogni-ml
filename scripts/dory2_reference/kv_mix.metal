// Mixed Gaussian P4/P6/P8 blocks for the Dory2 128-tile attention schedule.
// The first exact FP16 token is followed by a [head,block,side] directory;
// each tagged entry addresses one contiguous 32-row block.

static inline uint dory2_mix_directory_entry(device const uchar *packed,
                                              uint cold_rows, uint head,
                                              uint block, uint side) {
    const size_t directory = 4096u;
    const size_t blocks = size_t(cold_rows) / 32u;
    const size_t index = (size_t(head) * blocks + block) * 2u + side;
    return ((device const uint *)(packed + directory))[index];
}

static inline uint dory2_mix_record_bytes(uint kind) {
    return kind == 0u ? 76u : (kind == 1u ? 108u : 140u);
}

// Each lane owns four adjacent channels. All records are word-aligned,
// including the 12-byte header, and a whole tile uses one precision per side.
static inline uint4 dory2_mix_codes(device const uchar *record, uint kind, uint lane) {
    device const uchar *codes = record + 12u;
    if (kind == 2u) return uint4(((device const uchar4 *)codes)[lane]);
    const uint word = ((device const ushort *)codes)[lane];
    const uint4 low = (uint4(word) >> uint4(0u, 4u, 8u, 12u)) & 15u;
    if (kind == 0u) return low;
    const uint4 high = (uint4(codes[64u + lane]) >> uint4(0u, 2u, 4u, 6u)) & 3u;
    return low | (high << 4u);
}

static inline half4 dory2_mix_unpack_lane(device const uchar *record, uint kind,
                                           threadgroup const float *levels,
                                           uint lane) {
    #pragma METAL fp contract(off)
    const uint level_base = kind == 0u ? 0u : (kind == 1u ? 16u : 80u);
    const uint c0 = lane * 4u;
    const uint4 code = dory2_mix_codes(record, kind, lane);
    const float4 level = float4(levels[level_base + code.x], levels[level_base + code.y],
                                levels[level_base + code.z], levels[level_base + code.w]);
    const uint moment_word = *((device const uint *)record);
    const float2 moments = float2(as_type<half2>(moment_word));
    const float4 product = moments.y * level;
    const float4 reconstructed = moments.x + product;
    ushort4 bits = as_type<ushort4>(half4(reconstructed));

    const uint patch0 = *((device const uint *)(record + 4u));
    const uint patch1 = *((device const uint *)(record + 8u));
    const ushort4 channels = ushort4(ushort(c0), ushort(c0 + 1u), ushort(c0 + 2u), ushort(c0 + 3u));
    bits = select(bits, ushort4(patch0 >> 16u), channels == ushort4(patch0 & 255u));
    bits = select(bits, ushort4(patch1 >> 16u), channels == ushort4(patch1 & 255u));
    return as_type<half4>(bits);
}

static inline half4 dory2_mix_exact_row0(device const uchar *packed,
                                          uint side, uint head, uint lane) {
    const size_t offset = size_t(side) * 8u * 128u * 2u + size_t(head) * 128u * 2u;
    device const half4 *exact = (device const half4 *)(packed + offset);
    return exact[lane];
}

static inline half4 dory2_mix_decode_tagged(device const uchar *packed,
                                             uint tagged, uint head, uint side,
                                             uint row_in_block, uint absolute_row,
                                             threadgroup const float *levels,
                                             uint lane) {
    if (absolute_row == 0u) return dory2_mix_exact_row0(packed, side, head, lane);
    const uint kind = tagged & 3u;
    const uint offset = tagged & 0xfffffffcu;
    device const uchar *record = packed + size_t(offset) + size_t(row_in_block) * dory2_mix_record_bytes(kind);
    return dory2_mix_unpack_lane(record, kind, levels, lane);
}

// Diagnostic order is [row, K/V side, head, channel]. Each SIMD32 group
// reconstructs one 128-channel vector as 32 contiguous half4 values.
kernel void dory2_mixed_qbit_unpack(device const uchar *packed [[buffer(0)]],
                                    device const float *source_levels [[buffer(1)]],
                                    device half4 *out [[buffer(2)]],
                                    constant uint &cold_rows [[buffer(3)]],
                                    uint vector_index [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (cold_rows != 3072u || vector_index / 16u >= cold_rows) return;
    threadgroup float levels[336];
    for (uint i = lane; i < 336u; i += 32u) levels[i] = source_levels[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = vector_index / 16u;
    const uint side_head = vector_index & 15u;
    const uint side = side_head / 8u;
    const uint head = side_head & 7u;
    const uint block = row / 32u;
    const uint row_in_block = row & 31u;
    const uint tagged = row == 0u ? 0u : dory2_mix_directory_entry(packed, cold_rows, head, block, side);
    out[vector_index * 32u + lane] = dory2_mix_decode_tagged(
        packed, tagged, head, side, row_in_block, row, levels, lane);
}

// Match the existing 128-tile AP8 schedule: 96 exact 32-row cold tiles,
// followed by 32 evenly split hot-suffix tiles.
static inline uint dory2_mix_boundary(uint tile, uint count, uint cold) {
    return tile < 96u ? tile * 32u : cold + (count - cold) * (tile - 96u) / 32u;
}

kernel void dory2_attention_mixed_qbit_split(device const float4 *q [[buffer(0)]],
                                             device const half4 *hot [[buffer(1)]],
                                             device float4 *partials [[buffer(2)]],
                                             constant uint &pos [[buffer(3)]],
                                             device const uchar *packed [[buffer(4)]],
                                             device const float *source_levels [[buffer(5)]],
                                             constant uint &cold_rows [[buffer(6)]],
                                             uint3 group [[threadgroup_position_in_grid]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    const uint kv_head = group.x, part = group.y, plane = group.z;
    const uint count = pos + 1u;
    const uint tile = plane * dory2_attention_parts + part;
    const uint begin = dory2_mix_boundary(tile, count, cold_rows);
    const uint end = dory2_mix_boundary(tile + 1u, count, cold_rows);

    threadgroup float levels[336];
    const uint h = kv_head * 3u;
    const uint qbase = h * 32u + lane;
    const float4 query0 = q[qbase], query1 = q[qbase + 32u], query2 = q[qbase + 64u];
    Dory2P8State state = {float4(0.0f), float4(0.0f), float4(0.0f), -INFINITY, 0.0f};

    const uint cold_end = min(end, cold_rows);
    if (begin < cold_end) {
        for (uint i = lane; i < 336u; i += 32u) levels[i] = source_levels[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint block = begin / 32u;
        const uint row_base = begin & 31u;
        const uint tagged_k = dory2_mix_directory_entry(packed, cold_rows, kv_head, block, 0u);
        const uint tagged_v = dory2_mix_directory_entry(packed, cold_rows, kv_head, block, 1u);
        for (uint i = 0u; i < 32u; ++i) {
            const uint row_in_block = row_base + i;
            const uint row = begin + i;
            const half4 key = dory2_mix_decode_tagged(packed, tagged_k, kv_head, 0u,
                                                       row_in_block, row, levels, lane);
            const half4 value = dory2_mix_decode_tagged(packed, tagged_v, kv_head, 1u,
                                                         row_in_block, row, levels, lane);
            dory2_p8_step(query0, query1, query2, float4(key), float4(value), lane, state);
        }
    }

    for (uint t = max(begin, cold_rows); t < end; ++t) {
        const size_t base = size_t(t - cold_rows) * 512u + kv_head * 32u + lane;
        dory2_p8_step(query0, query1, query2, float4(hot[base]),
                      float4(hot[base + 256u]), lane, state);
    }

    const uint offset0 = ((plane * 24u + h) * dory2_attention_parts + part) * dory2_attention_part_stride;
    const uint offset1 = offset0 + dory2_attention_parts * dory2_attention_part_stride;
    const uint offset2 = offset1 + dory2_attention_parts * dory2_attention_part_stride;
    partials[offset0 + lane] = state.acc0;
    partials[offset1 + lane] = state.acc1;
    partials[offset2 + lane] = state.acc2;
    if (lane < 3u) {
        const uint stats = offset0 + lane * dory2_attention_parts * dory2_attention_part_stride + 32u;
        partials[stats] = float4(state.peak, state.denom, 0.0f, 0.0f);
    }
}
