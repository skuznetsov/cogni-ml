// Append after Ops::P8_SINGLE_SOURCE. AP8 keeps the compact P8 code planes
// contiguous, then addresses adaptive 64-row metadata blocks through an
// absolute-offset directory. Directory bit zero selects two or four exact
// exceptions for every vector in that block.

static inline uint dory2_ap8_directory_entry(device const uchar *packed,
                                              uint cold_rows, uint head,
                                              uint block, uint side) {
    const size_t code_bytes = size_t(cold_rows) * 16u * 128u;
    const size_t blocks = size_t(cold_rows) / 64u;
    const size_t index = (size_t(head) * blocks + block) * 2u + side;
    return ((device const uint *)(packed + code_bytes))[index];
}

// A compact P8 code word covers the lane's four adjacent channels in one
// side of the head/position vector pair.
static inline uint2 dory2_ap8_codes(device const uchar *packed,
                                    uint cold_rows, uint head, uint row,
                                    uint lane) {
    const size_t vector = (size_t(head) * cold_rows + row) * 2u;
    device const uint *key = (device const uint *)(packed + vector * 128u);
    device const uint *value = key + 32u;
    return uint2(key[lane], value[lane]);
}

// One lane fetches the metadata for a whole KV position. All lanes
// consume these records in sequence through converged SIMD broadcasts.
static inline uint3 dory2_ap8_record(device const uchar *packed, uint entry, uint row) {
    const uint stride = 2u + (entry & 1u);
    device const uint *record = (device const uint *)(packed + (entry & ~1u)) + row * stride;
    // Arrange all four channels and high bytes once before broadcasting.
    const uint a = record[1], b = stride == 3u ? record[2] : 0xffffffffu;
    return uint3(record[0], (a & 0xffffu) | (b << 16u), (a >> 16u) | (b & 0xffff0000u));
}

static inline half4 dory2_ap8_unpack_lane(uint word, uint3 record,
                                          threadgroup const float *levels, uint lane) {
    // Round the product and sum separately before rounding to binary16.
    #pragma METAL fp contract(off)
    const float2 moments = float2(as_type<half2>(record.x));
    const float4 level = float4(levels[word & 255u],
                                levels[(word >> 8u) & 255u],
                                levels[(word >> 16u) & 255u],
                                levels[word >> 24u]);
    const float4 product = moments.y * level;
    const float4 reconstructed = moments.x + product;
    ushort4 bits = as_type<ushort4>(half4(reconstructed));

    const ushort4 channels = ushort4(lane * 4u) + ushort4(0u, 1u, 2u, 3u);
    const ushort4 indices = ushort4(as_type<uchar4>(record.y));
    const ushort4 high = ushort4(as_type<uchar4>(record.z)) << 8u;
    // 255 cannot match any channel. Shifted high bytes never equal 0xffff.
    ushort4 chosen = ushort4(0xffffu);
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        chosen = select(chosen, ushort4(high[i]), channels == indices[i]);
    const ushort4 low = ushort4(as_type<uchar4>(word));
    bits = select(bits, chosen | low, chosen != ushort4(0xffffu));
    return as_type<half4>(bits);
}

// Canonical diagnostic order is [row, K/V side, head, channel]. One SIMD32
// group reconstructs one vector; the packed code and directory orders differ.
kernel void dory2_ap8_unpack(device const uchar *packed [[buffer(0)]],
                             device const float *source_levels [[buffer(1)]],
                             device half4 *out [[buffer(2)]],
                             constant uint &cold_rows [[buffer(3)]],
                             uint vector [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    if (cold_rows == 0u || vector / 16u >= cold_rows) return;
    threadgroup float levels[256];
    dory2_p8_stage_levels(source_levels, levels, lane);

    const uint row = vector / 16u;
    const uint side_head = vector & 15u;
    const uint side = side_head / 8u;
    const uint head = side_head & 7u;
    const uint block = row / 64u;
    const uint entry = dory2_ap8_directory_entry(packed, cold_rows, head, block, side);
    const uint2 codes = dory2_ap8_codes(packed, cold_rows, head, row, lane);
    const uint word = side == 0u ? codes.x : codes.y;
    const uint3 record = dory2_ap8_record(packed, entry, row & 63u);
    out[vector * 32u + lane] = dory2_ap8_unpack_lane(word, record, levels, lane);
}

// Every reduction partition starts with six nonempty cold tiles.
// The final two planes cover the hot suffix. Empty hot tiles contribute
// a zero numerator and denominator with peak -inf.
static inline uint dory2_ap8_boundary(uint tile, uint count, uint cold) {
    return tile < 96u ? tile * 32u : cold + (count - cold) * (tile - 96u) / 32u;
}

#if DORY2_AP8_CONTROL
#define AP8_SPLIT dory2_attention_p8_control_split
#else
#define AP8_SPLIT dory2_attention_ap8_split
#endif
kernel void AP8_SPLIT(device const float4 *q [[buffer(0)]],
                                      device const half4 *hot [[buffer(1)]],
                                      device float4 *partials [[buffer(2)]],
                                      constant uint &pos [[buffer(3)]],
                                      device const uchar *packed [[buffer(4)]],
                                      device const float *source_levels [[buffer(5)]],
                                      constant uint &cold_rows [[buffer(6)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint kv_head = group.x, part = group.y, block = group.z;
    const uint count = pos + 1u;
    const uint tile = block * dory2_attention_parts + part;
    const uint begin = dory2_ap8_boundary(tile, count, cold_rows);
    const uint end = dory2_ap8_boundary(tile + 1u, count, cold_rows);

    threadgroup float levels[256];
    const uint h = kv_head * 3u;
    const uint qbase = h * 32u + lane;
    const float4 query0 = q[qbase], query1 = q[qbase + 32u], query2 = q[qbase + 64u];
    Dory2P8State state = {float4(0.0f), float4(0.0f), float4(0.0f), -INFINITY, 0.0f};

    const uint cold_end = min(end, cold_rows);
    if (begin < cold_end) {
        dory2_p8_stage_levels(source_levels, levels, lane);
#if DORY2_AP8_CONTROL
        // Production Compact decoder with the same split and fold.
        device const uchar *row = packed + size_t(begin) * 2304u + kv_head * 144u;
        uint2 codes = dory2_p8_codes(row, lane);
        for (uint t = begin; t < cold_end; ++t) {
            const uint advance = t + 1u < cold_end ? 2304u : 0u;
            const uint2 next = dory2_p8_codes(row + advance, lane);
            dory2_p8_consume(query0, query1, query2, row, codes, levels, lane, state);
            codes = next;
            row += advance;
        }
#else
        const uint page = begin / 64u;
        const uint entry_k = dory2_ap8_directory_entry(packed, cold_rows, kv_head, page, 0u);
        const uint entry_v = dory2_ap8_directory_entry(packed, cold_rows, kv_head, page, 1u);
        const uint row = (begin & 32u) + lane;
        const uint3 k_records = dory2_ap8_record(packed, entry_k, row);
        const uint3 v_records = dory2_ap8_record(packed, entry_v, row);
        device const uint *codes = (device const uint *)packed +
            (size_t(kv_head) * cold_rows + begin) * 64u + lane;
        uint2 pair = uint2(codes[0], codes[32]);
        #pragma unroll 2
        for (uint i = 0; i < 32u; ++i) {
            const uint ahead = ((i + 1u) & 31u) * 64u;
            const uint2 next = uint2(codes[ahead], codes[ahead + 32u]);
            const uint3 kr = simd_broadcast(k_records, i);
            const uint3 vr = simd_broadcast(v_records, i);
            const float4 key = float4(dory2_ap8_unpack_lane(pair.x, kr, levels, lane));
            const float4 value = float4(dory2_ap8_unpack_lane(pair.y, vr, levels, lane));
            dory2_p8_step(query0, query1, query2, key, value, lane, state);
            pair = next;
        }
#endif
    }

    // The hot suffix starts at cold_rows and continues in absolute token order.
    for (uint t = max(begin, cold_rows); t < end; ++t) {
        const size_t base = (size_t)(t - cold_rows) * 512u + kv_head * 32u + lane;
        dory2_p8_step(query0, query1, query2, float4(hot[base]),
                      float4(hot[base + 256u]), lane, state);
    }

    const uint offset0 = ((block * 24u + h) * dory2_attention_parts + part) * dory2_attention_part_stride;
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

#undef AP8_SPLIT
