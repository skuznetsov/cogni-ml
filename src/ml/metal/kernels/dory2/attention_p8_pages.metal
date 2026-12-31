// Concatenate after decoder.metal, attention_gqa.metal, and Compact P8 single-row helpers.
// The page directory is indexed by absolute row / 32. Its low bit selects the
// native record stride; the remaining bits are an absolute byte offset from
// the bound packed view. Row zero is always read from the exact FP16 header.
#define DORY2_P8_PAGES_HEADER_BYTES 4096u
#define DORY2_P8_PAGES_COMPACT_HEAD_BYTES 144u
#define DORY2_P8_PAGES_WIDE_HEAD_BYTES 160u
#define DORY2_P8_PAGES_COMPACT_ROW_BYTES 2304u
#define DORY2_P8_PAGES_WIDE_ROW_BYTES 2560u
#define DORY2_P8_PAGES_COMPACT_V_OFFSET 1152u
#define DORY2_P8_PAGES_WIDE_V_OFFSET 1280u

// Wide pages need a distinct decoder because their correction payload stores
// FP16 values instead of Compact's high bytes. Keep the page-format branch in
// the caller, outside its row loop.
static inline half4 dory2_p8_pages_unpack_wide(device const uchar *packed,
                                               uint word,
                                               threadgroup const float *levels,
                                               uint lane) {
    #pragma METAL fp contract(off)
    const uint4 header = *((device const uint4 *)(packed + 128u));
    const float2 moments = as_type<float2>(header.xy);
    const float4 level = float4(levels[word & 255u],
                                levels[(word >> 8u) & 255u],
                                levels[(word >> 16u) & 255u],
                                levels[word >> 24u]);
    const float4 product = moments.y * level;
    const float4 reconstructed = moments.x + product;
    ushort4 bits = as_type<ushort4>(half4(reconstructed));
    const ushort4 channels = ushort4(lane * 4u) + ushort4(0u, 1u, 2u, 3u);
    const uchar4 indices = as_type<uchar4>(header.z);

    const uint4 payload = *((device const uint4 *)(packed + 144u));
    const ushort4 first = as_type<ushort4>(payload.xy);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        bits = select(bits, ushort4(first[i]), channels == ushort(indices[i]));
    if (header.w != 0xffffffffu) {
        const uchar4 extra = as_type<uchar4>(header.w);
        const ushort4 last = as_type<ushort4>(payload.zw);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i)
            bits = select(bits, ushort4(last[i]), channels == ushort(extra[i]));
    }
    return as_type<half4>(bits);
}

static inline uint2 dory2_p8_pages_wide_codes(device const uchar *row, uint lane) {
    return uint2(dory2_p8_word(row, lane), dory2_p8_word(row + DORY2_P8_PAGES_WIDE_V_OFFSET, lane));
}

// One SIMD group per (KV head, split part, 256-key block), matching the
// existing P8 reduction layout. Page-directory reads are hoisted over the
// contiguous rows belonging to each page.
kernel void dory2_attention_p8_pages_split(
    device const float4 *q [[buffer(0)]],
    device const half4 *hot [[buffer(1)]],
    device float4 *partials [[buffer(2)]],
    constant uint &pos [[buffer(3)]],
    device const uchar *packed [[buffer(4)]],
    device const float *source_levels [[buffer(5)]],
    constant uint &cold_rows [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint kv_head = group.x;
    const uint part = group.y;
    const uint block = group.z;
    const uint count = pos + 1u;
    const uint begin = count * part / dory2_attention_parts + block * 256u;
    const uint end = min(begin + 256u, count * (part + 1u) / dory2_attention_parts);
    if (begin >= end) return;

    const uint cold_end = min(end, cold_rows);
    threadgroup float levels[256];
    // This condition is group-uniform. Hot-only groups never consume levels,
    // so they can skip both the table reads and the staging barrier.
    if (begin < cold_end) dory2_p8_stage_levels(source_levels, levels, lane);
    const uint h = kv_head * 3u;
    const uint qbase = h * 32u + lane;
    const float4 query0 = q[qbase];
    const float4 query1 = q[qbase + 32u];
    const float4 query2 = q[qbase + 64u];
    Dory2P8State state = {
        float4(0.0f), float4(0.0f), float4(0.0f), -INFINITY, 0.0f
    };

    uint t = begin;
    if (t == 0u && cold_end != 0u) {
        // Page zero reserves a dummy packed row for this exact FP16 header.
        const device half4 *header = (device const half4 *)packed;
        const float4 key = float4(header[kv_head * 32u + lane]);
        const float4 value = float4(header[8u * 32u + kv_head * 32u + lane]);
        dory2_p8_step(query0, query1, query2, key, value, lane, state);
        ++t;
    }
    const device uint *directory = (device const uint *)(packed + DORY2_P8_PAGES_HEADER_BYTES);
    while (t < cold_end) {
        const uint page = t >> 5u;
        const uint entry = directory[page];
        const device uchar *page_base = packed + (entry & ~1u);
        const uint page_end = min(cold_end, (page + 1u) * 32u);
        if ((entry & 1u) != 0u) {
            const device uchar *row = page_base + (t & 31u) * DORY2_P8_PAGES_WIDE_ROW_BYTES +
                                      kv_head * DORY2_P8_PAGES_WIDE_HEAD_BYTES;
            uint2 codes = dory2_p8_pages_wide_codes(row, lane);
            for (; t < page_end; ++t) {
                const uint advance = t + 1u < page_end ? DORY2_P8_PAGES_WIDE_ROW_BYTES : 0u;
                const uint2 next = dory2_p8_pages_wide_codes(row + advance, lane);
                const float4 key = float4(dory2_p8_pages_unpack_wide(row, codes.x, levels, lane));
                const float4 value = float4(dory2_p8_pages_unpack_wide(
                    row + DORY2_P8_PAGES_WIDE_V_OFFSET, codes.y, levels, lane));
                dory2_p8_step(query0, query1, query2, key, value, lane, state);
                codes = next;
                row += advance;
            }
        } else {
            // Reuse the Compact decoder. Look ahead only within this page:
            // the next directory entry can change stride or end the stream.
            const device uchar *row = page_base + (t & 31u) * DORY2_P8_PAGES_COMPACT_ROW_BYTES +
                                      kv_head * DORY2_P8_PAGES_COMPACT_HEAD_BYTES;
            uint2 codes = dory2_p8_codes(row, lane);
            for (; t < page_end; ++t) {
                const uint advance = t + 1u < page_end ? DORY2_P8_PAGES_COMPACT_ROW_BYTES : 0u;
                const uint2 next = dory2_p8_codes(row + advance, lane);
                dory2_p8_consume(query0, query1, query2, row, codes, levels, lane, state);
                codes = next;
                row += advance;
            }
        }
    }

    // Continue the same online softmax through the mutable FP16 suffix.
    for (uint hot_row = max(begin, cold_rows); hot_row < end; ++hot_row) {
        const size_t base = (size_t)(hot_row - cold_rows) * 512u + kv_head * 32u + lane;
        dory2_p8_step(query0, query1, query2, float4(hot[base]), float4(hot[base + 256u]), lane, state);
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

// Diagnostic reconstruction into the native [K heads, V heads, 128] FP16
// row layout. Grid axes are vector, page, and row within the page.
kernel void dory2_p8_pages_unpack(
    device const uchar *packed [[buffer(0)]],
    device const float *source_levels [[buffer(1)]],
    device half4 *out [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float levels[256];
    dory2_p8_stage_levels(source_levels, levels, lane);

    const uint row = group.y * 32u + group.z;
    const uint vector = group.x;
    const uint kv_head = vector & 7u;
    const bool is_value = vector >= 8u;
    half4 reconstructed;
    if (row == 0u) {
        const device half4 *header = (device const half4 *)packed;
        reconstructed = header[(is_value ? 8u : 0u) * 32u + kv_head * 32u + lane];
    } else {
        const device uint *directory = (device const uint *)(packed + DORY2_P8_PAGES_HEADER_BYTES);
        const uint entry = directory[group.y];
        const bool wide = (entry & 1u) != 0u;
        const uint head_bytes = wide ? DORY2_P8_PAGES_WIDE_HEAD_BYTES : DORY2_P8_PAGES_COMPACT_HEAD_BYTES;
        const uint v_offset = wide ? DORY2_P8_PAGES_WIDE_V_OFFSET : DORY2_P8_PAGES_COMPACT_V_OFFSET;
        const uint row_bytes = wide ? DORY2_P8_PAGES_WIDE_ROW_BYTES : DORY2_P8_PAGES_COMPACT_ROW_BYTES;
        const device uchar *record = packed + (entry & ~1u) + group.z * row_bytes;
        const device uchar *head = record + (is_value ? v_offset : 0u) + kv_head * head_bytes;
        const uint word = ((device const uint *)head)[lane];
        reconstructed = wide ? dory2_p8_pages_unpack_wide(head, word, levels, lane)
                             : dory2_p8_unpack_lane(head, word, levels, lane);
    }
    out[(size_t)row * 512u + vector * 32u + lane] = reconstructed;
}

#undef DORY2_P8_PAGES_HEADER_BYTES
#undef DORY2_P8_PAGES_COMPACT_HEAD_BYTES
#undef DORY2_P8_PAGES_WIDE_HEAD_BYTES
#undef DORY2_P8_PAGES_COMPACT_ROW_BYTES
#undef DORY2_P8_PAGES_WIDE_ROW_BYTES
#undef DORY2_P8_PAGES_COMPACT_V_OFFSET
#undef DORY2_P8_PAGES_WIDE_V_OFFSET
