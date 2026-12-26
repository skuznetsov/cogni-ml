// Concatenate after decoder.metal and attention_gqa.metal.
// Each cold row holds eight K vectors followed by eight V vectors. A vector
// has 128 code bytes and two Float32 moments. The wide format stores eight
// channel indices and original halves. The compact format stores four channel
// indices and original high bytes, with each original low byte in its code slot.
#if defined(DORY2_P8_COMPACT) && DORY2_P8_COMPACT
#define DORY2_P8_HEAD_BYTES 144u
#define DORY2_P8_ROW_BYTES 2304u
#define DORY2_P8_V_OFFSET 1152u
#define DORY2_P8_UNPACK dory2_p8_compact_unpack
#define DORY2_P8_SPLIT dory2_attention_p8_compact_split
#else
#define DORY2_P8_HEAD_BYTES 160u
#define DORY2_P8_ROW_BYTES 2560u
#define DORY2_P8_V_OFFSET 1280u
#define DORY2_P8_UNPACK dory2_p8_unpack
#define DORY2_P8_SPLIT dory2_attention_p8_split
#endif

// Both entry points dispatch exactly one SIMD32 per threadgroup. Share the
// full FP32 table across the two vectors of every cold row in this block.
static inline void dory2_p8_stage_levels(device const float *source,
                                          threadgroup float *levels, uint lane) {
    #pragma unroll
    for (uint i = lane; i < 256u; i += 32u)
        levels[i] = source[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

static inline half4 dory2_p8_unpack_lane(device const uchar *packed,
                                           threadgroup const float *levels, uint lane) {
    // The CPU reconstructs mean + round_f32(sigma * level), then rounds
    // the sum to binary16. Do not contract the multiply and add.
    #pragma METAL fp contract(off)
    const uint word = ((device const uint *)packed)[lane];
    const float4 level = float4(levels[word & 255u],
                                levels[(word >> 8u) & 255u],
                                levels[(word >> 16u) & 255u],
                                levels[word >> 24u]);
    // A packed head is 16-byte aligned. Its header contains both moments
    // and either four compact exceptions or all eight wide indices.
    const uint4 header = *((device const uint4 *)(packed + 128u));
    const float2 moments = as_type<float2>(header.xy);
    const float4 product = moments.y * level;
    const float4 reconstructed = moments.x + product;
    ushort4 bits = as_type<ushort4>(half4(reconstructed));

    // One SIMD group shares the sorted exception list. A 255 padding byte
    // cannot match a channel and trailing padding ends the list.
    if (header.z != 0xffffffffu) {
        const ushort4 channels = ushort4(lane * 4u) + ushort4(0, 1, 2, 3);
        const uchar4 indices = as_type<uchar4>(header.z);
#if defined(DORY2_P8_COMPACT) && DORY2_P8_COMPACT
        // Each lane can own several exceptions. Merge their exact half
        // bits with fixed channel selects instead of a dynamic half4 write.
        const ushort4 low = ushort4(as_type<uchar4>(word));
        const ushort4 high = ushort4(as_type<uchar4>(header.w)) << 8u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i)
            bits = select(bits, low | high[i], channels == ushort(indices[i]));
#else
        const ushort4 first = *((device const ushort4 *)(packed + 144u));
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i)
            bits = select(bits, ushort4(first[i]), channels == ushort(indices[i]));
        // Refinement fills at most four slots. Only additional mandatory
        // outliers require the second group of original halves.
        if (header.w != 0xffffffffu) {
            const uchar4 extra = as_type<uchar4>(header.w);
            const ushort4 last = *((device const ushort4 *)(packed + 152u));
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i)
                bits = select(bits, ushort4(last[i]), channels == ushort(extra[i]));
        }
#endif
    }
    return as_type<half4>(bits);
}

// Diagnostic interface. One SIMD group per packed vector, with
// 32 consecutive half4 outputs per group.
kernel void DORY2_P8_UNPACK(device const uchar *packed [[buffer(0)]],
                            device const float *source_levels [[buffer(1)]],
                            device half4 *out [[buffer(2)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float levels[256];
    dory2_p8_stage_levels(source_levels, levels, lane);
    out[(size_t)group * 32u + lane] =
        dory2_p8_unpack_lane(packed + (size_t)group * DORY2_P8_HEAD_BYTES, levels, lane);
}

// Load one K/V pair in the format of its row. The hot cache begins at
// absolute row cold_rows and has the same half4 layout as GQA decode.
template<bool Packed>
static inline void dory2_p8_load_pair(device const uchar *cold,
                                      device const half4 *hot,
                                      threadgroup const float *levels, uint row,
                                      uint cold_rows, uint kv_head, uint lane,
                                      thread float4 &key, thread float4 &value) {
    if (Packed) {
        const device uchar *base = cold + (size_t)row * DORY2_P8_ROW_BYTES + kv_head * DORY2_P8_HEAD_BYTES;
        key = float4(dory2_p8_unpack_lane(base, levels, lane));
        value = float4(dory2_p8_unpack_lane(base + DORY2_P8_V_OFFSET, levels, lane));
    } else {
        const size_t base = (size_t)(row - cold_rows) * 512u + kv_head * 32u + lane;
        key = float4(hot[base]);
        value = float4(hot[base + 256u]);
    }
}

// Consume each decoded pair immediately. Looking ahead four keys, as in
// dense GQA, keeps four sets of values and scores live during unpacking.
// Packed and hot spans share the same running softmax state.
template<bool Packed>
static inline void dory2_p8_attention_span(float4 query0, float4 query1, float4 query2,
                                           device const uchar *cold, device const half4 *hot,
                                           threadgroup const float *levels, uint cold_rows,
                                           uint kv_head, uint lane, uint begin, uint end,
                                           thread Dory2GqaAttentionState &state) {
    for (uint t = begin; t < end; ++t) {
        float4 key, value;
        dory2_p8_load_pair<Packed>(cold, hot, levels, t, cold_rows,
                                   kv_head, lane, key, value);
        const float score0 = simd_sum(dot(query0, key)) * 0.08838834764831845f;
        const float score1 = simd_sum(dot(query1, key)) * 0.08838834764831845f;
        const float score2 = simd_sum(dot(query2, key)) * 0.08838834764831845f;
        dory2_attention_step(score0, value, state.head0.peak, state.head0.denom, state.head0.acc);
        dory2_attention_step(score1, value, state.head1.peak, state.head1.denom, state.head1.acc);
        dory2_attention_step(score2, value, state.head2.peak, state.head2.denom, state.head2.acc);
    }
}

// Same 16-part, 256-key-block layout as dory2_attention_gqa_split. The
// existing dory2_attention_gqa_fold and dory2_attention_merge consume it.
kernel void DORY2_P8_SPLIT(device const float4 *q [[buffer(0)]],
                                      device const half4 *hot [[buffer(1)]],
                                      device float4 *partials [[buffer(2)]],
                                      constant uint &pos [[buffer(3)]],
                                      device const uchar *cold [[buffer(4)]],
                                      device const float *source_levels [[buffer(5)]],
                                      constant uint &cold_rows [[buffer(6)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint kv_head = group.x, part = group.y, block = group.z;
    const uint count = pos + 1u;
    const uint begin = count * part / dory2_attention_parts + block * 256u;
    const uint end = min(begin + 256u, count * (part + 1u) / dory2_attention_parts);
    if (begin >= end) return;
    threadgroup float levels[256];
    const uint h = kv_head * 3u;
    const uint qbase = h * 32u + lane;
    const float4 query0 = q[qbase], query1 = q[qbase + 32u], query2 = q[qbase + 64u];
    Dory2GqaAttentionState state = {
        {float4(0.0f), -INFINITY, 0.0f},
        {float4(0.0f), -INFINITY, 0.0f},
        {float4(0.0f), -INFINITY, 0.0f}
    };
    const uint cold_end = min(end, cold_rows);
    if (begin < cold_end) {
        dory2_p8_stage_levels(source_levels, levels, lane);
        dory2_p8_attention_span<true>(query0, query1, query2, cold, hot, levels,
                                     cold_rows, kv_head, lane, begin, cold_end, state);
    }
    const uint hot_begin = max(begin, cold_rows);
    if (hot_begin < end)
        dory2_p8_attention_span<false>(query0, query1, query2, cold, hot, levels,
                                      cold_rows, kv_head, lane, hot_begin, end, state);
    const uint offset0 = ((block * 24u + h) * dory2_attention_parts + part) * dory2_attention_part_stride;
    const uint offset1 = offset0 + dory2_attention_parts * dory2_attention_part_stride;
    const uint offset2 = offset1 + dory2_attention_parts * dory2_attention_part_stride;
    partials[offset0 + lane] = state.head0.acc;
    partials[offset1 + lane] = state.head1.acc;
    partials[offset2 + lane] = state.head2.acc;
    if (lane == 0u) {
        partials[offset0 + 32u] = float4(state.head0.peak, state.head0.denom, 0.0f, 0.0f);
        partials[offset1 + 32u] = float4(state.head1.peak, state.head1.denom, 0.0f, 0.0f);
        partials[offset2 + 32u] = float4(state.head2.peak, state.head2.denom, 0.0f, 0.0f);
    }
}

#undef DORY2_P8_HEAD_BYTES
#undef DORY2_P8_ROW_BYTES
#undef DORY2_P8_V_OFFSET
#undef DORY2_P8_UNPACK
#undef DORY2_P8_SPLIT
