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
#if defined(DORY2_P8_SINGLE)
#define DORY2_P8_SPLIT dory2_attention_p8_compact_single_split
#else
#define DORY2_P8_SPLIT dory2_attention_p8_compact_split
#endif
#else
#define DORY2_P8_HEAD_BYTES 160u
#define DORY2_P8_ROW_BYTES 2560u
#define DORY2_P8_V_OFFSET 1280u
#if defined(DORY2_P8_SPARSE) && DORY2_P8_SPARSE
#define DORY2_P8_UNPACK dory2_p8_sparse_unpack
#define DORY2_P8_SPLIT dory2_attention_p8_sparse_split
#else
#define DORY2_P8_UNPACK dory2_p8_unpack
#define DORY2_P8_SPLIT dory2_attention_p8_split
#endif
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

static inline half4 dory2_p8_unpack_lane(device const uchar *packed, uint word,
                                           threadgroup const float *levels, uint lane) {
    // The CPU reconstructs mean + round_f32(sigma * level), then rounds
    // the sum to binary16. Do not contract the multiply and add.
    #pragma METAL fp contract(off)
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

    // Padding indices are 255 and cannot match channels 0..127.
    const ushort4 channels = ushort4(lane * 4u) + ushort4(0, 1, 2, 3);
    const uchar4 indices = as_type<uchar4>(header.z);
#if defined(DORY2_P8_COMPACT) && DORY2_P8_COMPACT
    if (header.z != 0xffffffffu) {
        // A shifted high byte always ends in zero. The sentinel marks
        // uncorrected channels even if the original half was signed zero.
        const ushort4 low = ushort4(as_type<uchar4>(word));
        const ushort4 high = ushort4(as_type<uchar4>(header.w)) << 8u;
        ushort4 chosen = ushort4(0xffffu);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i)
            chosen = select(chosen, ushort4(high[i]), channels == ushort(indices[i]));
        bits = select(bits, chosen | low, chosen != ushort4(0xffffu));
    }
#else
    // Without refinement most heads can skip the whole payload.
#if defined(DORY2_P8_SPARSE) && DORY2_P8_SPARSE
    if (header.z == 0xffffffffu) return as_type<half4>(bits);
#endif
    // Load all eight original halves together, independently of the
    // indices. The 16-byte payload ends exactly at the wide head boundary.
    const uint4 payload = *((device const uint4 *)(packed + 144u));
    const ushort4 first = as_type<ushort4>(payload.xy);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i)
        bits = select(bits, ushort4(first[i]), channels == ushort(indices[i]));
    // Refinement fills at most four slots. Only additional mandatory
    // outliers require the second group of original halves.
    if (header.w != 0xffffffffu) {
        const uchar4 extra = as_type<uchar4>(header.w);
        const ushort4 last = as_type<ushort4>(payload.zw);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i)
            bits = select(bits, ushort4(last[i]), channels == ushort(extra[i]));
    }
#endif
    return as_type<half4>(bits);
}

// One lane needs just four code bytes per vector. Leave the aligned
// moments and exception headers at the point of use.
static inline uint dory2_p8_word(device const uchar *head, uint lane) {
    return ((device const uint *)head)[lane];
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
    const device uchar *src = packed + (size_t)group * DORY2_P8_HEAD_BYTES;
    out[(size_t)group * 32u + lane] =
        dory2_p8_unpack_lane(src, dory2_p8_word(src, lane), levels, lane);
}

#if defined(DORY2_P8_SINGLE)
// The three SIMD sums are uniform. Lanes 0, 1 and 2 each track one
// head's scalar softmax state, so one precise exp call serves
// all three heads. Every lane still owns four channels of each numerator.
struct Dory2P8State {
    float4 acc0, acc1, acc2;
    float peak, denom;
};

static inline void dory2_p8_step(float4 query0, float4 query1, float4 query2,
                                  float4 key, float4 value, uint lane,
                                  thread Dory2P8State &state) {
    const float score0 = simd_sum(dot(query0, key)) * 0.08838834764831845f;
    const float score1 = simd_sum(dot(query1, key)) * 0.08838834764831845f;
    const float score2 = simd_sum(dot(query2, key)) * 0.08838834764831845f;
    // The remaining lanes duplicate head 2 and never publish their stats.
    // Keep the broadcasts converged and preserve dory2_attention_step order.
    const float score = lane == 0u ? score0 : (lane == 1u ? score1 : score2);
    const bool rises = score > state.peak;
    const float factor = precise::exp(-abs(state.peak - score));
    const float keep = rises ? factor : 1.0f;
    const float add = rises ? 1.0f : factor;
    const float2 weights = float2(keep, add);
    const float2 w0 = simd_broadcast(weights, 0u);
    const float2 w1 = simd_broadcast(weights, 1u);
    const float2 w2 = simd_broadcast(weights, 2u);
    state.denom = state.denom * keep + add;
    state.peak = max(state.peak, score);
    state.acc0 = state.acc0 * w0.x + value * w0.y;
    state.acc1 = state.acc1 * w1.x + value * w1.y;
    state.acc2 = state.acc2 * w2.x + value * w2.y;
}
#else
// The three query heads share K/V. Keep all three uniform softmax
// statistics in each lane, alongside four value channels per head.
struct Dory2P8State {
    float4 acc0, acc1, acc2;
    float3 peak, denom;
};

static inline float3 dory2_p8_scores(float4 q0, float4 q1, float4 q2, float4 key) {
    return simd_sum(float3(dot(q0, key), dot(q1, key), dot(q2, key))) * 0.08838834764831845f;
}

// Lane 4 * position + head supplies the factor for one (key, query)
// pair. Each quartet's fourth lane and lanes 12..31 never publish it.
static inline float dory2_p8_delta(float3 peak, float3 scores, uint lane) {
    const float3 delta = -abs(peak - scores);
    const uint head = lane & 3u;
    return head == 0u ? delta.x : (head == 1u ? delta.y : delta.z);
}

static inline float3 dory2_p8_factors(float factor, uint base) {
    return float3(simd_broadcast(factor, base), simd_broadcast(factor, base + 1u),
                  simd_broadcast(factor, base + 2u));
}

// Without a new peak the running sums need no rescaling. Round the
// value product before adding it, as in the full FP32 update below.
static inline void dory2_p8_add(float factor, uint base, float4 value, thread Dory2P8State &state) {
    #pragma METAL fp contract(off)
    const float3 add = dory2_p8_factors(factor, base);
    state.denom += add;
    state.acc0 += value * add.x;
    state.acc1 += value * add.y;
    state.acc2 += value * add.z;
}

static inline void dory2_p8_apply(float3 scores, float factor, uint base, float4 value,
                                   thread Dory2P8State &state) {
    const float3 factors = dory2_p8_factors(factor, base);
    const bool3 rises = scores > state.peak;
    const float3 keep = select(float3(1.0f), factors, rises);
    const float3 add = select(factors, float3(1.0f), rises);
    state.peak = max(state.peak, scores);
    state.denom = state.denom * keep + add;
    state.acc0 = state.acc0 * keep.x + value * add.x;
    state.acc1 = state.acc1 * keep.y + value * add.y;
    state.acc2 = state.acc2 * keep.z + value * add.z;
}

static inline void dory2_p8_step(float4 q0, float4 q1, float4 q2, float4 key, float4 value,
                                  uint lane, thread Dory2P8State &state) {
    const float3 scores = dory2_p8_scores(q0, q1, q2, key);
    const float factor = precise::exp(dory2_p8_delta(state.peak, scores, lane));
    dory2_p8_apply(scores, factor, 0u, value, state);
}
#endif

static inline uint2 dory2_p8_codes(device const uchar *row, uint lane) {
    return uint2(dory2_p8_word(row, lane), dory2_p8_word(row + DORY2_P8_V_OFFSET, lane));
}

static inline void dory2_p8_consume(float4 query0, float4 query1, float4 query2,
                                     device const uchar *row, uint2 codes,
                                     threadgroup const float *levels, uint lane,
                                     thread Dory2P8State &state) {
    const float4 key = float4(dory2_p8_unpack_lane(row, codes.x, levels, lane));
    const float4 value = float4(dory2_p8_unpack_lane(row + DORY2_P8_V_OFFSET, codes.y, levels, lane));
    dory2_p8_step(query0, query1, query2, key, value, lane, state);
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
    Dory2P8State state = {
#if defined(DORY2_P8_SINGLE)
        float4(0.0f), float4(0.0f), float4(0.0f), -INFINITY, 0.0f
#else
        float4(0.0f), float4(0.0f), float4(0.0f), float3(-INFINITY), float3(0.0f)
#endif
    };
    const uint cold_end = min(end, cold_rows);
    if (begin < cold_end) {
        dory2_p8_stage_levels(source_levels, levels, lane);
#if defined(DORY2_P8_SINGLE)
        // Keep a single copy of the softmax loop. On the last iteration
        // point the lookahead at the current row, even for a one-row span.
        const device uchar *row = cold + (size_t)begin * DORY2_P8_ROW_BYTES + kv_head * DORY2_P8_HEAD_BYTES;
        uint2 codes = dory2_p8_codes(row, lane);
        for (uint t = begin; t < cold_end; ++t) {
            const uint advance = t + 1u < cold_end ? DORY2_P8_ROW_BYTES : 0u;
            const uint2 next = dory2_p8_codes(row + advance, lane);
            dory2_p8_consume(query0, query1, query2, row, codes, levels, lane, state);
            codes = next;
            row += advance;
        }
#else
        const device uchar *first = cold + (size_t)begin * DORY2_P8_ROW_BYTES + kv_head * DORY2_P8_HEAD_BYTES;
        // Read the next triple while decoding this one. At the end, reuse
        // the current addresses. A one- or two-row prefix never overreads.
        uint t = begin;
        const uint last = cold_end - begin - 1u;
        uint2 c0 = dory2_p8_codes(first, lane);
        uint2 c1 = dory2_p8_codes(first + min(1u, last) * DORY2_P8_ROW_BYTES, lane);
        uint2 c2 = dory2_p8_codes(first + min(2u, last) * DORY2_P8_ROW_BYTES, lane);
        for (; t + 3u <= cold_end; t += 3u) {
            const device uchar *row = first + (t - begin) * DORY2_P8_ROW_BYTES;
            const device uchar *r1 = row + DORY2_P8_ROW_BYTES;
            const device uchar *r2 = r1 + DORY2_P8_ROW_BYTES;

            const float4 k0 = float4(dory2_p8_unpack_lane(row, c0.x, levels, lane));
            const float4 k1 = float4(dory2_p8_unpack_lane(r1, c1.x, levels, lane));
            const float4 k2 = float4(dory2_p8_unpack_lane(r2, c2.x, levels, lane));
            const float3 s0 = dory2_p8_scores(query0, query1, query2, k0);
            const float3 s1 = dory2_p8_scores(query0, query1, query2, k1);
            const float3 s2 = dory2_p8_scores(query0, query1, query2, k2);
            // Start reading the next triple after scoring K, before decoding V.
            const uint jump = t + 6u <= cold_end ? 3u * DORY2_P8_ROW_BYTES : 0u;
            const uint2 next0 = dory2_p8_codes(row + jump, lane);
            const uint2 next1 = dory2_p8_codes(r1 + jump, lane);
            const uint2 next2 = dory2_p8_codes(r2 + jump, lane);
            const float4 v0 = float4(dory2_p8_unpack_lane(row + DORY2_P8_V_OFFSET, c0.y, levels, lane));
            const float4 v1 = float4(dory2_p8_unpack_lane(r1 + DORY2_P8_V_OFFSET, c1.y, levels, lane));
            const float4 v2 = float4(dory2_p8_unpack_lane(r2 + DORY2_P8_V_OFFSET, c2.y, levels, lane));
            // All lanes see the same nine scores. Only skip rescaling
            // when all three queries keep their peak for the whole triple.
            if (all(max(max(s0, s1), s2) < state.peak)) {
                const float3 scores = lane >= 8u ? s2 : (lane >= 4u ? s1 : s0);
                const float factor = precise::exp(dory2_p8_delta(state.peak, scores, lane));
                dory2_p8_add(factor, 0u, v0, state);
                dory2_p8_add(factor, 4u, v1, state);
                dory2_p8_add(factor, 8u, v2, state);
            } else {
                // Each position must see every preceding maximum. Share one
                // SIMD exp across nine factors, then accumulate in key order.
                const float d0 = dory2_p8_delta(state.peak, s0, lane);
                const float d1 = dory2_p8_delta(max(state.peak, s0), s1, lane);
                const float d2 = dory2_p8_delta(max(max(state.peak, s0), s1), s2, lane);
                const float factor = precise::exp(lane >= 8u ? d2 : (lane >= 4u ? d1 : d0));
                dory2_p8_apply(s0, factor, 0u, v0, state);
                dory2_p8_apply(s1, factor, 4u, v1, state);
                dory2_p8_apply(s2, factor, 8u, v2, state);
            }
            c0 = next0;
            c1 = next1;
            c2 = next2;
        }
        for (; t < cold_end; ++t) {
            const device uchar *row = first + (t - begin) * DORY2_P8_ROW_BYTES;
            dory2_p8_consume(query0, query1, query2, row, dory2_p8_codes(row, lane), levels, lane, state);
        }
#endif
    }
    // The hot suffix begins at absolute row cold_rows and continues
    // the same three running softmaxes in ascending position order.
    for (uint t = max(begin, cold_rows); t < end; ++t) {
        const size_t base = (size_t)(t - cold_rows) * 512u + kv_head * 32u + lane;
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
#if defined(DORY2_P8_SINGLE)
        partials[stats] = float4(state.peak, state.denom, 0.0f, 0.0f);
#else
        partials[stats] = float4(state.peak[lane], state.denom[lane], 0.0f, 0.0f);
#endif
    }
}

#undef DORY2_P8_HEAD_BYTES
#undef DORY2_P8_ROW_BYTES
#undef DORY2_P8_V_OFFSET
#undef DORY2_P8_UNPACK
#undef DORY2_P8_SPLIT
