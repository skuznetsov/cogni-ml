// Concatenate after decoder.metal and attention_gqa.metal.
// Cold KV is stored in 64-row pages, with one 13,824-byte packed head per
// KV head. Each token record contains a 6-bit K vector, a 6-bit V vector,
// and four-group affine parameters for V.
#define DORY2_K6_PAGE_BYTES 13824u
#define DORY2_K6_PAGE_HEADS 8u
#define DORY2_K6_PAGE_ROWS 64u
#define DORY2_K6_HEADER_BYTES 512u
#define DORY2_K6_RECORD_BYTES 208u
#define DORY2_K6_V_CODES_OFFSET 96u
#define DORY2_K6_V_MIN_OFFSET 192u
#define DORY2_K6_V_SCALE_OFFSET 200u
#define DORY2_K6_SCORE_SCALE 0.08838834764831845f

struct Dory2K6State {
    float4 acc0, acc1, acc2;
    float3 peak, denom;
};

// Each SIMD lane owns four adjacent channels. The first 64 bytes of a code
// segment hold one little-endian 16-bit low-nibble word per lane; the final
// 32 bytes hold the corresponding two high bits per channel.
static inline uint4 dory2_k6_decode_codes(device const uchar *packed, uint lane) {
    const uint low = uint(((device const ushort *)packed)[lane]);
    const uint high = uint(packed[64u + lane]);
    const uint4 lo = uint4(low & 15u, (low >> 4u) & 15u,
                           (low >> 8u) & 15u, (low >> 12u) & 15u);
    const uint4 hi = uint4(high & 3u, (high >> 2u) & 3u,
                           (high >> 4u) & 3u, (high >> 6u) & 3u);
    return lo | (hi << 4u);
}

static inline float3 dory2_k6_scores(float4 q0_scale, float4 q1_scale,
                                      float4 q2_scale, float3 bias,
                                      device const uchar *packed, uint lane) {
    const float4 codes = float4(dory2_k6_decode_codes(packed, lane));
    const float3 dot_codes = simd_sum(float3(dot(q0_scale, codes),
                                              dot(q1_scale, codes),
                                              dot(q2_scale, codes)));
    return dot_codes * DORY2_K6_SCORE_SCALE + bias;
}

// V uses four independent affine groups of 32 channels. Match the packer by
// rounding each reconstructed value to binary16 before attention accumulation.
static inline float4 dory2_k6_decode_v(device const uchar *record, uint lane) {
    #pragma METAL fp contract(off)
    const uint4 codes = dory2_k6_decode_codes(record + DORY2_K6_V_CODES_OFFSET, lane);
    const uint group = lane >> 3u;
    const device half *minimums = (device const half *)(record + DORY2_K6_V_MIN_OFFSET);
    const device half *scales = (device const half *)(record + DORY2_K6_V_SCALE_OFFSET);
    const float minimum = float(minimums[group]);
    const float scale = float(scales[group]);
    const half4 rounded = half4(float(minimum) + float(scale) * float4(codes));
    return float4(rounded);
}

static inline float dory2_k6_delta(float3 peak, float3 scores, uint lane) {
    const float3 delta = -abs(peak - scores);
    const uint head = lane & 3u;
    return head == 0u ? delta.x : (head == 1u ? delta.y : delta.z);
}

static inline float3 dory2_k6_factors(float factor, uint base) {
    return float3(simd_broadcast(factor, base), simd_broadcast(factor, base + 1u),
                  simd_broadcast(factor, base + 2u));
}

static inline void dory2_k6_step(float3 scores, float4 value, uint lane,
                                  thread Dory2K6State &state) {
    const float3 factors = dory2_k6_factors(
        precise::exp(dory2_k6_delta(state.peak, scores, lane)), 0u);
    const bool3 rises = scores > state.peak;
    const float3 keep = select(float3(1.0f), factors, rises);
    const float3 add = select(factors, float3(1.0f), rises);
    state.peak = max(state.peak, scores);
    state.denom = state.denom * keep + add;
    state.acc0 = state.acc0 * keep.x + value * add.x;
    state.acc1 = state.acc1 * keep.y + value * add.y;
    state.acc2 = state.acc2 * keep.z + value * add.z;
}

// One SIMD32 per KV head, partition and 256-key block. The output layout is
// consumed directly by dory2_attention_fold and dory2_attention_merge.
kernel void dory2_attention_k6_split(device const float4 *q [[buffer(0)]],
                                     device const half4 *hot [[buffer(1)]],
                                     device float4 *partials [[buffer(2)]],
                                     constant uint &pos [[buffer(3)]],
                                     device const uchar *cold [[buffer(4)]],
                                     constant uint &cold_rows [[buffer(5)]],
                                     uint3 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint kv_head = group.x, part = group.y, block = group.z;
    const uint count = pos + 1u;
    const uint begin = count * part / dory2_attention_parts + block * 256u;
    const uint end = min(begin + 256u, count * (part + 1u) / dory2_attention_parts);
    if (begin >= end) return;

    const uint h = kv_head * 3u;
    const uint qbase = h * 32u + lane;
    const float4 query0 = q[qbase];
    const float4 query1 = q[qbase + 32u];
    const float4 query2 = q[qbase + 64u];
    Dory2K6State state = {float4(0.0f), float4(0.0f), float4(0.0f),
                          float3(-INFINITY), float3(0.0f)};

    const uint cold_end = min(end, cold_rows);
    uint t = begin;
    while (t < cold_end) {
        const uint page_index = t / DORY2_K6_PAGE_ROWS;
        const uint page_end = min(cold_end, (page_index + 1u) * DORY2_K6_PAGE_ROWS);
        const size_t page_offset = (size_t)page_index *
                                   (DORY2_K6_PAGE_HEADS * DORY2_K6_PAGE_BYTES) +
                                   (size_t)kv_head * DORY2_K6_PAGE_BYTES;
        const device uchar *page = cold + page_offset;
        const device half4 *k_minima = (device const half4 *)page;
        const device half4 *k_scales = (device const half4 *)(page + 256u);
        const float4 minimum = float4(k_minima[lane]);
        const float4 scale = float4(k_scales[lane]);
        const float4 q0_scale = query0 * scale;
        const float4 q1_scale = query1 * scale;
        const float4 q2_scale = query2 * scale;
        const float3 bias = simd_sum(float3(dot(query0, minimum),
                                            dot(query1, minimum),
                                            dot(query2, minimum))) *
                            DORY2_K6_SCORE_SCALE;

        for (; t < page_end; ++t) {
            const uint in_page = t & (DORY2_K6_PAGE_ROWS - 1u);
            const device uchar *record = page + DORY2_K6_HEADER_BYTES +
                                         in_page * DORY2_K6_RECORD_BYTES;
            const float3 scores = dory2_k6_scores(q0_scale, q1_scale, q2_scale,
                                                   bias, record, lane);
            const float4 value = dory2_k6_decode_v(record, lane);
            dory2_k6_step(scores, value, lane, state);
        }
    }

    // The FP16 hot suffix follows the cold prefix in absolute token order.
    for (uint hot_t = max(begin, cold_rows); hot_t < end; ++hot_t) {
        const size_t base = (size_t)(hot_t - cold_rows) * 512u + kv_head * 32u + lane;
        const float4 key = float4(hot[base]);
        const float4 value = float4(hot[base + 256u]);
        const float3 scores = simd_sum(float3(dot(query0, key), dot(query1, key),
                                               dot(query2, key))) *
                              DORY2_K6_SCORE_SCALE;
        dory2_k6_step(scores, value, lane, state);
    }

    const uint offset0 = ((block * 24u + h) * dory2_attention_parts + part) *
                         dory2_attention_part_stride;
    const uint offset1 = offset0 + dory2_attention_parts * dory2_attention_part_stride;
    const uint offset2 = offset1 + dory2_attention_parts * dory2_attention_part_stride;
    partials[offset0 + lane] = state.acc0;
    partials[offset1 + lane] = state.acc1;
    partials[offset2 + lane] = state.acc2;
    if (lane < 3u) {
        const uint stats = offset0 + lane * dory2_attention_parts *
                           dory2_attention_part_stride + 32u;
        partials[stats] = float4(state.peak[lane], state.denom[lane], 0.0f, 0.0f);
    }
}

#undef DORY2_K6_PAGE_BYTES
#undef DORY2_K6_PAGE_HEADS
#undef DORY2_K6_PAGE_ROWS
#undef DORY2_K6_HEADER_BYTES
#undef DORY2_K6_RECORD_BYTES
#undef DORY2_K6_V_CODES_OFFSET
#undef DORY2_K6_V_MIN_OFFSET
#undef DORY2_K6_V_SCALE_OFFSET
#undef DORY2_K6_SCORE_SCALE
