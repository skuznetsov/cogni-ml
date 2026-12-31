// Concatenate after attention_k6.metal. The directory at packed[0] has one
// uint per (64-row page, KV head): low bits select K4/K6/FP16 and the rest
// are the byte offset of that head-page from the packed allocation start.
#define DORY2_K6_PAGES_HEADS 8u
#define DORY2_K6_PAGES_ROWS 64u
#define DORY2_K6_PAGES_HEADER_BYTES 512u
#define DORY2_K6_PAGES_K4_RECORD_BYTES 144u
#define DORY2_K6_PAGES_K6_RECORD_BYTES 208u
#define DORY2_K6_PAGES_K4_V_CODES_OFFSET 64u
#define DORY2_K6_PAGES_K4_V_MIN_OFFSET 128u
#define DORY2_K6_PAGES_K4_V_SCALE_OFFSET 136u
#define DORY2_K6_PAGES_SCORE_SCALE 0.08838834764831845f

static inline uint4 dory2_k6_pages_k4_codes(device const uchar *packed, uint lane) {
    const uint word = uint(((device const ushort *)packed)[lane]);
    return uint4(word & 15u, (word >> 4u) & 15u,
                 (word >> 8u) & 15u, (word >> 12u) & 15u);
}

static inline float3 dory2_k6_pages_k4_scores(float4 q0_scale, float4 q1_scale,
                                               float4 q2_scale, float3 bias,
                                               device const uchar *packed, uint lane) {
    const float4 codes = float4(dory2_k6_pages_k4_codes(packed, lane));
    const float3 dot_codes = simd_sum(float3(dot(q0_scale, codes),
                                              dot(q1_scale, codes),
                                              dot(q2_scale, codes)));
    return dot_codes * DORY2_K6_PAGES_SCORE_SCALE + bias;
}

static inline float4 dory2_k6_pages_k4_value(device const uchar *record, uint lane) {
    #pragma METAL fp contract(off)
    const uint4 codes = dory2_k6_pages_k4_codes(record + DORY2_K6_PAGES_K4_V_CODES_OFFSET, lane);
    const uint group = lane >> 3u;
    const device half *minimums = (device const half *)(record + DORY2_K6_PAGES_K4_V_MIN_OFFSET);
    const device half *scales = (device const half *)(record + DORY2_K6_PAGES_K4_V_SCALE_OFFSET);
    const float minimum = float(minimums[group]);
    const float scale = float(scales[group]);
    const half4 rounded = half4(float(minimum) + scale * float4(codes));
    return float4(rounded);
}

// One SIMD group owns a KV head, split partition, and block. The directory
// format may vary independently for every head-page; each branch stays within
// that page so the partial final page and cold/hot seam need no special copy.
kernel void dory2_attention_k6_pages_split(
    device const float4 *q [[buffer(0)]],
    device const half4 *hot [[buffer(1)]],
    device float4 *partials [[buffer(2)]],
    constant uint &pos [[buffer(3)]],
    device const uchar *packed [[buffer(4)]],
    constant uint &cold_rows [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint kv_head = group.x;
    const uint part = group.y;
    const uint block = group.z;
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
    const device uint *directory = (device const uint *)packed;
    uint t = begin;
    while (t < cold_end) {
        const uint page_index = t / DORY2_K6_PAGES_ROWS;
        const uint page_end = min(cold_end, (page_index + 1u) * DORY2_K6_PAGES_ROWS);
        const uint entry = directory[page_index * DORY2_K6_PAGES_HEADS + kv_head];
        const uint format = entry & 3u;
        const device uchar *page = packed + (entry & ~3u);

        if (format == 0u) {
            // K4: the K header matches K6; each record stores one 16-bit
            // four-channel nibble word for K and one for V.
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
                                DORY2_K6_PAGES_SCORE_SCALE;
            for (; t < page_end; ++t) {
                const uint in_page = t & (DORY2_K6_PAGES_ROWS - 1u);
                const device uchar *record = page + DORY2_K6_PAGES_HEADER_BYTES +
                                             in_page * DORY2_K6_PAGES_K4_RECORD_BYTES;
                const float3 scores = dory2_k6_pages_k4_scores(q0_scale, q1_scale, q2_scale,
                                                                bias, record, lane);
                dory2_k6_step(scores, dory2_k6_pages_k4_value(record, lane), lane, state);
            }
        } else if (format == 1u) {
            // K6 bytes and math are identical to the fixed-page kernel.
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
                                DORY2_K6_PAGES_SCORE_SCALE;
            for (; t < page_end; ++t) {
                const uint in_page = t & (DORY2_K6_PAGES_ROWS - 1u);
                const device uchar *record = page + DORY2_K6_PAGES_HEADER_BYTES +
                                             in_page * DORY2_K6_PAGES_K6_RECORD_BYTES;
                const float3 scores = dory2_k6_scores(q0_scale, q1_scale, q2_scale,
                                                       bias, record, lane);
                dory2_k6_step(scores, dory2_k6_decode_v(record, lane), lane, state);
            }
        } else {
            // FP16 page: 128 K halves followed by 128 V halves per row.
            for (; t < page_end; ++t) {
                const uint in_page = t & (DORY2_K6_PAGES_ROWS - 1u);
                const device half4 *record = (device const half4 *)(page + in_page * 512u);
                const float4 key = float4(record[lane]);
                const float4 value = float4(record[32u + lane]);
                const float3 scores = simd_sum(float3(dot(query0, key), dot(query1, key),
                                                       dot(query2, key))) *
                                      DORY2_K6_PAGES_SCORE_SCALE;
                dory2_k6_step(scores, value, lane, state);
            }
        }
    }

    // Continue online softmax through the mutable FP16 suffix in token order.
    for (uint hot_t = max(begin, cold_rows); hot_t < end; ++hot_t) {
        const size_t base = (size_t)(hot_t - cold_rows) * 512u + kv_head * 32u + lane;
        const float4 key = float4(hot[base]);
        const float4 value = float4(hot[base + 256u]);
        const float3 scores = simd_sum(float3(dot(query0, key), dot(query1, key),
                                               dot(query2, key))) *
                              DORY2_K6_PAGES_SCORE_SCALE;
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

#undef DORY2_K6_PAGES_HEADS
#undef DORY2_K6_PAGES_ROWS
#undef DORY2_K6_PAGES_HEADER_BYTES
#undef DORY2_K6_PAGES_K4_RECORD_BYTES
#undef DORY2_K6_PAGES_K6_RECORD_BYTES
#undef DORY2_K6_PAGES_K4_V_CODES_OFFSET
#undef DORY2_K6_PAGES_K4_V_MIN_OFFSET
#undef DORY2_K6_PAGES_K4_V_SCALE_OFFSET
#undef DORY2_K6_PAGES_SCORE_SCALE
