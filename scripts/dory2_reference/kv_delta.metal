// Append after Ops::P8_SINGLE_SOURCE. This file consumes the experimental
// DVV2 value stream described by kv_delta's host packer. A page contains up to
// 64 vector records; descriptors are indexed in logical vector order while
// records are grouped by encoding and addressed relative to a 16-byte page.

static inline uint dory2_delta_load_u16(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8u);
}

static inline uint dory2_delta_load_u32(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

static inline uint dory2_delta_vector_count(device const uchar *blob) {
    // The blob base is buffer-aligned; the fixed header is four-byte aligned.
    return ((device const uint *)blob)[1];
}

static inline bool dory2_delta_header_matches(device const uchar *blob, uint expected_vectors) {
    return blob[0] == 0x44u && blob[1] == 0x56u &&
           blob[2] == 0x56u && blob[3] == 0x32u &&
           dory2_delta_load_u32(blob + 4u) == expected_vectors &&
           dory2_delta_load_u32(blob + 8u) == 64u &&
           dory2_delta_load_u32(blob + 12u) == 0u;
}

// Descriptor: high four bits are P4 patch count (0..8), exact FP16 (14), or
// compact P8 (15); low twelve bits are a record offset in four-byte words.
static inline uint2 dory2_delta_record(device const uchar *blob, uint vector, uint vector_count) {
    const uint pages = (vector_count + 63u) / 64u;
    device const uint *page_table = (device const uint *)(blob + 16u);
    device const ushort *descriptors = (device const ushort *)(page_table + pages);
    const uint descriptor = uint(descriptors[vector]);
    return uint2(page_table[vector / 64u] + (descriptor & 0x0fffu) * 4u, descriptor >> 12u);
}

// A delta row and an independent P8 row both need one P8 code word.
// Exact rows ignore the speculative donor word. The donor covers every row.
static inline device const uchar *dory2_delta_source(device const uchar *donor,
                                                     device const uchar *blob, uint2 location) {
    return location.y == 15u ? blob + location.x : donor;
}

static inline half4 dory2_delta_value(device const uchar *source, uint word,
                                      device const uchar *blob,
                                      uint2 location,
                                      threadgroup const float *p8_levels,
                                      device const float *p4_levels,
                                      uint lane) {
    const uint tag = location.y;
    device const uchar *record = blob + location.x;
    if (tag == 14u) {
        device const ushort4 *vectors = (device const ushort4 *)record;
        return as_type<half4>(vectors[lane]);
    }
    const half4 base = dory2_p8_unpack_lane(source, word, p8_levels, lane);
    if (tag == 15u) return base;
    if (tag <= 8u) {
        // Match the CPU order: FP32 multiply, add mean, add the FP16-rounded
        // donor in FP32, then round the result to FP16. Keep the operations
        // separate so the compiler cannot contract the residual expression.
        #pragma METAL fp contract(off)
        // Every delta record starts on a word boundary.
        const float mean = ((device const float *)record)[0];
        const float sigma = ((device const float *)record)[1];
        const uint c0 = lane * 4u;
        const uint packed = ((device const ushort *)(record + 8u))[lane];
        const float4 codes = float4(p4_levels[packed & 15u],
                                    p4_levels[(packed >> 4u) & 15u],
                                    p4_levels[(packed >> 8u) & 15u],
                                    p4_levels[packed >> 12u]);
        const float4 scaled = sigma * codes;
        const float4 residual = mean + scaled;
        const float4 corrected = float4(base) + residual;
        ushort4 result_bits = as_type<ushort4>(half4(corrected));
        const ushort4 channels = ushort4(ushort(c0), ushort(c0 + 1u),
                                         ushort(c0 + 2u), ushort(c0 + 3u));
        for (uint patch = 0u; patch < tag; ++patch) {
            const size_t patch_offset = 72u + size_t(patch) * 3u;
            const uint channel = uint(record[patch_offset]);
            const ushort bits = ushort(dory2_delta_load_u16(record + patch_offset + 1u));
            result_bits = select(result_bits, ushort4(bits), channels == ushort(channel));
        }
        return as_type<half4>(result_bits);
    }
    return half4(0.0f);
}

// Diagnostic entry point: one SIMD32 group reconstructs one vector into 128
// FP16 channels represented as 32 half4 values.
kernel void dory2_delta_v_unpack(device const uchar *donor [[buffer(0)]],
                                 device const uchar *blob [[buffer(1)]],
                                 device const float *source_p8_levels [[buffer(2)]],
                                 device const float *p4_levels [[buffer(3)]],
                                 device half4 *out [[buffer(4)]],
                                 uint vector [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint vector_count = dory2_delta_vector_count(blob);
    if (vector >= vector_count || !dory2_delta_header_matches(blob, vector_count)) return;
    threadgroup float p8_levels[256];
    dory2_p8_stage_levels(source_p8_levels, p8_levels, lane);
    const uint2 location = dory2_delta_record(blob, vector, vector_count);
    device const uchar *source = dory2_delta_source(donor + size_t(vector) * 144u, blob, location);
    const half4 value = dory2_delta_value(source, dory2_p8_word(source, lane), blob,
                                          location, p8_levels, p4_levels, lane);
    out[size_t(vector) * 32u + lane] = value;
}

// Same KV-head / partition / 256-row schedule and partial layout as the
// compact SINGLE P8 kernel. Cold K and V are decoded sequentially; the hot
// FP16 suffix follows in absolute token order.
kernel void dory2_attention_delta_split(device const float4 *q [[buffer(0)]],
                                        device const half4 *hot [[buffer(1)]],
                                        device float4 *partials [[buffer(2)]],
                                        constant uint &pos [[buffer(3)]],
                                        device const uchar *cold_k [[buffer(4)]],
                                        device const float *source_p8_levels [[buffer(5)]],
                                        constant uint &cold_rows [[buffer(6)]],
                                        device const uchar *donor_v [[buffer(7)]],
                                        device const uchar *delta_v [[buffer(8)]],
                                        device const float *p4_levels [[buffer(9)]],
                                        uint3 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint kv_head = group.x, part = group.y, block = group.z;
    const uint count = pos + 1u;
    const uint begin = count * part / dory2_attention_parts + block * 256u;
    const uint end = min(begin + 256u, count * (part + 1u) / dory2_attention_parts);
    if (begin >= end) return;
    if (cold_rows > 0x1fffffffu ||
        !dory2_delta_header_matches(delta_v, cold_rows * 8u)) return;

    threadgroup float p8_levels[256];
    const uint h = kv_head * 3u;
    const uint qbase = h * 32u + lane;
    const float4 query0 = q[qbase], query1 = q[qbase + 32u], query2 = q[qbase + 64u];
    Dory2P8State state = {float4(0.0f), float4(0.0f), float4(0.0f), -INFINITY, 0.0f};

    const uint cold_end = min(end, cold_rows);
    if (begin < cold_end) {
        dory2_p8_stage_levels(source_p8_levels, p8_levels, lane);
        // Each lane resolves one logical record for the next 32 positions.
        // Broadcast those addresses in causal order, including short tails.
        for (uint base = begin; base < cold_end; base += 32u) {
            const uint n = min(cold_end - base, 32u);
            const uint row = base + min(lane, n - 1u);
            const uint2 address = dory2_delta_record(delta_v, row * 8u + kv_head, cold_rows * 8u);
            size_t offset = (size_t(base) * 8u + kv_head) * 144u;
            uint2 location = simd_broadcast_first(address);
            device const uchar *source = dory2_delta_source(donor_v + offset, delta_v, location);
            uint2 codes = uint2(dory2_p8_word(cold_k + offset, lane), dory2_p8_word(source, lane));
            for (uint i = 0; i < n; ++i) {
                const uint next_i = min(i + 1u, n - 1u);
                const uint2 next_location = simd_shuffle(address, ushort(next_i));
                const size_t next_offset = offset + (i < next_i ? 8u * 144u : 0u);
                device const uchar *next_source = dory2_delta_source(donor_v + next_offset, delta_v, next_location);
                const uint2 next = uint2(dory2_p8_word(cold_k + next_offset, lane),
                                         dory2_p8_word(next_source, lane));
                const float4 key = float4(dory2_p8_unpack_lane(cold_k + offset, codes.x, p8_levels, lane));
                const half4 value = dory2_delta_value(source, codes.y, delta_v, location, p8_levels, p4_levels, lane);
                dory2_p8_step(query0, query1, query2, key, float4(value), lane, state);
                offset = next_offset;
                location = next_location;
                source = next_source;
                codes = next;
            }
        }
    }

    for (uint t = max(begin, cold_rows); t < end; ++t) {
        const size_t base = size_t(t - cold_rows) * 512u + kv_head * 32u + lane;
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
