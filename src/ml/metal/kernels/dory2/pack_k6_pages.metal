#include <metal_stdlib>
using namespace metal;

// Packs dense FP16 KV rows into 64-row, per-head pages. The uint map at the
// start of the destination stores (byte offset | mode tag): 0=K4, 1=K6, 2=FP16.
#define DORY2_K6P_HEADS 8u
#define DORY2_K6P_PAGE_ROWS 64u
#define DORY2_K6P_K4_PAGE_BYTES 9728u
#define DORY2_K6P_K6_PAGE_BYTES 13824u
#define DORY2_K6P_FP16_PAGE_BYTES 32768u
#define DORY2_K6P_K4_HEADER_BYTES 512u
#define DORY2_K6P_K6_HEADER_BYTES 512u
#define DORY2_K6P_K4_RECORD_BYTES 144u
#define DORY2_K6P_K6_RECORD_BYTES 208u

static inline float4 dory2_k6p_finite4(half4 raw, device atomic_uint *status) {
    float4 values = float4(raw);
    for (uint i = 0u; i < 4u; ++i) {
        if (!isfinite(values[i])) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            values[i] = 0.0f;
        }
    }
    return values;
}

// Keep the K6 path byte-for-byte equivalent to pack_k6.metal.
static inline half dory2_k6p_scale6(float minimum, float maximum,
                                     device atomic_uint *status) {
    const float raw = (maximum - minimum) / 63.0f;
    if (!isfinite(raw) || raw < 0.0f) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return half(0.0f);
    }
    const half encoded = half(raw);
    if (!isfinite(float(encoded))) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return half(0.0f);
    }
    return encoded;
}

static inline half dory2_k6p_scale4(float minimum, float maximum,
                                     device atomic_uint *status) {
    const float raw = (maximum - minimum) / 15.0f;
    if (!isfinite(raw) || raw < 0.0f) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return half(0.0f);
    }
    const half encoded = half(raw);
    if (!isfinite(float(encoded))) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return half(0.0f);
    }
    return encoded;
}

static inline uint dory2_k6p_code6(float value, float minimum, float scale,
                                    device atomic_uint *status) {
    if (scale == 0.0f) return 0u;
    const float rounded = rint((value - minimum) / scale);
    if (!isfinite(rounded)) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return 0u;
    }
    return uint(clamp(rounded, 0.0f, 63.0f));
}

static inline uint dory2_k6p_code4(float value, float minimum, float scale,
                                    device atomic_uint *status) {
    if (scale == 0.0f) return 0u;
    const float rounded = rint((value - minimum) / scale);
    if (!isfinite(rounded)) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return 0u;
    }
    return uint(clamp(rounded, 0.0f, 15.0f));
}

kernel void dory2_pack_k6_pages(device const half *source [[buffer(0)]],
                                device uchar *packed [[buffer(1)]],
                                device atomic_uint *status [[buffer(2)]],
                                constant uint &rows [[buffer(3)]],
                                uint3 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const uint page_index = group.x;
    const uint head = group.y;
    const uint first_row = page_index * DORY2_K6P_PAGE_ROWS;
    const uint valid_rows = min(DORY2_K6P_PAGE_ROWS, rows - first_row);
    const uint map_index = page_index * DORY2_K6P_HEADS + head;
    const uint map_entry = ((device const uint *)packed)[map_index];
    const uint mode = map_entry & 3u;
    device uchar *page = packed + (map_entry & ~3u);

    // The raw page is a useful high precision option and needs no extrema.
    if (mode == 2u) {
        for (uint offset = 0u; offset < valid_rows; ++offset) {
            const size_t row_base = size_t(first_row + offset) * 2048u + size_t(head) * 128u;
            const half4 raw_key = *((device const half4 *)(source + row_base + size_t(lane) * 4u));
            const half4 raw_value = *((device const half4 *)(source + row_base + 1024u + size_t(lane) * 4u));
            dory2_k6p_finite4(raw_key, status);
            dory2_k6p_finite4(raw_value, status);
            device half4 *row = (device half4 *)(page + size_t(offset) * 512u);
            row[lane] = raw_key;
            row[32u + lane] = raw_value;
        }
        return;
    }

    const bool four_bit = mode == 0u;
    const uint max_code = four_bit ? 15u : 63u;
    const uint record_bytes = four_bit ? DORY2_K6P_K4_RECORD_BYTES : DORY2_K6P_K6_RECORD_BYTES;
    const uint header_bytes = four_bit ? DORY2_K6P_K4_HEADER_BYTES : DORY2_K6P_K6_HEADER_BYTES;

    // A lane owns four adjacent channels. K extrema span valid rows in this
    // page, independently for each channel.
    float4 k_minimum = float4(INFINITY);
    float4 k_maximum = float4(-INFINITY);
    for (uint offset = 0u; offset < valid_rows; ++offset) {
        const size_t row_base = size_t(first_row + offset) * 2048u + size_t(head) * 128u;
        const half4 raw = *((device const half4 *)(source + row_base + size_t(lane) * 4u));
        const float4 values = dory2_k6p_finite4(raw, status);
        k_minimum = min(k_minimum, values);
        k_maximum = max(k_maximum, values);
    }

    half4 k_scale_half;
    for (uint i = 0u; i < 4u; ++i) {
        k_scale_half[i] = four_bit ? dory2_k6p_scale4(k_minimum[i], k_maximum[i], status)
                                   : dory2_k6p_scale6(k_minimum[i], k_maximum[i], status);
    }
    const float4 k_scale = float4(k_scale_half);
    ((device half4 *)page)[lane] = half4(k_minimum);
    ((device half4 *)(page + 256u))[lane] = k_scale_half;

    for (uint offset = 0u; offset < valid_rows; ++offset) {
        const uint row = first_row + offset;
        const size_t row_base = size_t(row) * 2048u + size_t(head) * 128u;
        const half4 raw_key = *((device const half4 *)(source + row_base + size_t(lane) * 4u));
        const half4 raw_value = *((device const half4 *)(source + row_base + 1024u + size_t(lane) * 4u));
        const float4 key = dory2_k6p_finite4(raw_key, status);
        const float4 value = dory2_k6p_finite4(raw_value, status);

        // Four V groups, each covering eight lanes / 32 channels.
        float v_minimum = min(min(value.x, value.y), min(value.z, value.w));
        float v_maximum = max(max(value.x, value.y), max(value.z, value.w));
        v_minimum = min(v_minimum, simd_shuffle_xor(v_minimum, 1u));
        v_maximum = max(v_maximum, simd_shuffle_xor(v_maximum, 1u));
        v_minimum = min(v_minimum, simd_shuffle_xor(v_minimum, 2u));
        v_maximum = max(v_maximum, simd_shuffle_xor(v_maximum, 2u));
        v_minimum = min(v_minimum, simd_shuffle_xor(v_minimum, 4u));
        v_maximum = max(v_maximum, simd_shuffle_xor(v_maximum, 4u));
        const half v_scale_half = four_bit ? dory2_k6p_scale4(v_minimum, v_maximum, status)
                                           : dory2_k6p_scale6(v_minimum, v_maximum, status);
        const float v_scale = float(v_scale_half);
        const uint v_group = lane >> 3u;
        if ((lane & 7u) == 0u && v_scale > 0.0f &&
            v_minimum + float(max_code) * v_scale >= 65520.0f) {
            // Attention rounds reconstructed V to binary16; avoid overflow.
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }

        const size_t record_offset = size_t(header_bytes) + size_t(offset) * record_bytes;
        device uchar *record = page + record_offset;
        if (four_bit) {
            if ((lane & 7u) == 0u) {
                ((device half *)(record + 128u))[v_group] = half(v_minimum);
                ((device half *)(record + 136u))[v_group] = v_scale_half;
            }
            const uint4 kc = uint4(
                dory2_k6p_code4(key.x, k_minimum.x, k_scale.x, status),
                dory2_k6p_code4(key.y, k_minimum.y, k_scale.y, status),
                dory2_k6p_code4(key.z, k_minimum.z, k_scale.z, status),
                dory2_k6p_code4(key.w, k_minimum.w, k_scale.w, status));
            const uint4 vc = uint4(
                dory2_k6p_code4(value.x, v_minimum, v_scale, status),
                dory2_k6p_code4(value.y, v_minimum, v_scale, status),
                dory2_k6p_code4(value.z, v_minimum, v_scale, status),
                dory2_k6p_code4(value.w, v_minimum, v_scale, status));
            record[lane * 2u] = uchar((kc.x & 15u) | ((kc.y & 15u) << 4u));
            record[lane * 2u + 1u] = uchar((kc.z & 15u) | ((kc.w & 15u) << 4u));
            record[64u + lane * 2u] = uchar((vc.x & 15u) | ((vc.y & 15u) << 4u));
            record[64u + lane * 2u + 1u] = uchar((vc.z & 15u) | ((vc.w & 15u) << 4u));
        } else {
            if ((lane & 7u) == 0u) {
                ((device half *)(record + 192u))[v_group] = half(v_minimum);
                ((device half *)(record + 200u))[v_group] = v_scale_half;
            }
            const uint4 kc = uint4(
                dory2_k6p_code6(key.x, k_minimum.x, k_scale.x, status),
                dory2_k6p_code6(key.y, k_minimum.y, k_scale.y, status),
                dory2_k6p_code6(key.z, k_minimum.z, k_scale.z, status),
                dory2_k6p_code6(key.w, k_minimum.w, k_scale.w, status));
            const uint4 vc = uint4(
                dory2_k6p_code6(value.x, v_minimum, v_scale, status),
                dory2_k6p_code6(value.y, v_minimum, v_scale, status),
                dory2_k6p_code6(value.z, v_minimum, v_scale, status),
                dory2_k6p_code6(value.w, v_minimum, v_scale, status));
            ((device ushort *)record)[lane] = ushort((kc.x & 15u) | ((kc.y & 15u) << 4u) |
                                                       ((kc.z & 15u) << 8u) | ((kc.w & 15u) << 12u));
            record[64u + lane] = uchar((kc.x >> 4u) | ((kc.y >> 4u) << 2u) |
                                       ((kc.z >> 4u) << 4u) | ((kc.w >> 4u) << 6u));
            ((device ushort *)(record + 96u))[lane] = ushort((vc.x & 15u) | ((vc.y & 15u) << 4u) |
                                                              ((vc.z & 15u) << 8u) | ((vc.w & 15u) << 12u));
            record[160u + lane] = uchar((vc.x >> 4u) | ((vc.y >> 4u) << 2u) |
                                        ((vc.z >> 4u) << 4u) | ((vc.w >> 4u) << 6u));
        }
    }
}

// Emits per valid head-page sums: (K4+V4 squared error, K6+V6 squared error).
// Reconstruct exactly from rounded half parameters and round reconstructed V
// to half, matching the values consumed by the attention path.
template <bool Project>
static inline void dory2_k6p_score(device const half *source, device float *scores,
                                    device atomic_uint *status, uint rows,
                                    device const float *queries, uint3 group, uint lane) {
    #pragma METAL fp contract(off)
    const uint page_index = group.x;
    const uint head = group.y;
    const uint first_row = page_index * DORY2_K6P_PAGE_ROWS;
    const uint valid_rows = min(DORY2_K6P_PAGE_ROWS, rows - first_row);
    float4 k_minimum = float4(INFINITY);
    float4 k_maximum = float4(-INFINITY);
    for (uint offset = 0u; offset < valid_rows; ++offset) {
        const size_t row_base = size_t(first_row + offset) * 2048u + size_t(head) * 128u;
        const float4 value = dory2_k6p_finite4(
            *((device const half4 *)(source + row_base + size_t(lane) * 4u)), status);
        k_minimum = min(k_minimum, value);
        k_maximum = max(k_maximum, value);
    }
    half4 k_scale4_half;
    half4 k_scale6_half;
    for (uint i = 0u; i < 4u; ++i) {
        k_scale4_half[i] = dory2_k6p_scale4(k_minimum[i], k_maximum[i], status);
        k_scale6_half[i] = dory2_k6p_scale6(k_minimum[i], k_maximum[i], status);
    }

    float error4 = 0.0f;
    float error6 = 0.0f;
    for (uint offset = 0u; offset < valid_rows; ++offset) {
        const size_t row_base = size_t(first_row + offset) * 2048u + size_t(head) * 128u;
        const float4 key = dory2_k6p_finite4(
            *((device const half4 *)(source + row_base + size_t(lane) * 4u)), status);
        const float4 value = dory2_k6p_finite4(
            *((device const half4 *)(source + row_base + 1024u + size_t(lane) * 4u)), status);

        float v_minimum = min(min(value.x, value.y), min(value.z, value.w));
        float v_maximum = max(max(value.x, value.y), max(value.z, value.w));
        v_minimum = min(v_minimum, simd_shuffle_xor(v_minimum, 1u));
        v_maximum = max(v_maximum, simd_shuffle_xor(v_maximum, 1u));
        v_minimum = min(v_minimum, simd_shuffle_xor(v_minimum, 2u));
        v_maximum = max(v_maximum, simd_shuffle_xor(v_maximum, 2u));
        v_minimum = min(v_minimum, simd_shuffle_xor(v_minimum, 4u));
        v_maximum = max(v_maximum, simd_shuffle_xor(v_maximum, 4u));
        const half v_scale4_half = dory2_k6p_scale4(v_minimum, v_maximum, status);
        const half v_scale6_half = dory2_k6p_scale6(v_minimum, v_maximum, status);
        if ((lane & 7u) == 0u &&
            ((float(v_scale4_half) > 0.0f && v_minimum + 15.0f * float(v_scale4_half) >= 65520.0f) ||
             (float(v_scale6_half) > 0.0f && v_minimum + 63.0f * float(v_scale6_half) >= 65520.0f))) {
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }

        uint4 code4;
        uint4 code6;
        for (uint i = 0u; i < 4u; ++i) {
            code4[i] = dory2_k6p_code4(key[i], k_minimum[i], float(k_scale4_half[i]), status);
            code6[i] = dory2_k6p_code6(key[i], k_minimum[i], float(k_scale6_half[i]), status);
        }
        const float4 k_reconstructed4 = float4(half4(k_minimum)) + float4(k_scale4_half) * float4(code4);
        const float4 k_reconstructed6 = float4(half4(k_minimum)) + float4(k_scale6_half) * float4(code6);
        const float4 k_delta4 = key - k_reconstructed4;
        const float4 k_delta6 = key - k_reconstructed6;

        uint4 value_code4;
        uint4 value_code6;
        for (uint i = 0u; i < 4u; ++i) {
            value_code4[i] = dory2_k6p_code4(value[i], v_minimum, float(v_scale4_half), status);
            value_code6[i] = dory2_k6p_code6(value[i], v_minimum, float(v_scale6_half), status);
        }
        const half4 v_reconstructed4 = half4(float4(half(v_minimum)) + float(v_scale4_half) * float4(value_code4));
        const half4 v_reconstructed6 = half4(float4(half(v_minimum)) + float(v_scale6_half) * float4(value_code6));
        const float4 v_delta4 = value - float4(v_reconstructed4);
        const float4 v_delta6 = value - float4(v_reconstructed6);
        if (Project) {
            // Average the squared attention logit perturbation over eight
            // real queries and three GQA heads. Weight by the dense V energy.
            float query_error4 = 0.0f;
            float query_error6 = 0.0f;
            for (uint query_row = 0u; query_row < 8u; ++query_row) {
                for (uint subhead = 0u; subhead < 3u; ++subhead) {
                    const uint query_index = query_row * 3072u + head * 384u + subhead * 128u + lane * 4u;
                    float4 query = *((device const float4 *)(queries + query_index));
                    if (!all(isfinite(query))) {
                        atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
                        query = float4(0.0f);
                    }
                    const float dot4 = simd_sum(dot(query, k_delta4));
                    const float dot6 = simd_sum(dot(query, k_delta6));
                    query_error4 += dot4 * dot4;
                    query_error6 += dot6 * dot6;
                }
            }

            // Each lane contributes its local V norm; the final SIMD reduction
            // combines channel groups while preserving the one shared query sum.
            const float local_v_norm = dot(value, value);
            error4 += dot(v_delta4, v_delta4) +
                      local_v_norm * (1.0f / (24.0f * 128.0f)) * query_error4;
            error6 += dot(v_delta6, v_delta6) +
                      local_v_norm * (1.0f / (24.0f * 128.0f)) * query_error6;
        } else {
            error4 += dot(k_delta4, k_delta4) + dot(v_delta4, v_delta4);
            error6 += dot(k_delta6, k_delta6) + dot(v_delta6, v_delta6);
        }
    }
    const float total4 = simd_sum(error4);
    const float total6 = simd_sum(error6);
    if (lane == 0u) {
        const uint index = page_index * DORY2_K6P_HEADS + head;
        scores[index * 2u] = total4;
        scores[index * 2u + 1u] = total6;
    }
}

kernel void dory2_score_k6_pages(device const half *source [[buffer(0)]],
                                 device float *scores [[buffer(1)]],
                                 device atomic_uint *status [[buffer(2)]],
                                 constant uint &rows [[buffer(3)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    dory2_k6p_score<false>(source, scores, status, rows, nullptr, group, lane);
}

kernel void dory2_score_k6_pages_query(
    device const half *source [[buffer(0)]],
    device float *scores [[buffer(1)]],
    device atomic_uint *status [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    device const float *queries [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    dory2_k6p_score<true>(source, scores, status, rows, queries, group, lane);
}

#undef DORY2_K6P_HEADS
#undef DORY2_K6P_PAGE_ROWS
#undef DORY2_K6P_K4_PAGE_BYTES
#undef DORY2_K6P_K6_PAGE_BYTES
#undef DORY2_K6P_FP16_PAGE_BYTES
#undef DORY2_K6P_K4_HEADER_BYTES
#undef DORY2_K6P_K6_HEADER_BYTES
#undef DORY2_K6P_K4_RECORD_BYTES
#undef DORY2_K6P_K6_RECORD_BYTES
