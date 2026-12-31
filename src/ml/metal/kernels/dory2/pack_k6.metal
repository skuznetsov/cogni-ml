#include <metal_stdlib>
using namespace metal;

// Packs dense FP16 KV rows into 64-row asymmetric K6/V6 pages.
#define DORY2_K6_PACK_HEADS 8u
#define DORY2_K6_PACK_VALUES 128u
#define DORY2_K6_PACK_PAGE_ROWS 64u
#define DORY2_K6_PACK_PAGE_BYTES 13824u
#define DORY2_K6_PACK_HEADER_BYTES 512u
#define DORY2_K6_PACK_RECORD_BYTES 208u

static inline float4 dory2_k6_pack_finite4(half4 raw, device atomic_uint *status) {
    float4 values = float4(raw);
    for (uint i = 0u; i < 4u; ++i) {
        if (!isfinite(values[i])) {
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
            values[i] = 0.0f;
        }
    }
    return values;
}

static inline half dory2_k6_pack_scale(float minimum, float maximum,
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

static inline uint dory2_k6_pack_code(float value, float minimum, float scale,
                                       device atomic_uint *status) {
    if (scale == 0.0f) return 0u;
    const float rounded = rint((value - minimum) / scale);
    if (!isfinite(rounded)) {
        atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return 0u;
    }
    return uint(clamp(rounded, 0.0f, 63.0f));
}

kernel void dory2_pack_k6(device const half *source [[buffer(0)]],
                          device uchar *packed [[buffer(1)]],
                          device atomic_uint *status [[buffer(2)]],
                          constant uint &rows [[buffer(3)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint page_index = group.x;
    const uint head = group.y;
    const uint first_row = page_index * DORY2_K6_PACK_PAGE_ROWS;
    const uint valid_rows = min(DORY2_K6_PACK_PAGE_ROWS, rows - first_row);
    const size_t head_page_offset =
        (size_t(page_index) * DORY2_K6_PACK_HEADS + size_t(head)) * DORY2_K6_PACK_PAGE_BYTES;
    device uchar *page = packed + head_page_offset;

    // A lane owns four adjacent channels. K extrema span the valid rows in
    // this page, independently for each channel.
    float4 k_minimum = float4(INFINITY);
    float4 k_maximum = float4(-INFINITY);
    for (uint offset = 0u; offset < valid_rows; ++offset) {
        const size_t row_base = size_t(first_row + offset) * 2048u + size_t(head) * 128u;
        const half4 raw = *((device const half4 *)(source + row_base + size_t(lane) * 4u));
        const float4 values = dory2_k6_pack_finite4(raw, status);
        k_minimum = min(k_minimum, values);
        k_maximum = max(k_maximum, values);
    }

    half4 k_scale_half;
    for (uint i = 0u; i < 4u; ++i) {
        k_scale_half[i] = dory2_k6_pack_scale(k_minimum[i], k_maximum[i], status);
    }
    const float4 k_scale = float4(k_scale_half);
    ((device half4 *)page)[lane] = half4(k_minimum);
    ((device half4 *)(page + 256u))[lane] = k_scale_half;

    for (uint offset = 0u; offset < valid_rows; ++offset) {
        const uint row = first_row + offset;
        const size_t row_base = size_t(row) * 2048u + size_t(head) * 128u;
        const half4 raw_key = *((device const half4 *)(source + row_base + size_t(lane) * 4u));
        const half4 raw_value = *((device const half4 *)(source + row_base + 1024u + size_t(lane) * 4u));
        const float4 key = dory2_k6_pack_finite4(raw_key, status);
        const float4 value = dory2_k6_pack_finite4(raw_value, status);

        // Eight lanes cover each 32-channel V group. XOR reductions stay
        // within those eight-lane groups, producing one min and max per group.
        float v_minimum = min(min(value.x, value.y), min(value.z, value.w));
        float v_maximum = max(max(value.x, value.y), max(value.z, value.w));
        v_minimum = min(v_minimum, simd_shuffle_xor(v_minimum, 1u));
        v_maximum = max(v_maximum, simd_shuffle_xor(v_maximum, 1u));
        v_minimum = min(v_minimum, simd_shuffle_xor(v_minimum, 2u));
        v_maximum = max(v_maximum, simd_shuffle_xor(v_maximum, 2u));
        v_minimum = min(v_minimum, simd_shuffle_xor(v_minimum, 4u));
        v_maximum = max(v_maximum, simd_shuffle_xor(v_maximum, 4u));
        const half v_scale_half = dory2_k6_pack_scale(v_minimum, v_maximum, status);
        const float v_scale = float(v_scale_half);
        const uint v_group = lane >> 3u;
        if ((lane & 7u) == 0u && v_scale > 0.0f &&
            v_minimum + 63.0f * v_scale >= 65520.0f) {
            // Attention rounds reconstructed V back to binary16. Reject a
            // finite input whose upper endpoint would round to infinity.
            atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        }

        const size_t record_offset = DORY2_K6_PACK_HEADER_BYTES +
                                     size_t(offset) * DORY2_K6_PACK_RECORD_BYTES;
        device uchar *record = page + record_offset;
        if ((lane & 7u) == 0u) {
            ((device half *)(record + 192u))[v_group] = half(v_minimum);
            ((device half *)(record + 200u))[v_group] = v_scale_half;
        }

        const uint4 kc = uint4(
            dory2_k6_pack_code(key.x, k_minimum.x, k_scale.x, status),
            dory2_k6_pack_code(key.y, k_minimum.y, k_scale.y, status),
            dory2_k6_pack_code(key.z, k_minimum.z, k_scale.z, status),
            dory2_k6_pack_code(key.w, k_minimum.w, k_scale.w, status));
        const uint4 vc = uint4(
            dory2_k6_pack_code(value.x, v_minimum, v_scale, status),
            dory2_k6_pack_code(value.y, v_minimum, v_scale, status),
            dory2_k6_pack_code(value.z, v_minimum, v_scale, status),
            dory2_k6_pack_code(value.w, v_minimum, v_scale, status));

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

#undef DORY2_K6_PACK_HEADS
#undef DORY2_K6_PACK_VALUES
#undef DORY2_K6_PACK_PAGE_ROWS
#undef DORY2_K6_PACK_PAGE_BYTES
#undef DORY2_K6_PACK_HEADER_BYTES
#undef DORY2_K6_PACK_RECORD_BYTES
