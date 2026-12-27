// Exact Q4_K row compaction helpers for the Dory GDP input projections.
// The compact row layout is 1536 code bytes, 144 scale descriptor bytes,
// 39 bytes of packed 26-bit (d, dmin) pairs, then one exponent-base byte.
// The row stride is 1720 bytes, so every row is 8-byte aligned; code blocks
// retain that alignment and descriptor words remain 4-byte aligned. This
// file is included by gdp_q4_decode.metal.
#define DORY2_GDP_COMPACT_Q4_ROW_BYTES 1720u
#define DORY2_GDP_COMPACT_Q4_CODES_BYTES 1536u
#define DORY2_GDP_COMPACT_Q4_SCALES_BYTES 144u

// Return the same four 32-bit words as the canonical 16-byte Q4_K header:
// [d:f16, dmin:f16, packed scales/minima:12B]. Each positive finite half
// keeps its exact 10-bit fraction; its 5-bit exponent is base + 3-bit delta.
static inline uint4 dory2_gdp_compact_q4_header(device const uchar *row, uint block) {
    const uint bit = block * 26u;
    const uint byte = bit >> 3u;
    const uint shift = bit & 7u;
    device const uchar *pair = row + DORY2_GDP_COMPACT_Q4_CODES_BYTES +
                               DORY2_GDP_COMPACT_Q4_SCALES_BYTES + byte;
    const uint window = uint(pair[0]) | (uint(pair[1]) << 8u) |
                        (uint(pair[2]) << 16u) | (uint(pair[3]) << 24u);
    const uint packed = window >> shift;
    const uint d_code = packed & 0x1fffu;
    const uint dmin_code = (packed >> 13u) & 0x1fffu;
    const uchar bases = row[DORY2_GDP_COMPACT_Q4_ROW_BYTES - 1u];
    const uint d_base = uint(bases & 0x0fu);
    const uint dmin_base = uint(bases >> 4u);
    const uint d_half = ((d_base + (d_code >> 10u)) << 10u) | (d_code & 0x03ffu);
    const uint dmin_half = ((dmin_base + (dmin_code >> 10u)) << 10u) | (dmin_code & 0x03ffu);
    device const uint *scales = reinterpret_cast<device const uint *>(
        row + DORY2_GDP_COMPACT_Q4_CODES_BYTES + block * 12u);
    return uint4(d_half | (dmin_half << 16u), scales[0], scales[1], scales[2]);
}

// Codes are laid out as twelve independent 128-byte blocks at the front of
// each row. Their addresses retain the 8-byte alignment required by Q4_K
// uint2 loads, including on odd rows.
static inline device const uchar *dory2_gdp_compact_q4_codes(device const uchar *row, uint block) {
    return row + block * 128u;
}
