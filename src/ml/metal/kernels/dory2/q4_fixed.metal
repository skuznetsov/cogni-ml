#ifndef DORY2_Q4_FIXED_ROW_BYTES
#define DORY2_Q4_FIXED_ROW_BYTES 1728u
#endif

#define DORY2_Q4_FIXED_CODES_BYTES 1536u
#define DORY2_Q4_FIXED_HEADERS_OFFSET 1536u
#define DORY2_Q4_FIXED_DESCRIPTORS_OFFSET 1584u

static inline ushort dory2_q4_fixed_u16(device const uchar* row, uint offset) {
    return *reinterpret_cast<device const ushort*>(row + offset);
}

// Read three bytes using only even-addressed ushort loads. For an even start,
// the second word overlaps the next byte; for an odd start, both words straddle
// the group. Both cases remain inside the row, including the last group at
// bytes 1725..1727.
static inline uint dory2_q4_fixed_u24(device const uchar* row, uint offset) {
    const uint aligned = offset & ~1u;
    const ushort first = dory2_q4_fixed_u16(row, aligned);
    const ushort second = dory2_q4_fixed_u16(row, aligned + 2u);
    if ((offset & 1u) == 0u) {
        return uint(first) | ((uint(second) & 0xffu) << 16u);
    }
    return (uint(first >> 8u) | (uint(second) << 8u));
}

static inline uint dory2_q4_fixed_pair_lo(uint packed) {
    return (packed & 0x3fu) | ((packed & 0xfc0u) << 2u);
}

static inline uint dory2_q4_fixed_pair_hi(uint packed) {
    return ((packed >> 12u) & 0x3fu) | ((packed >> 10u) & 0x3f00u);
}

static inline void dory2_q4_fixed_load(device const uchar* row, uint wave, uint lane,
                                      thread uint4& codes, thread uint& dh,
                                      thread uint2& scales) {
    const uint block = 4u * wave + lane / 8u;
    const uint iq = (lane & 7u) / 4u;

    codes = *reinterpret_cast<device const uint4*>(
        row + 16u * (32u * wave + lane));

    const uint header = DORY2_Q4_FIXED_HEADERS_OFFSET + 4u * block;
    dh = uint(dory2_q4_fixed_u16(row, header)) |
         (uint(dory2_q4_fixed_u16(row, header + 2u)) << 16u);

    const uint metadata = DORY2_Q4_FIXED_DESCRIPTORS_OFFSET + 12u * block + 6u * iq;
    const uint scale24 = dory2_q4_fixed_u24(row, metadata);
    const uint minimum24 = dory2_q4_fixed_u24(row, metadata + 3u);
    const uint scale_lo = dory2_q4_fixed_pair_lo(scale24);
    const uint scale_hi = dory2_q4_fixed_pair_hi(scale24);
    const uint minimum_lo = dory2_q4_fixed_pair_lo(minimum24);
    const uint minimum_hi = dory2_q4_fixed_pair_hi(minimum24);
    scales = uint2(scale_lo | (minimum_lo << 16u),
                   scale_hi | (minimum_hi << 16u));
}

#undef DORY2_Q4_FIXED_CODES_BYTES
#undef DORY2_Q4_FIXED_HEADERS_OFFSET
#undef DORY2_Q4_FIXED_DESCRIPTORS_OFFSET
