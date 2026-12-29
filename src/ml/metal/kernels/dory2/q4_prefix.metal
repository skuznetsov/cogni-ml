#ifndef DORY2_Q4_PREFIX_METAL
#define DORY2_Q4_PREFIX_METAL

// Index by (mask << 4) | bits. Deposit low bits in the set positions
// of a four-bit mask, in ascending order. The rest of the word is zero.
constant uchar dory2_deposit4[256] = {
     0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
     0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,  0,  1,
     0,  2,  0,  2,  0,  2,  0,  2,  0,  2,  0,  2,  0,  2,  0,  2,
     0,  1,  2,  3,  0,  1,  2,  3,  0,  1,  2,  3,  0,  1,  2,  3,
     0,  4,  0,  4,  0,  4,  0,  4,  0,  4,  0,  4,  0,  4,  0,  4,
     0,  1,  4,  5,  0,  1,  4,  5,  0,  1,  4,  5,  0,  1,  4,  5,
     0,  2,  4,  6,  0,  2,  4,  6,  0,  2,  4,  6,  0,  2,  4,  6,
     0,  1,  2,  3,  4,  5,  6,  7,  0,  1,  2,  3,  4,  5,  6,  7,
     0,  8,  0,  8,  0,  8,  0,  8,  0,  8,  0,  8,  0,  8,  0,  8,
     0,  1,  8,  9,  0,  1,  8,  9,  0,  1,  8,  9,  0,  1,  8,  9,
     0,  2,  8, 10,  0,  2,  8, 10,  0,  2,  8, 10,  0,  2,  8, 10,
     0,  1,  2,  3,  8,  9, 10, 11,  0,  1,  2,  3,  8,  9, 10, 11,
     0,  4,  8, 12,  0,  4,  8, 12,  0,  4,  8, 12,  0,  4,  8, 12,
     0,  1,  4,  5,  8,  9, 12, 13,  0,  1,  4,  5,  8,  9, 12, 13,
     0,  2,  4,  6,  8, 10, 12, 14,  0,  2,  4,  6,  8, 10, 12, 14,
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
};

static inline uint dory2_q4_deposit(uint bits, uint mask) {
    uint plane = 0u;
    FOR_UNROLL for (uint i = 0u; i < 32u; i += 4u) {
        const uint offset = popcount(mask & ((1u << i) - 1u));
        const uint key = (((mask >> i) & 15u) << 4u) | ((bits >> offset) & 15u);
        plane |= uint(dory2_deposit4[key]) << i;
    }
    return plane;
}

// Interleave four planes into eight GGUF nibbles per word.
static inline uint4 dory2_q4_spread(uint plane) {
    uint4 v = (uint4(plane) >> uint4(0u, 8u, 16u, 24u)) & 255u;
    v = (v | (v << 12u)) & 0x000f000fu;
    v = (v | (v << 6u)) & 0x03030303u;
    return (v | (v << 3u)) & 0x11111111u;
}

static inline uint dory2_q4_suffix(device const uint* tail, uint pos) {
    // Two guard words also cover an empty suffix at the end of the matrix.
    const uint i = pos >> 5u;
    const uint shift = pos & 31u;
    return (tail[i] >> shift) | ((tail[i + 1u] << (31u - shift)) << 1u);
}

static inline uint4 dory2_q4_prefix_load(
    device const uchar* weights, uint row, uint wave, uint lane, thread uint4& codes) {
    const uint entry = reinterpret_cast<device const uint*>(weights)[row * 3u + wave];
    device const uchar* start = weights + (entry & 0x7fffffffu);
    const uint4 header = uint4(reinterpret_cast<device const packed_uint4*>(start)[lane >> 3u]);
    device const uint* p = reinterpret_cast<device const uint*>(start + 64u);
    // A whole SIMD group visits one wave. Its directory entry is uniform.
    if ((entry & 0x80000000u) != 0u) {
        codes = uint4(reinterpret_cast<device const packed_uint4*>(p)[lane]);
        return header;
    }
    const uint sign = p[lane], a = p[32u + lane], b = p[64u + lane];
    const uint both = a & b;
    const uint n = popcount(a);
    const uint pos = simd_prefix_exclusive_sum(n + popcount(both));
    const uint lo = dory2_q4_suffix(p + 96u, pos);
    const uint hi = dory2_q4_suffix(p + 96u, pos + n);
    // Magnitude from the central pair (7,8) has classes 0, 1, 2..3, 4..7.
    const uint m0 = (b & ~a) | dory2_q4_deposit(lo, a);
    const uint m1 = (a & ~b) | dory2_q4_deposit(hi, both);
    codes = dory2_q4_spread(m0 ^ ~sign) | (dory2_q4_spread(m1 ^ ~sign) << 1u)
          | (dory2_q4_spread(both ^ ~sign) << 2u) | (dory2_q4_spread(sign) << 3u);
    return header;
}

#endif
