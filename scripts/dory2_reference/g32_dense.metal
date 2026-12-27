// Dense keeps the native row size. Three 12-bit descriptors per lane
// recover the stable permutation without reading a stored mask or IDs.
#define DORY2_G32_DENSE 1
#define DORY2_G32_CODES 192u
typedef threadgroup const uint* Dory2G32IDs;

#ifdef DORY2_G32_PRIME
// Prime appends one little-endian metadata word per Dense row.
static inline uint dory2_g32_prime_offsets(
    device const uchar* weights, size_t rows, uint row_index) {
    return reinterpret_cast<device const uint*>(weights + rows * 1728u)[row_index];
}
#endif

static inline uint dory2_g32_dense_scatter(
    device const uchar* row, threadgroup uint* entries, uint lane, uint prime_offsets) {
    const uint bits = reinterpret_cast<device const uint*>(row + 48u)[lane];
    const uint top = (uint(row[176u + (lane >> 1u)]) >> (4u * (lane & 1u))) & 15u;
    const uint d0 = bits & 4095u, d1 = (bits >> 12u) & 4095u, d2 = (bits >> 24u) | (top << 8u);

#ifdef DORY2_G32_PRIME
    // The low byte marks any untagged low code in the row. Only such rows
    // need to read the block tags. The other bytes hold cumulative counts.
    uint f0 = uint((d0 & 56u) == 0u);
    uint f1 = uint((d1 & 56u) == 0u);
    uint f2 = uint((d2 & 56u) == 0u);
    if (prime_offsets & 1u) {
        const uint b = (lane >> 3u) * 4u;
        f0 &= uint(row[b + 1u]) >> 7u;
        f1 &= uint(row[b + 17u]) >> 7u;
        f2 &= uint(row[b + 33u]) >> 7u;
    }
    const uint flags = f0 | (f1 << 8u) | (f2 << 16u);
    const uint ranks = simd_prefix_exclusive_sum(flags) + (prime_offsets & 0xffffff00u);
    const uint linear_count = 96u - (prime_offsets >> 24u);
    const uint r0 = ranks & 255u, r1 = (ranks >> 8u) & 255u, r2 = (ranks >> 16u) & 255u;
#else
    // A low scale code selects Gaussian only in a tagged block.
    const uint b = (lane >> 3u) * 4u;
    const uint f0 = uint((d0 & 63u) < 8u && (row[b + 1u] & 128u));
    const uint f1 = uint((d1 & 63u) < 8u && (row[b + 17u] & 128u));
    const uint f2 = uint((d2 & 63u) < 8u && (row[b + 33u] & 128u));

    // Three independent byte counters fit in one scan. Each sums to at
    // most 32, so no carry can reach the next field.
    const uint flags = f0 | (f1 << 8u) | (f2 << 16u);
    const uint pref = simd_prefix_exclusive_sum(flags);
    const uint counts = simd_shuffle(pref + flags, 31u);
#ifdef DORY2_G32_FOLD
    // Multiplication shifts and adds the three counts into byte prefixes.
    // Each byte is at most 96, including after adding the lane prefix,
    // so neither operation can carry into the next byte.
    const uint offsets = counts * 0x01010100u;
    const uint ranks = pref + offsets;
    const uint linear_count = 96u - (offsets >> 24u);
    const uint r0 = ranks & 255u, r1 = (ranks >> 8u) & 255u, r2 = (ranks >> 16u) & 255u;
#else
    const uint n0 = counts & 255u, n1 = (counts >> 8u) & 255u;
    const uint linear_count = 96u - n0 - n1 - (counts >> 16u);
    const uint r0 = pref & 255u, r1 = n0 + ((pref >> 8u) & 255u), r2 = n0 + n1 + (pref >> 16u);
#endif
#endif

    // Rank is the number of preceding Gaussian groups. Each lane writes
    // three disjoint entries in the same order as the packed payload.
    const uint id0 = lane, id1 = lane + 32u, id2 = lane + 64u;
    entries[f0 ? linear_count + r0 : id0 - r0] = (id0 << 12u) | d0;
    entries[f1 ? linear_count + r1 : id1 - r1] = (id1 << 12u) | d1;
    entries[f2 ? linear_count + r2 : id2 - r2] = (id2 << 12u) | d2;
    return linear_count;
}
