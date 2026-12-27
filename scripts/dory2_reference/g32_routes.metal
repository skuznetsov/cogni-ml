// Recover the permutation without a threadgroup table. Lanes 0..11
// own the linear masks, then lanes 12..23 own the Gaussian masks.
#define DORY2_G32_ROUTES 1
#define DORY2_G32_DENSE 1
#define DORY2_G32_CODES 192u
struct Dory2G32IDs {
    uint3 entries;
    uint linear_count;
    bool aligned_wave;
};

// For each nibble, list the set-bit positions in ascending order,
// three bits per position starting at the least significant bit.
constant ushort dory2_g32_positions[16] = { 0, 0, 1, 8, 2, 16, 17, 136, 3, 24, 25, 200, 26, 208, 209, 1672 };

static inline uint dory2_g32_route(uint group, uint linear_count,
                                   uint ends, uint positions, uint bits, uint top) {
    const ushort first = group < linear_count ? 0 : 12;
    // The high bit of each byte survives iff its endpoint is <= group.
    // All endpoints and physical indices are <= 96, so no byte borrows.
    const uint guard = 0x80808080u, key = guard | (group * 0x01010101u);
    const uint p0 = key - simd_shuffle(ends, first);
    const uint p1 = key - simd_shuffle(ends, ushort(first + 4));
    const uint p2 = key - simd_shuffle(ends, ushort(first + 8));
    const uint block = popcount(((p0 & guard) >> 2u) | ((p1 & guard) >> 1u) | (p2 & guard));
    const uint local = simd_shuffle(positions, ushort(first + block));
    const uint rank = group - (local >> 24u);
    const uint id = 8u * block + ((local >> (3u * rank)) & 7u);
    const ushort source = ushort(id & 31u);
    const uint word = simd_shuffle(bits, source);
    const uint high = simd_shuffle(top, source);
    const uint desc = id < 64u ? ((word >> (12u * (id >> 5u))) & 4095u)
                               : ((word >> 24u) | (high << 8u));
    return (id << 12u) | desc;
}

static inline Dory2G32IDs dory2_g32_dense_routes(device const uchar* row, uint lane) {
    const uint bits = reinterpret_cast<device const uint*>(row + 48u)[lane];
    const uint top = (uint(row[176u + (lane >> 1u)]) >> (4u * (lane & 1u))) & 15u;
    const uint b = (lane >> 3u) * 4u;
    const uint m0 = uint(simd_vote::vote_t(simd_ballot((bits & 63u) < 8u && (row[b + 1u] & 128u))));
    const uint m1 = uint(simd_vote::vote_t(simd_ballot(((bits >> 12u) & 63u) < 8u && (row[b + 17u] & 128u))));
    const uint m2 = uint(simd_vote::vote_t(simd_ballot(((bits >> 24u) & 63u) < 8u && (row[b + 33u] & 128u))));
    const uint block = lane < 12u ? lane : lane - 12u;
    const uint plane = block < 4u ? m0 : (block < 8u ? m1 : m2);
    const uint gauss = plane >> (8u * (block & 3u));
    const uint mask = lane < 24u ? ((lane < 12u ? ~gauss : gauss) & 255u) : 0u;
    const uint n = popcount(mask);
    const uint start = simd_prefix_exclusive_sum(n);
    const uint count = simd_shuffle(start, 12u);
    // Concatenate the two sorted four-bit masks. Set the high half's
    // third bit for indices 4..7 and retain the physical base in byte 3.
    const uint lo = mask & 15u;
    const uint hi = uint(dory2_g32_positions[mask >> 4u]) | 0x924u;
    const uint positions = (start << 24u) | uint(dory2_g32_positions[lo]) | (hi << (3u * popcount(lo)));
    // Four adjacent lanes each contribute one exclusive block end.
    // Exchanging within a quartet makes the same four ends available
    // in every member, including its first lane.
    uint ends = (start + n) << (8u * (lane & 3u));
    ends |= simd_shuffle_xor(ends, 1u);
    ends |= simd_shuffle_xor(ends, 2u);
    Dory2G32IDs ids;
    ids.entries.x = dory2_g32_route(lane, count, ends, positions, bits, top);
    ids.entries.y = dory2_g32_route(lane + 32u, count, ends, positions, bits, top);
    ids.entries.z = dory2_g32_route(lane + 64u, count, ends, positions, bits, top);
    ids.linear_count = count;
    ids.aligned_wave = false;
    return ids;
}

static inline uint dory2_g32_route_entry(Dory2G32IDs ids, uint group) {
    const ushort owner = ushort(group & 31u);
    const uint plane = group >> 5u;
    // Only an aligned physical wave has a uniform plane. The general
    // two-stream loop can cross a 32-entry boundary within one SIMD
    // group and must choose the plane after shuffling.
    if (ids.aligned_wave) return simd_shuffle(ids.entries[plane], owner);
    return simd_shuffle(ids.entries, owner)[plane];
}
