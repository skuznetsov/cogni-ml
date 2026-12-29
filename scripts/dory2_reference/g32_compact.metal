// Compact G32 row: twelve scale pairs, 96 Gaussian flags, linear count,
// 96 packed 12-bit descriptors, then 96 packed 32-value groups.
// Concatenate after g32_trial.metal for the half and centroid helpers.

#ifdef DORY2_G32_STRIPE
// One record per pair of lanes, with six waves in register order.
typedef uint4 Dory2G32IDs;
#if defined(DORY2_G32_TRANSITION) || defined(DORY2_G32_SIX_MASK) || defined(DORY2_G32_SIX_LAG)
// First four rank cuts in packed bytes, the fifth in its own byte.
// Ranks and cuts are at most 96. The sentinel bit prevents byte borrows.
static inline uint dory2_g32_transition_high(uint group, uint cuts, uint fifth, uint count) {
    const bool linear = group < count;
    const uint rank = linear ? group : group - count;
    const uint thresholds = linear ? cuts : (0x40302010u - cuts);
    const uint passed = popcount(((0x80808080u | (rank * 0x01010101u)) - thresholds) & 0x80808080u);
    return passed + uint(rank >= (linear ? fifth : 80u - fifth));
}
#endif

#if defined(DORY2_G32_SIX_FOLD) || defined(DORY2_G32_SIX_MASK)
// Recover high ID bits once per SIMD group. Lane L handles ranks L, L+32
// and L+64. Two shuffles interleave even and odd waves for each slot.
static inline uint dory2_g32_fold_ids(uint slot, uint lane, uint cuts, uint fifth, uint count) {
    const uint h0 = dory2_g32_transition_high(lane, cuts, fifth, count);
    const uint h1 = dory2_g32_transition_high(lane + 32u, cuts, fifth, count);
    const uint h2 = dory2_g32_transition_high(lane + 64u, cuts, fifth, count);
    const uint highs = h0 | (h1 << 6u) | (h2 << 12u);
    const uint a = simd_shuffle(highs, ushort(slot));
    const uint b = simd_shuffle(highs, ushort(slot + 16u));
    return a | (b << 3u) | (count << 18u);
}
#endif

#ifdef DORY2_G32_SIX_DIRECT
#define DORY2_G32_CODES 304u
// Each slot record stores six direct (descriptor, native ID) entries and
// the linear count. The 16-byte address is shared by its pair of lanes.
static inline Dory2G32IDs dory2_g32_six_direct_record(
    device const uchar* row, uint slot) {
    return reinterpret_cast<device const uint4*>(row + 48u)[slot];
}
#elif defined(DORY2_G32_SIX_LAG)
#define DORY2_G32_CODES 248u
static inline Dory2G32IDs dory2_g32_stripe_record(
    device const uchar* row, uint slot, uint lane) {
    const uint count = (row[247u] & 128u) != 0u ? uint(row[246u]) : uint(row[245u]);
    return uint4(0u, 0u, 0u, count << 18u);
}
#elif defined(DORY2_G32_SIX_MASK)
#define DORY2_G32_CODES 256u
// Each hot prefix ID is wave * 16 + slot + lag. Bits 25..28 hold the
// slot only on these rows. Cold rows use the native nibbles and rank cuts.
// Keep the final wave native in both cases, including an all-linear row.
static inline Dory2G32IDs dory2_g32_stripe_record(
    device const uchar* row, uint slot, uint lane) {
    const uint3 words = uint3(reinterpret_cast<device const packed_uint3*>(row + 64u)[slot]);
    const uint marker = uint(row[48u]);
    if ((marker & 128u) == 0u) {
        const uint control = uint(row[48u + slot]);
        const uint count = 96u - (control >> 3u);
        const uint highs = (1u << 3u) | (2u << 6u) | (3u << 9u) | (4u << 12u) |
                           ((control & 7u) << 15u);
        return uint4(words, highs | (count << 18u) | (slot << 25u));
    }

    const uint control0 = *reinterpret_cast<device const uint*>(row + 48u);
    const uint control1 = *reinterpret_cast<device const uint*>(row + 52u);
    const uint count = marker & 127u;
    const uint cuts = (control0 >> 8u) | ((control1 & 255u) << 24u);
    const uint fifth = (control1 >> 8u) & 255u;
    return uint4(words, dory2_g32_fold_ids(slot, lane, cuts, fifth, count));
}

#elif defined(DORY2_G32_TRANSITION)
#define DORY2_G32_CODES 248u

#ifdef DORY2_G32_SIX_FOLD
static inline Dory2G32IDs dory2_g32_stripe_record(
    device const uchar* row, uint slot, uint lane) {
    const uint3 words = uint3(reinterpret_cast<device const packed_uint3*>(row + 48u)[slot]);
    const uint2 control = *reinterpret_cast<device const uint2*>(row + 240u);
    const uint fifth = control.y & 255u, count = (control.y >> 8u) & 255u;
    return uint4(words, dory2_g32_fold_ids(slot, lane, control.x, fifth, count));
}
#else
// Transition metadata stores cumulative linear IDs at native 16-group
// boundaries. Five cuts recover each stream group's three high ID bits.
static inline Dory2G32IDs dory2_g32_stripe_record(
    device const uchar* row, uint slot, uint lane) {
    const uint3 words = uint3(
        reinterpret_cast<device const packed_uint3*>(row + 48u)[slot]);
    const uint cuts = *reinterpret_cast<device const uint*>(row + 240u);
    return uint4(words, cuts);
}
#endif

#elif defined(DORY2_G32_PALETTE)
#define DORY2_G32_CODES 256u
static inline Dory2G32IDs dory2_g32_palette_record(
    device const uchar* weights, device const uchar* row, uint slot) {
    // Slot zero also carries the row count. Other slots share the second
    // bank, keyed only by the six upper three-bit ID fields.
    const uint key = uint(row[48u + slot]) + (slot == 0u ? 0u : 256u);
    const uint3 words = uint3(reinterpret_cast<device const packed_uint3*>(row + 64u)[slot]);
    return uint4(words, reinterpret_cast<device const uint*>(weights)[key]);
}
#else
#define DORY2_G32_CODES 304u
static inline Dory2G32IDs dory2_g32_stripe_record(device const uchar* row, uint slot, uint lane) {
    return reinterpret_cast<device const uint4*>(row + 48u)[slot];
}
#endif
#elif !defined(DORY2_G32_DIRECT) && !defined(DORY2_G32_DENSE)
// Wide uses the original Split row. IDs and 16-bit descriptors are
// already in stream order, so the SIMD group needs no shared table.
#ifdef DORY2_G32_WIDE
typedef device const uchar* Dory2G32IDs;
#define DORY2_G32_CODES 336u
static inline uint dory2_g32_compact_desc(device const uchar* row, uint group) {
    return uint(reinterpret_cast<device const ushort*>(row + 144u)[group]);
}
#else
typedef threadgroup const uint* Dory2G32IDs;
#define DORY2_G32_CODES 208u
static inline uint dory2_g32_compact_desc(device const uchar* row, uint group) {
    const uint offset = 64u + group + (group >> 1u);
    const uint packed = uint(row[offset]) | (uint(row[offset + 1u]) << 8u);
    return packed >> (4u * (group & 1u));
}

// The three ballots are already in original group order. Each lane scatters
// three IDs into the stable partition used by the split row. The output
// positions are disjoint for valid compact rows.
static inline void dory2_g32_compact_scatter(
    device const uchar* row, threadgroup uint* ids, uint lane, uint linear_count) {
    device const uint* flags = reinterpret_cast<device const uint*>(row + 48u);
    const uint m0 = flags[0], m1 = flags[1], m2 = flags[2];
    const uint before = (1u << lane) - 1u;
    const uint n0 = popcount(m0);
    const uint n1 = popcount(m1);
    const uint r0 = popcount(m0 & before);
    const uint r1 = n0 + popcount(m1 & before);
    const uint r2 = n0 + n1 + popcount(m2 & before);
    const uint id0 = lane, id1 = lane + 32u, id2 = lane + 64u;
    ids[((m0 >> lane) & 1u) ? linear_count + r0 : id0 - r0] = id0;
    ids[((m1 >> lane) & 1u) ? linear_count + r1 : id1 - r1] = id1;
    ids[((m2 >> lane) & 1u) ? linear_count + r2 : id2 - r2] = id2;
}

#endif

static inline uint dory2_g32_id(device const uchar* row, Dory2G32IDs ids,
                                uint group, uint desc) {
    return ids[group];
}
#endif

// Both Dense decoders pack both fields in one word. Other layouts
// keep their own descriptor and ID addressing.
static inline uint2 dory2_g32_entry(device const uchar* row, Dory2G32IDs ids, uint group) {
#ifdef DORY2_G32_SIX_DIRECT
    const uint bit = 20u * (group >> 4u);
    const uint word_index = bit >> 5u;
    const uint shift = bit & 31u;
    uint packed = ids[word_index] >> shift;
    if (shift > 12u) packed |= ids[word_index + 1u] << (32u - shift);
    const uint entry = packed & 0xfffffu;
    return uint2(entry & 0xfffu, (entry >> 12u) & 0x7fu);
#elif defined(DORY2_G32_SIX_LAG)
    const uint word = uint(row[48u + 2u * group]) | (uint(row[49u + 2u * group]) << 8u);
    const uint count = ids.w >> 18u;
    uint id;
    if ((row[247u] & 128u) != 0u) {
        if (group < 80u) {
            uint lag = word >> 12u;
            if (count == 80u && lag == 0u && group + 16u > (uint(row[247u]) & 127u)) lag = 16u;
            id = group + lag;
        } else {
            const uint slot = group - 80u;
            const ulong packed_high = *reinterpret_cast<device const ulong*>(row + 240u);
            const uint high = uint((packed_high >> (3u * slot)) & 7u);
            id = (high << 4u) | (word >> 12u);
        }
    } else {
        const uint cuts = *reinterpret_cast<device const uint*>(row + 240u);
        const uint high = dory2_g32_transition_high(group, cuts, uint(row[244u]), count);
        id = (high << 4u) | (word >> 12u);
    }
    return uint2(word & 4095u, id);
#else
#ifdef DORY2_G32_STRIPE
    const uint wave = group >> 4u;
    const uint pair = wave < 2u ? ids.x : (wave < 4u ? ids.y : ids.z);
    const uint word = (pair >> (16u * (wave & 1u))) & 65535u;
#if defined(DORY2_G32_TRANSITION) && !defined(DORY2_G32_SIX_FOLD)
    const uint high = dory2_g32_transition_high(group, ids.w, uint(row[244u]), uint(row[245u]));
#else
    const uint high = (ids.w >> (3u * wave)) & 7u;
#endif
    const uint id = (high << 4u) | (word >> 12u);
#ifdef DORY2_G32_SIX_MASK
    return uint2(word & 4095u, id + (wave < 5u ? ids.w >> 25u : 0u));
#else
    return uint2(word & 4095u, id);
#endif
#elif defined(DORY2_G32_DENSE)
#ifdef DORY2_G32_ROUTES
    const uint entry = dory2_g32_route_entry(ids, group);
#else
    const uint entry = ids[group];
#endif
    return uint2(entry & 4095u, entry >> 12u);
#else
    const uint desc = dory2_g32_compact_desc(row, group);
    return uint2(desc, dory2_g32_id(row, ids, group, desc));
#endif
#endif
}

static inline uint2 dory2_g32_codes(device const uchar* row, uint group, uint part) {
    return *reinterpret_cast<device const uint2*>(row + DORY2_G32_CODES + 16u * group + 8u * part);
}

#ifdef DORY2_PACKED_G32
// Dot directly from the two packed words. Keep each pair of dot products and
// the final addition in the same FP32 order as the native Six implementation,
// while shortening the lifetime of the four unpacked uchar4 temporaries.
static inline float dory2_g32_packed_q4_dot(uint2 q,
                                             float4 y0, float4 y1,
                                             float4 y2, float4 y3) {
    const float low =
        dot(float4(as_type<uchar4>(q.x & 0x0f0f0f0fu)), y0) +
        dot(float4(as_type<uchar4>(q.y & 0x0f0f0f0fu)), y1);
    const float high =
        dot(float4(as_type<uchar4>((q.x >> 4u) & 0x0f0f0f0fu)), y2) +
        dot(float4(as_type<uchar4>((q.y >> 4u) & 0x0f0f0f0fu)), y3);
    return low + high;
}
#endif

static inline float dory2_g32_linear_term(
    uint2 q, device const float* x, uint part, float2 scales, uint desc, uint id) {
    const uint sc = desc & 63u, mn = (desc >> 6u) & 63u;
    const float d = simd_shuffle(scales.x, ushort(id >> 3u));
    const float dm = simd_shuffle(scales.y, ushort(id >> 3u));
    device const float* y = x + 32u * id + 8u * part;
    const float4 y0 = *reinterpret_cast<device const float4*>(y);
    const float4 y1 = *reinterpret_cast<device const float4*>(y + 4u);
    const float4 y2 = *reinterpret_cast<device const float4*>(y + 16u);
    const float4 y3 = *reinterpret_cast<device const float4*>(y + 20u);
#ifdef DORY2_PACKED_G32
    const float qdot = dory2_g32_packed_q4_dot(q, y0, y1, y2, y3);
#else
#ifdef DORY2_G32_U16
    float4 lo0, lo1, hi0, hi1;
    dory2_g32_linear_word(q.x, lo0, hi0);
    dory2_g32_linear_word(q.y, lo1, hi1);
#else
    const uchar4 lo0 = as_type<uchar4>(q.x & 0x0f0f0f0fu);
    const uchar4 lo1 = as_type<uchar4>(q.y & 0x0f0f0f0fu);
    const uchar4 hi0 = as_type<uchar4>((q.x >> 4u) & 0x0f0f0f0fu);
    const uchar4 hi1 = as_type<uchar4>((q.y >> 4u) & 0x0f0f0f0fu);
#endif
    const float qdot = (dot(float4(lo0), y0) + dot(float4(lo1), y1)) +
                       (dot(float4(hi0), y2) + dot(float4(hi1), y3));
#endif
    const float xsum = (dot(float4(1.f), y0) + dot(float4(1.f), y1)) +
                       (dot(float4(1.f), y2) + dot(float4(1.f), y3));
    return (d * float(sc)) * qdot - (dm * float(mn)) * xsum;
}

static inline float dory2_g32_linear_at(
    device const uchar* row, device const float* x,
    uint group, uint part, float2 scales, uint desc, uint id) {
    return dory2_g32_linear_term(dory2_g32_codes(row, group, part), x, part, scales, desc, id);
}

static inline float dory2_g32_compact_linear(
    device const uchar* row, device const float* x, Dory2G32IDs ids,
    uint group, uint part, float2 scales) {
    const uint2 entry = dory2_g32_entry(row, ids, group);
    const uint desc = entry.x, id = entry.y;
    return dory2_g32_linear_at(row, x, group, part, scales, desc, id);
}

static inline float dory2_g32_compact_gaussian(
    device const uchar* row, device const float* x, Dory2G32IDs ids,
    uint group, uint part, float2 scales) {
    const uint2 entry = dory2_g32_entry(row, ids, group);
    const uint desc = entry.x, id = entry.y;
    const uint sc = desc & 63u, mn = (desc >> 6u) & 63u;
    const float d = simd_shuffle(scales.x, ushort(id >> 3u));
    const uint2 q = *reinterpret_cast<device const uint2*>(row + DORY2_G32_CODES + 16u * group + 8u * part);
#ifdef DORY2_G32_TABLE
    float4 lo0, lo1, hi0, hi1;
    dory2_g32_table_decode(q, lo0, lo1, hi0, hi1);
#else
    const float4 lo0 = dory2_g32_four_centroids(as_type<uchar4>(q.x & 0x0f0f0f0fu));
    const float4 lo1 = dory2_g32_four_centroids(as_type<uchar4>(q.y & 0x0f0f0f0fu));
    const float4 hi0 = dory2_g32_four_centroids(as_type<uchar4>((q.x >> 4u) & 0x0f0f0f0fu));
    const float4 hi1 = dory2_g32_four_centroids(as_type<uchar4>((q.y >> 4u) & 0x0f0f0f0fu));
#endif
    device const float* y = x + 32u * id + 8u * part;
    const float4 y0 = *reinterpret_cast<device const float4*>(y);
    const float4 y1 = *reinterpret_cast<device const float4*>(y + 4u);
    const float4 y2 = *reinterpret_cast<device const float4*>(y + 16u);
    const float4 y3 = *reinterpret_cast<device const float4*>(y + 20u);
    const float qdot = (dot(lo0, y0) + dot(lo1, y1)) + (dot(hi0, y2) + dot(hi1, y3));
    return (d * float(64u * sc + mn)) * qdot;
}

#ifndef DORY2_G32_PALETTE
static inline float dory2_g32_compact_lane(
    device const uchar* row, device const float* x, Dory2G32IDs ids,
    uint lane, uint linear_count, float2 scales) {
    const uint slot = lane / 2u;
    const uint part = lane & 1u;
    float sum = 0.f;
    const uint linear_full = linear_count & ~15u;
    #pragma clang loop unroll(disable)
    for (uint base = 0u; base < linear_full; base += 16u)
        sum += dory2_g32_compact_linear(row, x, ids, base + slot, part, scales);
    if (linear_full != linear_count) {
        const uint index = linear_full + slot;
        const float value = dory2_g32_compact_linear(row, x, ids, min(index, linear_count - 1u), part, scales);
        sum += index < linear_count ? value : 0.f;
    }
    uint gaussian_base = linear_count;
#ifdef DORY2_G32_STRIPE
    // This reference loop consumes Gaussian ranks instead of physical waves.
#ifdef DORY2_G32_SIX_DIRECT
    ids = dory2_g32_six_direct_record(row, (linear_count + slot) & 15u);
#else
    ids = dory2_g32_stripe_record(row, (linear_count + slot) & 15u, lane);
#endif
#endif
    #pragma clang loop unroll(disable)
    for (; gaussian_base + 16u <= 96u; gaussian_base += 16u)
        sum += dory2_g32_compact_gaussian(row, x, ids, gaussian_base + slot, part, scales);
    if (gaussian_base != 96u) {
        const uint index = gaussian_base + slot;
        const float value = dory2_g32_compact_gaussian(row, x, ids, min(index, 95u), part, scales);
        sum += index < 96u ? value : 0.f;
    }
    return sum;
}
#endif

#if !defined(DORY2_G32_WIDE) && !defined(DORY2_G32_DIRECT) && !defined(DORY2_G32_DENSE)
// Dispatch {N,6144,1} threadgroups of {64,1,1} threads on 32-lane SIMD groups.
// Each SIMD group uses its own 96-entry table and synchronizes only its lanes.
kernel void dory2_g32_compact_up(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint ids[2][96];
    const uint token = group.x;
    const uint row_index = group.y * 2u + uint(simd);
    device const uchar* row = weights + size_t(row_index) * 1744u;
    const uint linear_count = uint(row[60]);
    dory2_g32_compact_scatter(row, ids[simd], uint(lane), linear_count);
    // Lanes 0..11 decode the scale pairs once. Every dot then fetches
    // its original block's scales by SIMD shuffle, including tail lanes.
    const uint header = reinterpret_cast<device const uint*>(row)[min(uint(lane), 11u)];
    const float2 scales = float2(dory2_g32_half(ushort(header & 0x7fffu)),
                                 dory2_g32_half(ushort(header >> 16u)));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float partial = dory2_g32_compact_lane(
        row, input + size_t(token) * 3072u, ids[simd], uint(lane), linear_count, scales);
    const float total = simd_sum(partial);
    if (lane == 0u) {
        const float v = max(total, 0.f);
        output[size_t(token) * 12288u + row_index] = v * v;
    }
}
#endif
