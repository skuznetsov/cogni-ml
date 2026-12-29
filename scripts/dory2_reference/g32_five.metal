// Append after g32_trial.metal and g32_compact.metal.
// The 80..95 case has five full linear waves and at most one tail per codec.
#ifdef DORY2_G32_PAIRED
// Decode one physical tail slot. Scale shuffles execute in all lanes.
static inline float dory2_g32_tail_slot(
    device const uchar* row, device const float* x, Dory2G32IDs ids,
    uint group, uint part, float2 scales, bool linear) {
#ifdef DORY2_G32_DIRECT
    const uint desc = dory2_g32_compact_desc(row, group);
    const uint id = uint(row[240u + group - 80u]) & 127u;
#else
    const uint2 entry = dory2_g32_entry(row, ids, group);
    const uint desc = entry.x, id = entry.y;
#endif
    const uint sc = desc & 63u, mn = (desc >> 6u) & 63u;
    const float d = simd_shuffle(scales.x, ushort(id >> 3u));
    const float dm = simd_shuffle(scales.y, ushort(id >> 3u));
    const uint2 q = *reinterpret_cast<device const uint2*>(row + DORY2_G32_CODES + 16u * group + 8u * part);
    device const float* y = x + 32u * id + 8u * part;
    const float4 y0 = *reinterpret_cast<device const float4*>(y);
    const float4 y1 = *reinterpret_cast<device const float4*>(y + 4u);
    const float4 y2 = *reinterpret_cast<device const float4*>(y + 16u);
    const float4 y3 = *reinterpret_cast<device const float4*>(y + 20u);
#ifdef DORY2_PACKED_G32
    if (linear) {
        const float qdot = dory2_g32_packed_q4_dot(q, y0, y1, y2, y3);
        const float xsum = (dot(float4(1.f), y0) + dot(float4(1.f), y1)) +
                           (dot(float4(1.f), y2) + dot(float4(1.f), y3));
        return (d * float(sc)) * qdot - (dm * float(mn)) * xsum;
    }
#endif
    float4 lo0, lo1, hi0, hi1;
    if (linear) {
        dory2_g32_linear_word(q.x, lo0, hi0);
        dory2_g32_linear_word(q.y, lo1, hi1);
    } else {
        dory2_g32_table_decode(q, lo0, lo1, hi0, hi1);
    }
    const float qdot = (dot(lo0, y0) + dot(lo1, y1)) + (dot(hi0, y2) + dot(hi1, y3));
    if (!linear) return (d * float(64u * sc + mn)) * qdot;
    const float xsum = (dot(float4(1.f), y0) + dot(float4(1.f), y1)) +
                       (dot(float4(1.f), y2) + dot(float4(1.f), y3));
    return (d * float(sc)) * qdot - (dm * float(mn)) * xsum;
}
#endif

static inline float dory2_g32_five_lane(
    device const uchar* row, device const float* x, Dory2G32IDs ids,
    uint lane, uint linear_count, float2 scales) {
#ifdef DORY2_G32_STREAM
    // Issue exactly six physical waves even when neither codec ends on
    // a wave boundary. Full linear waves precede one mixed wave, unless
    // the row is entirely linear.
#ifdef DORY2_G32_FINAL_WAVE
    // A fully linear row can use all 16 slots of the paired tail.
    // Capping the prefix makes the sixth unrolled body unreachable.
    const uint full = min(linear_count & ~15u, 80u);
#else
    const uint full = linear_count & ~15u;
#endif
#ifdef DORY2_G32_ROUTES
    // Each wave stays inside one aligned 16-group span, including
    // the rotation of the final Gaussian waves.
    ids.aligned_wave = true;
#endif
#else
#ifdef DORY2_G32_DIRECT
    if (!ids.hot)
#else
    if (linear_count < 80u || linear_count > 95u)
#endif
        return dory2_g32_compact_lane(row, x, ids, lane, linear_count, scales);
    const uint full = 80u;
#endif

    const uint slot = lane / 2u, part = lane & 1u;
    float sum = 0.f;
#ifdef DORY2_G32_SIX
    // One Stripe record covers six waves. Keep the trip count fixed so
    // the backend can use constant word offsets and ID shifts. The guard
    // is uniform across the SIMD group. Make the 16-slot bound explicit
    // so even AIR passes without a known SIMD width can fold the wave.
    const uint stripe_slot = slot & 15u;
#ifdef DORY2_G32_READ_AHEAD
    // Every Stripe row has six complete physical waves, even when a wave
    // holds Gaussian codes. These reads need neither the ID nor the codec.
    uint2 codes[6];
    #pragma clang loop unroll(full)
    for (uint wave = 0u; wave < 6u; ++wave) {
        codes[wave] = dory2_g32_codes(row, wave * 16u + stripe_slot, part);
    }
#endif
    #pragma clang loop unroll(full)
    for (uint wave = 0u; wave < 6u; ++wave) {
        if (full >= (wave + 1u) * 16u) {
            const uint group = wave * 16u + stripe_slot;
#ifdef DORY2_G32_READ_AHEAD
            const uint2 entry = dory2_g32_entry(row, ids, group);
            sum += dory2_g32_linear_term(codes[wave], x, part, scales, entry.x, entry.y);
#else
            sum += dory2_g32_compact_linear(row, x, ids, group, part, scales);
#endif
        }
#ifdef DORY2_G32_FINAL_WAVE
        else break;
#endif
    }
#else
    #pragma clang loop unroll(disable)
    for (uint base = 0u; base < full; base += 16u) {
#ifdef DORY2_G32_DIRECT
        // Here every ID fits in the descriptor. Keep the prefix decoder
        // out of the five full waves, including rows with 96 linear groups.
        const uint group = base + slot;
        const uint desc = dory2_g32_compact_desc(row, group);
        sum += dory2_g32_linear_at(row, x, group, part, scales, desc, group + (desc >> 12u));
#else
        sum += dory2_g32_compact_linear(row, x, ids, base + slot, part, scales);
#endif
    }
#endif

    // Decode in physical stream order. Move only the completed Gaussian
    // result so that the original lanes still add both terms in order.
#ifdef DORY2_G32_STREAM
    if (full == 96u) return sum;
#endif
    const uint g = full + slot;
    const uint r = linear_count - full;
#ifdef DORY2_G32_PAIRED
    const float value = dory2_g32_tail_slot(row, x, ids, g, part, scales, slot < r);
#if defined(DORY2_G32_DIRECT) || defined(DORY2_G32_FINAL_WAVE)
    if (r == 16u) return sum + value;
#endif
    const float shifted = simd_shuffle(value, ushort((lane + 2u * r) & 31u));
    if (r != 0u) sum += slot < r ? value : 0.f;
#else
    const float a = dory2_g32_compact_linear(row, x, ids, g, part, scales);
    const float b = dory2_g32_compact_gaussian(row, x, ids, g, part, scales);
    const float shifted = simd_shuffle(b, ushort((lane + 2u * r) & 31u));
    if (r != 0u) sum += slot < r ? a : 0.f;
#endif
#ifdef DORY2_G32_STREAM
    // Gaussian rank zero starts at physical slot r. The first 16-r
    // ranks arrive via shuffle. Every subsequent wave supplies exactly
    // one term per lane using the same rotation, keeping both parts and
    // the original addition order. Pad only the final incomplete rank.
    if (slot + r < 16u) sum += shifted;
    #pragma clang loop unroll(disable)
    for (uint base = full + 16u; base < 96u; base += 16u) {
#ifdef DORY2_G32_STRIPE
        // Keep reading the resident slot. Rotate the term back to its rank.
        const float term = dory2_g32_compact_gaussian(row, x, ids, base + slot, part, scales);
        sum += simd_shuffle(term, ushort((lane + r * 2u) & 31u));
#else
        const uint group = base + ((slot + r) & 15u);
        sum += dory2_g32_compact_gaussian(row, x, ids, group, part, scales);
#endif
    }
    if (slot + r >= 16u) sum += 0.f;
#else
    sum += slot + r < 16u ? shifted : 0.f;
#endif
    return sum;
}

#ifdef DORY2_G32_PAIRED
// Validated half headers are finite. Bit 15 tags a Gaussian block and
// must be cleared before converting the two scales together. Keep the
// integer decoder for subnormals and signed zeros in either component.
static inline float2 dory2_g32_paired_scales(uint header, uint linear_count) {
    const uint bits = header & 0xffff7fffu;
    const ushort2 exponents = as_type<ushort2>(bits) & ushort2(0x7c00u);
    if (linear_count >= 80u && linear_count <= 95u && all(exponents != ushort2(0u)))
        return float2(as_type<half2>(bits));
    return float2(dory2_g32_half(ushort(bits)), dory2_g32_half(ushort(bits >> 16u)));
}

#ifdef DORY2_G32_DIRECT
kernel void dory2_g32_direct_up(
#elif defined(DORY2_G32_ROUTES)
kernel void dory2_g32_routes_up(
#elif defined(DORY2_G32_FOLD)
kernel void dory2_g32_fold_up(
#elif defined(DORY2_G32_PRIME)
kernel void dory2_g32_prime_up(
#elif defined(DORY2_G32_SIX_FOLD)
kernel void dory2_g32_six_up(
#elif defined(DORY2_G32_TRANSITION)
kernel void dory2_g32_transition_up(
#elif defined(DORY2_G32_DENSE)
kernel void dory2_g32_dense_up(
#elif defined(DORY2_G32_PALETTE)
kernel void dory2_g32_palette_up(
#elif defined(DORY2_G32_SIX)
kernel void dory2_g32_six_up(
#elif defined(DORY2_G32_STRIPE)
kernel void dory2_g32_stripe_up(
#elif defined(DORY2_G32_MANTISSA)
kernel void dory2_g32_mantissa_up(
#elif defined(DORY2_G32_SHIFT)
kernel void dory2_g32_shift_up(
#elif defined(DORY2_G32_STREAM)
kernel void dory2_g32_stream_up(
#elif defined(DORY2_G32_WIDE)
kernel void dory2_g32_wide_up(
#else
kernel void dory2_g32_paired_up(
#endif
#elif defined(DORY2_G32_U16)
kernel void dory2_g32_u16_up(
#elif defined(DORY2_G32_TABLE)
kernel void dory2_g32_table_up(
#else
kernel void dory2_g32_five_up(
#endif
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]
#ifdef DORY2_G32_PRIME
    , uint3 grid [[threadgroups_per_grid]]
#endif
    ) {
#ifdef DORY2_G32_SIX_TRIO
#if !defined(DORY2_G32_SIX) || !defined(DORY2_G32_STRIPE) || defined(DORY2_G32_TRANSITION) || \
    defined(DORY2_G32_SIX_DIRECT) || defined(DORY2_G32_SIX_LAG) || defined(DORY2_G32_SIX_MASK)
#error "Three SIMD groups require Six Stripe without per-group scratch arrays"
#endif
    constexpr uint rows_per_group = 3u;
#else
    constexpr uint rows_per_group = 2u;
#endif
    const uint token = group.x, row_index = group.y * rows_per_group + uint(simd);
#ifdef DORY2_G32_DIRECT
    device const uchar* row = weights + size_t(row_index) * 1792u;
    const Dory2G32IDs ids = dory2_g32_direct_ids(row);
    const uint linear_count = ids.linear_count;
#elif defined(DORY2_G32_SIX_DIRECT)
    device const uchar* row = weights + size_t(row_index) * 1840u;
    const Dory2G32IDs ids = dory2_g32_six_direct_record(row, uint(lane) >> 1u);
    const uint linear_count = (ids.w >> 24u) & 127u;
#elif defined(DORY2_G32_SIX_LAG)
    device const uchar* row = weights + size_t(row_index) * 1784u;
    const Dory2G32IDs ids = dory2_g32_stripe_record(row, uint(lane) >> 1u, uint(lane));
    const uint linear_count = ids.w >> 18u;
#elif defined(DORY2_G32_SIX_MASK)
    device const uchar* row = weights + size_t(row_index) * 1792u;
    const Dory2G32IDs ids = dory2_g32_stripe_record(row, uint(lane) >> 1u, uint(lane));
    const uint linear_count = (ids.w >> 18u) & 127u;
#elif defined(DORY2_G32_TRANSITION)
    device const uchar* row = weights + size_t(row_index) * 1784u;
    const Dory2G32IDs ids = dory2_g32_stripe_record(row, uint(lane) >> 1u, uint(lane));
#ifdef DORY2_G32_SIX_FOLD
    const uint linear_count = ids.w >> 18u;
#else
    const uint linear_count = uint(row[245u]);
#endif
#elif defined(DORY2_G32_PALETTE)
    device const uchar* row = weights + 2048u + size_t(row_index) * 1792u;
    const Dory2G32IDs ids = dory2_g32_palette_record(weights, row, uint(lane) >> 1u);
    const uint linear_count = simd_shuffle(ids.w, 0u) >> 18u;
#elif defined(DORY2_G32_STRIPE)
    device const uchar* row = weights + size_t(row_index) * 1840u;
    const Dory2G32IDs ids = dory2_g32_stripe_record(row, uint(lane) >> 1u, uint(lane));
    const uint linear_count = ids.w >> 18u;
#elif defined(DORY2_G32_WIDE)
    device const uchar* row = weights + size_t(row_index) * 1872u;
    const uint linear_count = (uint(row[145]) >> 4u) | (uint(row[147]) & 240u);
    Dory2G32IDs ids = row + 48u;
#elif defined(DORY2_G32_ROUTES)
    device const uchar* row = weights + size_t(row_index) * 1728u;
    const Dory2G32IDs ids = dory2_g32_dense_routes(row, uint(lane));
    const uint linear_count = ids.linear_count;
#elif defined(DORY2_G32_DENSE)
    threadgroup uint entries[2][96];
    device const uchar* row = weights + size_t(row_index) * 1728u;
#ifdef DORY2_G32_PRIME
    const uint offsets = dory2_g32_prime_offsets(weights, size_t(grid.y) * 2u, row_index);
#else
    const uint offsets = 0u;
#endif
    const uint linear_count = dory2_g32_dense_scatter(row, entries[simd], uint(lane), offsets);
    Dory2G32IDs ids = entries[simd];
#else
    threadgroup uint indices[2][96];
    device const uchar* row = weights + size_t(row_index) * 1744u;
    const uint linear_count = uint(row[60]);
    dory2_g32_compact_scatter(row, indices[simd], uint(lane), linear_count);
    Dory2G32IDs ids = indices[simd];
#endif
    const uint header = reinterpret_cast<device const uint*>(row)[min(uint(lane), 11u)];
#ifdef DORY2_G32_PAIRED
    const float2 scales = dory2_g32_paired_scales(header, linear_count);
#else
    const float2 scales = float2(dory2_g32_half(ushort(header & 0x7fffu)),
                                 dory2_g32_half(ushort(header >> 16u)));
#endif
#if !defined(DORY2_G32_WIDE) && !defined(DORY2_G32_DIRECT) && !defined(DORY2_G32_ROUTES) && !defined(DORY2_G32_SIX_DIRECT)
    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
    const float partial = dory2_g32_five_lane(
        row, input + size_t(token) * 3072u, ids, uint(lane), linear_count, scales);
    const float total = simd_sum(partial);
    if (lane == 0u) {
        const float v = max(total, 0.f);
        output[size_t(token) * 12288u + row_index] = v * v;
    }
}
