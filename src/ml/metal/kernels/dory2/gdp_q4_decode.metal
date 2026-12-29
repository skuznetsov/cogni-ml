// Standalone projection probes use the original four-row threadgroups.
#ifndef DORY2_UP_Q4_ROWS
#define DORY2_UP_Q4_ROWS 2
#endif
#ifndef DORY2_GDP_Q4_ROWS
#define DORY2_GDP_Q4_ROWS 2
#endif
#if defined(DORY2_SHORT_UP) || defined(DORY2_SHORT_GDP)
#define DORY2_SHORT_Q4_ROW_BYTES 1712u

// The exponent and descriptor streams are byte-aligned. Even the final
// four-byte window of either stream stays inside this 1712-byte row.
static inline uint dory2_short_bits(device const uchar* row, uint bit) {
    const auto p = reinterpret_cast<device const packed_uchar4*>(row + (bit >> 3u));
    return as_type<uint>(uchar4(*p)) >> (bit & 7u);
}

// An eight-element vector omits its first 63. Only the two pairs consumed
// by this lane are needed. The first window includes three ignored bits
// from the preceding code/descriptor when the requested pair starts at 0.
static inline ushort dory2_short_pair(device const uchar* row, uint bit, uint tag, uint i) {
    const uint index = tag & 7u;
    const uint w = dory2_short_bits(row, bit + 6u * i - 3u);
    const uint lo = i == index ? 63u : (w >> (i < index ? 6u : 0u)) & 63u;
    const uint hi = i + 1u == index ? 63u : (w >> (i + 1u < index ? 12u : 6u)) & 63u;
    // Index 7 and first retained value 63 cannot be a canonical maximum.
    return (tag & 511u) == 511u ? 0u : ushort(lo | (hi << 8u));
}

static inline uint4 dory2_short_q4_header(device const uchar* row, uint block, uint iq) {
    const uint bases = uint(row[1710u]);
    const uint pair = dory2_short_bits(row, 1671u * 8u + block * 26u);
    const uint d = (pair & 8191u) + ((bases & 15u) << 10u);
    const uint dmin = ((pair >> 13u) & 8191u) + ((bases >> 4u) << 10u);
    const uint s = 1536u * 8u + block * 90u, m = s + 45u;
    const uint st = dory2_short_bits(row, s), mt = dory2_short_bits(row, m);
    const uint i = 2u * iq;
    return uint4(d | (dmin << 16u),
                 uint(dory2_short_pair(row, s, st, i)) | (uint(dory2_short_pair(row, s, st, i + 4u)) << 16u),
                 uint(dory2_short_pair(row, m, mt, i)) | (uint(dory2_short_pair(row, m, mt, i + 4u)) << 16u), 0u);
}
#endif
#if defined(DORY2_GDP_MIXED_FAST) && (defined(DORY2_GDP_PLANE) || defined(DORY2_GDP_SLIM))
#error "Mixed GDP needs native Q6_K V weights"
#endif
#if defined(DORY2_GDP_SLIM_SIMD) && !defined(DORY2_GDP_SLIM)
#error "SIMD GDP metadata requires the slim Q6_K V layout"
#endif
#if defined(DORY2_GDP_Q4_UNIFORM) && (defined(DORY2_GDP_Q4_HEADER_BCAST) || \
    defined(DORY2_WAVE_GDP) || defined(DORY2_GDP_COMPACT) || defined(DORY2_ZIP_GDP) || \
    defined(DORY2_PAIR_GDP) || DORY2_GDP_Q4_ROWS != 2)
#error "Dory2 uniform GDP Q4 requires native two-row Q4 without alternate load schedules"
#endif
#if defined(DORY2_WAVE_GDP) && defined(DORY2_GDP_COMPACT)
#error "Dory2 GDP wave and compact Q4 layouts are mutually exclusive"
#endif
#if defined(DORY2_SHORT_UP) && (defined(DORY2_WAVE_UP) || defined(DORY2_ZIP_UP) || defined(DORY2_PAIR_UP))
#error "Dory2 short FFN up cannot share another Q4 row layout"
#endif
#if defined(DORY2_SHORT_GDP) && (defined(DORY2_WAVE_GDP) || defined(DORY2_ZIP_GDP) || defined(DORY2_PAIR_GDP) || defined(DORY2_GDP_COMPACT))
#error "Dory2 short GDP cannot share another Q4 row layout"
#endif
#if defined(DORY2_SOLO_GDP) && defined(DORY2_GDP_QUAD)
#error "Dory2 solo GDP and quad GDP dispatches are mutually exclusive"
#endif
#if defined(DORY2_UP_TRIO) && defined(DORY2_UP_QUAD)
#error "Dory2 FFN up trio and quad dispatches are mutually exclusive"
#endif
#if (defined(DORY2_UP_TRIO) || defined(DORY2_UP_QUAD)) && \
    (defined(DORY2_SOLO_UP) || defined(DORY2_WAVE_UP) || defined(DORY2_ZIP_UP) || \
     defined(DORY2_SHORT_UP) || defined(DORY2_DIRECT_UP) || DORY2_UP_Q4_ROWS != 2)
#error "Dory2 FFN up trio/quad needs native two-row Q4 without another up schedule"
#endif

#if defined(DORY2_DOT_Q4) && (defined(DORY2_BYTE_Q4) || defined(DORY2_REUSE_Q4))
#error "Dory2 half-widened Q4 and byte/reuse Q4 are mutually exclusive"
#endif
#if defined(DORY2_PACKED_Q4) && (defined(DORY2_DOT_Q4) || defined(DORY2_BYTE_Q4) || defined(DORY2_REUSE_Q4))
#error "Dory2 ushort-vector Q4 and half/byte/reuse Q4 are mutually exclusive"
#endif
#if defined(DORY2_ZIP_UP) && (defined(DORY2_WAVE_UP) || defined(DORY2_PAIR_UP) || DORY2_UP_Q4_ROWS != 2)
#error "Dory2 zip up requires the native two-row projection"
#endif
#if defined(DORY2_ZIP_GDP) && (defined(DORY2_WAVE_GDP) || defined(DORY2_PAIR_GDP) || defined(DORY2_GDP_COMPACT) || DORY2_GDP_Q4_ROWS != 2)
#error "Dory2 zip GDP requires the native two-row projection"
#endif
#if (defined(DORY2_ZIP_UP) || defined(DORY2_ZIP_GDP)) && (defined(DORY2_BYTE_Q4) || defined(DORY2_REUSE_Q4) || defined(DORY2_DOT_Q4))
#error "Dory2 zip Q4 uses the original packed dot"
#endif

#ifdef DORY2_DOT_Q4
// Each masked ushort is exactly representable in half: the maximum is
// 0xf000 (61440), and the low zero bits cover the half mantissa spacing.
// Keep the FP32 dot additions and the caller's compensations unchanged.
static inline float4 dory2_q4_dot_half(uint2 bits, thread const float* y) {
    const half4 a = half4(as_type<ushort4>(bits & 0x000f000fu));
    const half4 b = half4(as_type<ushort4>(bits & 0x0f000f00u));
    const half4 c = half4(as_type<ushort4>(bits & 0x00f000f0u));
    const half4 d = half4(as_type<ushort4>(bits & 0xf000f000u));
    float4 acc = 0.f;
    FOR_UNROLL for (short i = 0; i < 4; ++i) {
        acc[0] += y[2*i + 0] * float(a[i]);
        acc[1] += y[2*i + 1] * float(b[i]);
        acc[2] += y[2*i + 8] * float(c[i]);
        acc[3] += y[2*i + 9] * float(d[i]);
    }
    return acc;
}
#endif

#if defined(DORY2_PAIR_UP) || defined(DORY2_PAIR_GDP)
// Load both native rows before consuming the input or starting either dot.
// Each row retains the original Q4_K header and two code slices.
struct Dory2Q4PairBlock {
    uint4 header;
    uint2 q1;
    uint2 q2;
};

static inline Dory2Q4PairBlock dory2_q4_pair_load(device const uchar* p, uint lane) {
    Dory2Q4PairBlock block;
    block.header = *reinterpret_cast<device const uint4*>(p);
    block.q1 = *reinterpret_cast<device const uint2*>(p + 16u + (lane % 8u) * 8u);
    block.q2 = *reinterpret_cast<device const uint2*>(p + 80u + (lane % 8u) * 8u);
    return block;
}
#endif

#if defined(DORY2_BYTE_Q4) || defined(DORY2_REUSE_Q4)
// Each step handles one word of four codes, in the same order as
// q4k_dot_packed. Byte mode converts unscaled nibbles directly to FP32;
// restore the packed dot's powers of two after the four additions.
static inline void dory2_q4_dot_step(thread float4& acc, uint2 bits, short i, float4 y) {
    const uint word = bits[uint(i) >> 1u] >> ((uint(i) & 1u) * 16u);
#ifdef DORY2_BYTE_Q4
    const uchar2 bytes = uchar2(uchar(word), uchar(word >> 8u));
    const float2 lo = float2(bytes & uchar2(15));
    const float2 hi = float2(bytes >> uchar2(4));
    acc[0] += y[0] * lo[0];
    acc[1] += y[1] * lo[1];
    acc[2] += y[2] * hi[0];
    acc[3] += y[3] * hi[1];
#else
    acc[0] += y[0] * float(word & 0x000fu);
    acc[1] += y[1] * float(word & 0x0f00u);
    acc[2] += y[2] * float(word & 0x00f0u);
    acc[3] += y[3] * float(word & 0xf000u);
#endif
}
#ifdef DORY2_BYTE_Q4
// Multiplication by powers of two is exact for the normal-range activations
// and sums used by Dory. Keep the original per-component addition order.
static inline float4 dory2_q4_restore_packed_scale(float4 acc) {
    return acc * float4(1.f, 256.f, 16.f, 4096.f);
}
static inline float4 dory2_q4_dot_byte(uint2 bits, thread const float* y) {
    float4 acc = 0.f;
    FOR_UNROLL for (short i = 0; i < 4; ++i) {
        dory2_q4_dot_step(acc, bits, i, float4(y[2*i], y[2*i+1], y[2*i+8], y[2*i+9]));
    }
    return dory2_q4_restore_packed_scale(acc);
}
#endif
#endif

// Four octets visit four 256-value Q4_K blocks per iteration. Reuse the
// same input fragment and minima sums across Rows independent reductions.
// Match the FP32 expression and lane order of simd_mv_q4k_f32_impl.
template<bool Relu2, uint Width, bool Grouped = false, short Rows = 2,
         bool Residual = false, bool Gated = false, bool Indexed = false>
static inline void dory2_q4_fixed(
    device const uchar* weights, device const float* x, device float* out,
    device const float* gate,
    uint group, ushort lane, ushort simd, device const uint* logical_ids = nullptr) {
    static_assert(Width % 1024u == 0u, "Q4_K waves require four complete blocks");
#if defined(DORY2_ZIP_UP) || defined(DORY2_ZIP_GDP)
    // A zip pair contains three waves; each wave holds both rows' code
    // planes and their original headers. Other projections keep their layout.
    constexpr bool use_zip = Width == 3072u && Rows == 2 && (false
#ifdef DORY2_ZIP_UP
        || (Relu2 && !Grouped)
#endif
#ifdef DORY2_ZIP_GDP
        || Grouped
#endif
    );
#endif
#ifdef DORY2_GDP_Q4_HEADER_BCAST
    // Eight lanes share two native Q4_K headers. Each lane fetches one
    // word for its row before the two reductions consume the same registers.
    constexpr bool use_header_broadcast = Grouped && Width == 3072u && Rows == 2;
#endif
#if defined(DORY2_PAIR_UP) || defined(DORY2_PAIR_GDP)
    // Packed layouts keep their own addressing. Pair scheduling is native-only.
    constexpr bool use_pair = Width == 3072u && Rows == 2 && (false
#if defined(DORY2_PAIR_UP) && !defined(DORY2_WAVE_UP)
        || (Relu2 && !Grouped)
#endif
#if defined(DORY2_PAIR_GDP) && !defined(DORY2_WAVE_GDP) && !defined(DORY2_GDP_COMPACT)
        || Grouped
#endif
    );
#endif
#if defined(DORY2_BYTE_Q4) || defined(DORY2_REUSE_Q4)
    // Packed wave/compact layouts retain their existing paths.
#ifdef DORY2_WAVE_UP
    constexpr bool native_up = false;
#else
    constexpr bool native_up = Relu2 && !Grouped;
#endif
#if defined(DORY2_WAVE_GDP) || defined(DORY2_GDP_COMPACT)
    constexpr bool native_gdp = false;
#else
    constexpr bool native_gdp = Grouped;
#endif
    constexpr bool use_native_q4 = Width == 3072u && Rows == 2 && (native_up || native_gdp);
#endif
#ifdef DORY2_DOT_Q4
    // Only native Q4 input projections use half widening. Packed layouts
    // and the generic/FFN-down paths retain the original dot.
    constexpr bool use_half_dot = Width == 3072u && (false
#if !defined(DORY2_WAVE_UP)
        || (Relu2 && !Grouped)
#endif
#if !defined(DORY2_WAVE_GDP) && !defined(DORY2_GDP_COMPACT)
        || Grouped
#endif
    );
#endif
#if defined(DORY2_UP_TRIO) || defined(DORY2_UP_QUAD)
#ifdef DORY2_UP_TRIO
    constexpr uint up_simd_groups = 3u;
#else
    constexpr uint up_simd_groups = 4u;
#endif
    constexpr bool use_up_group_schedule = Relu2 && Width == 3072u && !Grouped && Rows == 2;
    const uint first_row = use_up_group_schedule
        ? group * (up_simd_groups * 2u) + uint(simd) * 2u
        : (group * 2u + uint(simd)) * Rows;
#else
    const uint first_row = (group * 2u + uint(simd)) * Rows;
#endif
    const uint ix = uint(lane) / 8u;
    const uint iq = (uint(lane) % 8u) / 4u;
    const uint ir = uint(lane) % 4u;
#if defined(DORY2_SHORT_UP) || defined(DORY2_SHORT_GDP)
    constexpr bool use_short = Width == 3072u && (false
#ifdef DORY2_SHORT_UP
        || (Relu2 && !Grouped)
#endif
#ifdef DORY2_SHORT_GDP
        || Grouped
#endif
    );
    constexpr uint row_bytes = use_short ? DORY2_SHORT_Q4_ROW_BYTES : (Width / 256u) * 144u;
#else
    constexpr uint row_bytes = (Width / 256u) * 144u;
#endif
#ifdef DORY2_DIRECT_LOAD
    constexpr bool use_direct = Width == 3072u && (false
#ifdef DORY2_DIRECT_UP
        || (Relu2 && !Grouped)
#endif
#ifdef DORY2_DIRECT_GDP
        || Grouped
#endif
    );
#endif
#ifdef DORY2_COLUMN_Q4
    static_assert(!use_direct || Rows == 2, "Column Q4_K requires paired rows");
    uint column_high[Rows] = {};
    if (use_direct) {
        // first_row is a multiple of Rows. Each high word covers all waves.
        device const uchar* pair = weights + first_row * DORY2_DIRECT_ROW_BYTES;
        FOR_UNROLL for (short row = 0; row < Rows; ++row) {
            column_high[row] = dory2_q4_column_high_word(pair, uint(row), ix);
        }
    }
#endif
    device const float* y4 = x + ix * 256u + 64u * iq + 8u * ir;
    float yl[16], yh[16];
    float sumf[Rows] = {};
    for (uint wave = 0u; wave < Width / 1024u; ++wave) {
#if defined(DORY2_ZIP_UP) || defined(DORY2_ZIP_GDP)
        uint4 zip_lo = 0u, zip_hi = 0u;
        if (use_zip) {
            // The low and high records each hold eight bytes per row.
            // Load each record once for both rows before consuming x.
            device const uchar* p = weights + first_row * 1728u + wave * 1152u;
            zip_lo = *reinterpret_cast<device const uint4*>(p + uint(lane) * 16u);
            zip_hi = *reinterpret_cast<device const uint4*>(p + 512u + uint(lane) * 16u);
        }
#endif
#if defined(DORY2_PAIR_UP) || defined(DORY2_PAIR_GDP)
        Dory2Q4PairBlock pair[2];
        if (use_pair) {
            device const uchar* p = weights + first_row * row_bytes + (wave * 4u + ix) * 144u;
            pair[0] = dory2_q4_pair_load(p, uint(lane));
            pair[1] = dory2_q4_pair_load(p + row_bytes, uint(lane));
        }
#endif
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
#ifdef DORY2_REUSE_Q4
        float4 streamed1[2], streamed2[2];
        if (use_native_q4) {
            const uint block = wave * 4u + ix;
            // When the row pair was prefetched, consume its exact code words.
            uint2 q1[2], q2[2];
            FOR_UNROLL for (short row = 0; row < 2; ++row) {
                device const uchar* p = weights + (first_row + uint(row)) * row_bytes + block * 144u;
                q1[row] =
#if defined(DORY2_PAIR_UP) || defined(DORY2_PAIR_GDP)
                    use_pair ? pair[row].q1 :
#endif
                    *reinterpret_cast<device const uint2*>(p + 16u + (uint(lane) % 8u) * 8u);
                q2[row] =
#if defined(DORY2_PAIR_UP) || defined(DORY2_PAIR_GDP)
                    use_pair ? pair[row].q2 :
#endif
                    *reinterpret_cast<device const uint2*>(p + 80u + (uint(lane) % 8u) * 8u);
                streamed1[row] = 0.f;
                streamed2[row] = 0.f;
            }
            // Stream one pair from each activation quarter. Both rows consume
            // the same values before the next pair is loaded.
            FOR_UNROLL for (short i = 0; i < 4; ++i) {
                const float a = y4[2*i], b = y4[2*i+1];
                const float c = y4[2*i+32], d = y4[2*i+33];
                const float e = y4[2*i+128], f = y4[2*i+129];
                const float g = y4[2*i+160], h = y4[2*i+161];
                sumy[0] += a; sumy[0] += b;
                sumy[1] += c; sumy[1] += d;
                sumy[2] += e; sumy[2] += f;
                sumy[3] += g; sumy[3] += h;
                FOR_UNROLL for (short row = 0; row < 2; ++row) {
                    dory2_q4_dot_step(streamed1[row], q1[row], i, float4(a, b, c, d));
                    dory2_q4_dot_step(streamed2[row], q2[row], i, float4(e, f, g, h));
                }
            }
#ifdef DORY2_BYTE_Q4
            FOR_UNROLL for (short row = 0; row < 2; ++row) {
                streamed1[row] = dory2_q4_restore_packed_scale(streamed1[row]);
                streamed2[row] = dory2_q4_restore_packed_scale(streamed2[row]);
            }
#endif
        } else
#endif
#ifdef DORY2_GDP_VECX
        if (Grouped) {
            // GDP input rows and lane offsets are 16-byte aligned.
            device const float4* yv = reinterpret_cast<device const float4*>(y4);
            const float4 lo0 = yv[0], lo1 = yv[8], hi0 = yv[32], hi1 = yv[40];
            const float4 lo0b = yv[1], lo1b = yv[9], hi0b = yv[33], hi1b = yv[41];
            FOR_UNROLL for (short i = 0; i < 8; ++i) {
                yl[i+0] = i < 4 ? lo0[i] : lo0b[i-4]; sumy[0] += yl[i+0];
                yl[i+8] = i < 4 ? lo1[i] : lo1b[i-4]; sumy[1] += yl[i+8];
                yh[i+0] = i < 4 ? hi0[i] : hi0b[i-4]; sumy[2] += yh[i+0];
                yh[i+8] = i < 4 ? hi1[i] : hi1b[i-4]; sumy[3] += yh[i+8];
            }
        } else
#endif
        {
            FOR_UNROLL for (short i = 0; i < 8; ++i) {
                yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
                yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
                yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
                yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
            }
        }
#ifdef DORY2_GDP_Q4_HEADER_BCAST
        uint header_word = 0u;
        if (use_header_broadcast) {
            device const uchar* src = weights + (first_row + iq) * row_bytes + (wave * 4u + ix) * 144u;
            header_word = reinterpret_cast<device const uint*>(src)[ir];
        }
#endif
        for (short row = 0; row < Rows; ++row) {
            const uint block = wave * 4u + ix;
            device const uchar* codes;
#ifdef DORY2_DIRECT_LOAD
            uint4 direct_codes;
#endif
            uint4 header;
#if defined(DORY2_WAVE_UP) || defined(DORY2_WAVE_GDP)
            // Three 512-byte code waves followed by the original 12 headers.
            // Only 3072-wide rows in the selected projection use this layout.
            constexpr bool use_wave = Width == 3072u &&
                (false
#ifdef DORY2_WAVE_UP
                 || (Relu2 && !Grouped)
#endif
#ifdef DORY2_WAVE_GDP
                 || Grouped
#endif
                );
            uint4 wave_q;
            if (use_wave) {
                device const uchar* p = weights + (first_row + uint(row)) * 1728u;
                wave_q = *reinterpret_cast<device const uint4*>(p + 16u * (wave * 32u + uint(lane)));
#ifdef DORY2_WAVE_BROADCAST
                // Lanes 0 through 15 each load one of the adjacent header words.
                const uint h = lane < 16u
                    ? *reinterpret_cast<device const uint*>(p + 1536u + 64u * wave + 4u * uint(lane))
                    : 0u;
                const ushort base = ushort(ix * 4u);
                header = uint4(simd_shuffle(h, base), simd_shuffle(h, ushort(base + 1u)),
                               simd_shuffle(h, ushort(base + 2u)), simd_shuffle(h, ushort(base + 3u)));
#else
                header = *reinterpret_cast<device const uint4*>(p + 1536u + 16u * block);
#endif
            } else
#endif
#if defined(DORY2_ZIP_UP) || defined(DORY2_ZIP_GDP)
            if (use_zip) {
                device const uchar* p = weights + first_row * 1728u + wave * 1152u;
                header = *reinterpret_cast<device const uint4*>(p + 1024u + (uint(row) * 4u + ix) * 16u);
            } else
#endif
#if defined(DORY2_PAIR_UP) || defined(DORY2_PAIR_GDP)
            if (use_pair) {
                header = pair[row].header;
            } else
#endif
            {
#ifdef DORY2_DIRECT_LOAD
                if (use_direct) {
#ifdef DORY2_PREFIX_Q4
                    header = DORY2_DIRECT_LOAD(weights, first_row + uint(row), wave, uint(lane), direct_codes);
#elif defined(DORY2_COLUMN_Q4)
                    device const uchar* pair = weights + first_row * DORY2_DIRECT_ROW_BYTES;
                    header = DORY2_DIRECT_LOAD(pair, uint(row), wave, uint(lane),
                                               column_high[row], direct_codes);
#else
                    device const uchar* p = weights + (first_row + uint(row)) * DORY2_DIRECT_ROW_BYTES;
                    uint dh_bits;
                    uint2 pairs;
                    DORY2_DIRECT_LOAD(p, wave, uint(lane), direct_codes, dh_bits, pairs);
                    header = uint4(dh_bits, pairs, 0u);
#endif
                } else
#endif
#if defined(DORY2_SHORT_UP) || defined(DORY2_SHORT_GDP)
                if (use_short) {
                    device const uchar* p = weights + (first_row + uint(row)) * DORY2_SHORT_Q4_ROW_BYTES;
                    header = dory2_short_q4_header(p, block, iq);
                    codes = p + block * 128u;
                } else
#endif
#ifdef DORY2_GDP_COMPACT
                if (Grouped) {
                    device const uchar* p = weights + (first_row + uint(row)) * DORY2_GDP_COMPACT_Q4_ROW_BYTES;
                    header = dory2_gdp_compact_q4_header(p, block);
                    codes = dory2_gdp_compact_q4_codes(p, block);
                } else
#endif
                {
                    device const uchar* p = weights + (first_row + uint(row)) * row_bytes + block * 144u;
#ifdef DORY2_GDP_Q4_HEADER_BCAST
                    if (use_header_broadcast) {
                        const ushort first = ushort(ix * 8u + uint(row) * 4u);
                        header = uint4(simd_shuffle(header_word, first),
                                       simd_shuffle(header_word, ushort(first + 1u)),
                                       simd_shuffle(header_word, ushort(first + 2u)),
                                       simd_shuffle(header_word, ushort(first + 3u)));
                    } else
#endif
                    {
                        header = *reinterpret_cast<device const uint4*>(p);
                    }
                    codes = p + 16u;
                }
            }
            const half2 dh = as_type<half2>(header.x);
            ushort sc16[4];
            thread const uchar* sc8 = (thread const uchar*)sc16;
#if defined(DORY2_DIRECT_LOAD) && !defined(DORY2_COLUMN_Q4) && !defined(DORY2_PREFIX_Q4)
            if (use_direct) {
                sc16[0] = ushort(header.y);
                sc16[1] = ushort(header.y >> 16u);
                sc16[2] = ushort(header.z);
                sc16[3] = ushort(header.z >> 16u);
            } else
#endif
#if defined(DORY2_SHORT_UP) || defined(DORY2_SHORT_GDP)
            if (use_short) {
                sc16[0] = ushort(header.y);
                sc16[1] = ushort(header.z);
                sc16[2] = ushort(header.y >> 16u);
                sc16[3] = ushort(header.z >> 16u);
            } else
#endif
            {
#ifdef DORY2_COLUMN_Q4
                const uint shift = use_direct ? 0u : 16u * iq;
#else
                const uint shift = 16u * iq;
#endif
                const ushort a = ushort(header.y >> shift);
                const ushort b = ushort(header.z >> shift);
                const ushort c = ushort(header.w >> shift);
                const ushort kmask1 = 0x3f3f, kmask2 = 0x0f0f, kmask3 = 0xc0c0;
#ifdef DORY2_FAST_Q4
                q4k_unpack_scales(a, b, c, sc16);
#else
                sc16[0] = a & kmask1;
                sc16[1] = b & kmask1;
                sc16[2] = (c & kmask2) | ((a & kmask3) >> 2);
                sc16[3] = ((c >> 4) & kmask2) | ((b & kmask3) >> 2);
#endif
            }
            const uint2 q1 =
#ifdef DORY2_DIRECT_LOAD
                use_direct ? direct_codes.xy :
#endif
#if defined(DORY2_ZIP_UP) || defined(DORY2_ZIP_GDP)
                use_zip ? (row == 0 ? zip_lo.xy : zip_lo.zw) :
#endif
#if defined(DORY2_PAIR_UP) || defined(DORY2_PAIR_GDP)
                use_pair ? pair[row].q1 :
#endif
#if defined(DORY2_WAVE_UP) || defined(DORY2_WAVE_GDP)
                use_wave ? wave_q.xy :
#endif
                *reinterpret_cast<device const uint2*>(codes + (uint(lane) % 8u) * 8u);
            const uint2 q2 =
#ifdef DORY2_DIRECT_LOAD
                use_direct ? direct_codes.zw :
#endif
#if defined(DORY2_ZIP_UP) || defined(DORY2_ZIP_GDP)
                use_zip ? (row == 0 ? zip_hi.xy : zip_hi.zw) :
#endif
#if defined(DORY2_PAIR_UP) || defined(DORY2_PAIR_GDP)
                use_pair ? pair[row].q2 :
#endif
#if defined(DORY2_WAVE_UP) || defined(DORY2_WAVE_GDP)
                use_wave ? wave_q.zw :
#endif
                *reinterpret_cast<device const uint2*>(codes + 64u + (uint(lane) % 8u) * 8u);
#ifdef DORY2_REUSE_Q4
            const float4 acc1 = use_native_q4 ? streamed1[row] : q4k_dot_packed(q1, yl);
            const float4 acc2 = use_native_q4 ? streamed2[row] : q4k_dot_packed(q2, yh);
#elif defined(DORY2_BYTE_Q4)
            const float4 acc1 = use_native_q4 ? dory2_q4_dot_byte(q1, yl) : q4k_dot_packed(q1, yl);
            const float4 acc2 = use_native_q4 ? dory2_q4_dot_byte(q2, yh) : q4k_dot_packed(q2, yh);
#elif defined(DORY2_DOT_Q4)
            const float4 acc1 = use_half_dot ? dory2_q4_dot_half(q1, yl) : q4k_dot_packed(q1, yl);
            const float4 acc2 = use_half_dot ? dory2_q4_dot_half(q2, yh) : q4k_dot_packed(q2, yh);
#else
            const float4 acc1 = q4k_dot_packed(q1, yl);
            const float4 acc2 = q4k_dot_packed(q2, yh);
#endif
            sumf[row] += dh[0] * ((acc1[0] + (1.f/256.f) * acc1[1]) * sc8[0] +
                                  (acc1[2] + (1.f/256.f) * acc1[3]) * sc8[1] * (1.f/16.f) +
                                  (acc2[0] + (1.f/256.f) * acc2[1]) * sc8[4] +
                                  (acc2[2] + (1.f/256.f) * acc2[3]) * sc8[5] * (1.f/16.f)) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                  sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }
        y4 += 1024u;
    }
    for (short row = 0; row < Rows; ++row) {
        float sum = simd_sum(sumf[row]);
        if (lane == 0u) {
            if (Relu2) {
                const float v = max(sum, 0.f);
                sum = v * v;
            }
            const uint local_output_index = first_row + uint(row);
            const uint output_index = Indexed ? logical_ids[local_output_index] : local_output_index;
            if (Residual) {
                if (Gated) {
                    out[output_index] = fma(1.0f + gate[output_index], sum, out[output_index]);
                } else {
                    out[output_index] += sum;
                }
            } else {
                out[output_index] = sum;
            }
        }
    }
}

// Dory validates 16-byte weight offsets. The Q4_K row stride and all
// quant windows preserve the 8-byte alignment needed by the packed loads.
template<bool Relu2>
kernel void dory2_mv_q4_k_decode_impl(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const float*   x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    if (batch == 1u && in_dim == 3072u && (!Relu2 || out_dim == 12288u)) {
#ifdef DORY2_SOLO_UP
        if (Relu2) {
            // Recover the original two-SIMD tile and its SIMD index.
            sgitg = ushort(tgpig.y & 1u);
            tgpig.y = tgpig.y >> 1u;
        }
#endif
        dory2_q4_fixed<Relu2, 3072u, false, Relu2 ? DORY2_UP_Q4_ROWS : 2>(
            w_raw, x, output, output, tgpig.y, tiisg, sgitg);
        return;
    }
    if (!Relu2 && batch == 1u && in_dim == 12288u) {
        dory2_q4_fixed<false, 12288u>(w_raw, x, output, output, tgpig.y, tiisg, sgitg);
        return;
    }
    // The general GEMV expects (weight group, token).
    simd_mv_q4k_f32_impl<Q4KMatVec::WordScales, Relu2>(w_raw, x, output, in_dim, out_dim, batch, tgpig.yxz, tiisg, sgitg);
}

#ifdef DORY2_PRODUCER_RESIDUAL
// Match the native single-token Q4_K fixed GEMV geometry and reduction. The
// only changed operation is the final lane-zero store into the residual row.
template<bool Gated>
kernel void dory2_mv_q4_k_residual_impl(
    device const uchar* w_raw   [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device       float* hidden  [[buffer(2)]],
    device const float* gate    [[buffer(3)]],
    constant     uint& in_dim   [[buffer(4)]],
    constant     uint& out_dim  [[buffer(5)]],
    constant     uint& batch    [[buffer(6)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    if (batch != 1u || out_dim != 3072u) return;
    if (in_dim == 3072u) {
        dory2_q4_fixed<false, 3072u, false, 2, true, Gated>(
            w_raw, x, hidden, gate, tgpig.y, tiisg, sgitg);
    } else if (in_dim == 12288u) {
        dory2_q4_fixed<false, 12288u, false, 2, true, Gated>(
            w_raw, x, hidden, gate, tgpig.y, tiisg, sgitg);
    }
}

using Dory2Q4ResidualAdd = void(device const uchar*, device const float*, device float*,
                                device const float*, constant uint&, constant uint&, constant uint&,
                                uint3, ushort, ushort);
template [[host_name("dory2_mv_q4_k_residual_add")]]
kernel Dory2Q4ResidualAdd dory2_mv_q4_k_residual_impl<false>;
template [[host_name("dory2_mv_q4_k_residual_gate")]]
kernel Dory2Q4ResidualAdd dory2_mv_q4_k_residual_impl<true>;
#endif

using Dory2Q4MatVec = void(device const uint8_t*, device const float*, device float*,
                           constant uint&, constant uint&, constant uint&, uint3, ushort, ushort);
template [[host_name("dory2_mv_q4_k_decode")]] kernel Dory2Q4MatVec dory2_mv_q4_k_decode_impl<false>;
template [[host_name("dory2_mv_q4_k_relu2")]] kernel Dory2Q4MatVec dory2_mv_q4_k_decode_impl<true>;

#ifdef DORY2_ADAPTIVE_HEAD
// Segmented Q4_K vocabulary-head projection. Keep the standard four-row
// tile and reduction; only the final row addresses use the sliced logical IDs.
kernel void dory2_head_q4_k_indexed(
    device const uint8_t* w_raw       [[buffer(0)]],
    device const float*   x           [[buffer(1)]],
    device       float*   output      [[buffer(2)]],
    constant     uint&    in_dim      [[buffer(3)]],
    constant     uint&    out_dim     [[buffer(4)]],
    constant     uint&    batch       [[buffer(5)]],
    device const uint*    logical_ids [[buffer(6)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    if (in_dim != 3072u || batch != 1u || (out_dim & 3u) != 0u) return;
    dory2_q4_fixed<false, 3072u, false, 2, false, false, true>(
        w_raw, x, output, nullptr, tgpig.y, tiisg, sgitg, logical_ids);
}
#endif

// Four bytes, even in odd 210-byte blocks where uint would be misaligned.
static inline uint dory2_q6_load4(device const uchar* p) {
    const ushort2 halves = ushort2(*reinterpret_cast<device const packed_ushort2*>(p));
    return as_type<uint>(halves);
}

// V has twelve Q6_K blocks per row. Lanes alternate even and odd blocks,
// keeping the dot products and reduction in simd_mv_q6k_f32_rows order.
// Each uint mask operates on four independent byte lanes.
template<bool Slim, bool Plane = false>
static inline void dory2_v_q6_packed(
    device const uchar* weights, device const float* x, device float* output,
    uint group, ushort lane, ushort simd) {
    constexpr uint blocks = 3072u / 256u;
#ifdef DORY2_GDP_SLIM
    constexpr uint row_bytes = Slim ? DORY2_GDP_SLIM_Q6_ROW_BYTES : blocks * 210u;
#else
    constexpr uint row_bytes = blocks * 210u;
#endif
    const uint first = (group * 2u + uint(simd)) * 3u;
    const uint ix = uint(lane) & 1u;
    const uint ip = uint(lane) / 16u;
    const uint il = (uint(lane) / 2u) & 7u;
    const uint yoff = 128u * ip + 4u * il;
    const uint loff = 64u * ip + 4u * il;
    const uint hoff = 32u * ip + 4u * il;
    const uint is = 8u * ip + il / 4u;
    float acc[3] = {0.f, 0.f, 0.f};
    float yl[16];
    for (uint i = ix; i < blocks; i += 2u) {
        device const float* y = x + i * 256u + yoff;
#ifdef DORY2_GDP_VECX
        // This helper is exclusive to GDP. Its input offset, token stride,
        // and yoff are multiples of 16 bytes.
        device const float4* yv = reinterpret_cast<device const float4*>(y);
        const float4 y0 = yv[0], y1 = yv[8], y2 = yv[16], y3 = yv[24];
        FOR_UNROLL for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y0[l];
            yl[4*l + 1] = y1[l];
            yl[4*l + 2] = y2[l];
            yl[4*l + 3] = y3[l];
        }
#else
        FOR_UNROLL for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l + 0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }
#endif
#ifdef DORY2_GDP_MIXED_FAST
        // Stage one block from each of the three independent V rows before
        // the shared unpack and dot. Odd blocks are only two-byte aligned.
        uint packed_a[3], packed_b[3], packed_h[3];
        char4 packed_sc[3];
        half packed_d[3];
        FOR_UNROLL for (short row = 0; row < 3; ++row) {
            const uint row_index = first + uint(row);
            device const uchar* p = weights + row_index * row_bytes + i * 210u;
            packed_a[row] = dory2_q6_load4(p + loff);
            packed_b[row] = dory2_q6_load4(p + loff + 32u);
            packed_h[row] = dory2_q6_load4(p + 128u + hoff);
            device const uchar* scale_bytes = p + 192u;
            packed_sc[row] = char4(*(device const char*)(scale_bytes + is),
                                   *(device const char*)(scale_bytes + is + 2u),
                                   *(device const char*)(scale_bytes + is + 4u),
                                   *(device const char*)(scale_bytes + is + 6u));
            packed_d[row] = *reinterpret_cast<device const half*>(p + 208u);
        }
#endif
        FOR_UNROLL for (short row = 0; row < 3; ++row) {
#ifdef DORY2_GDP_MIXED_FAST
            const uint a = packed_a[row], b = packed_b[row], h = packed_h[row];
#else
            const uint row_index = first + uint(row);
            device const uchar* row_base = weights + row_index * row_bytes;
            device const uchar* p;
            device const uchar* scale_bytes;
            device const uchar* d_bytes;
#ifdef DORY2_GDP_SLIM
            uint omitted_scale = 0u;
#endif
#ifdef DORY2_GDP_SLIM_SIMD
            ushort slim_scale_word = 0u;
#endif
#ifdef DORY2_GDP_PLANE
            if (Plane) {
                const uint wave = i / 2u;
                p = weights + row_index * DORY2_GDP_PLANE_Q6_CODES_ROW_BYTES +
                    wave * DORY2_GDP_PLANE_Q6_CODE_WAVE_BYTES + 4u * uint(lane);
                device const uchar* meta = weights +
                    DORY2_GDP_PLANE_Q6_ROWS * DORY2_GDP_PLANE_Q6_CODES_ROW_BYTES +
                    row_index * DORY2_GDP_PLANE_Q6_META_ROW_BYTES +
                    wave * DORY2_GDP_PLANE_Q6_META_WAVE_BYTES;
                scale_bytes = meta + 4u * (ix * 4u + uint(lane) / 8u);
                d_bytes = meta + 32u + 2u * ix;
            } else
#endif
#ifdef DORY2_GDP_SLIM
            if (Slim) {
                p = row_base + i * 192u;
                scale_bytes = row_base + DORY2_GDP_SLIM_Q6_CODES_BYTES + i * 15u;
                d_bytes = row_base + DORY2_GDP_SLIM_Q6_D_OFFSET + i * 2u;
#ifdef DORY2_GDP_SLIM_SIMD
                // Both block parities share the same packed index byte. Lane
                // zero owns that byte. Every lane consumes the broadcast so
                // the two nibble decodes stay converged at the scale shuffles.
                uint packed_index = 0u;
                if (lane == 0u) packed_index = uint(row_base[DORY2_GDP_SLIM_Q6_INDEX_OFFSET + i / 2u]);
                packed_index = simd_broadcast(packed_index, 0u);
                omitted_scale = (uint(lane) & 1u) != 0u ? packed_index >> 4u : packed_index & 0x0fu;
                // Even/odd block parities form one aligned 30-byte scale
                // pair. Lanes 0..14 load its 15 aligned halfwords once. Per
                // block pair within one V row this requests 30 scale bytes,
                // 4 d bytes, and one shared index byte. Native requests 192
                // metadata bytes and the original Slim path requests 216
                // because lanes repeat scale, d, and index reads. These are
                // source-level requests, not a claim about DRAM transactions.
                device const uchar* pair_scales = row_base + DORY2_GDP_SLIM_Q6_CODES_BYTES + (i - ix) * 15u;
                if (uint(lane) < 15u) {
                    slim_scale_word = *reinterpret_cast<device const ushort*>(pair_scales + uint(lane) * 2u);
                }
#else
                omitted_scale = dory2_gdp_slim_q6_scale_index(row_base, i);
#endif
            } else
#endif
            {
                p = row_base + i * 210u;
                scale_bytes = p + 192u;
                d_bytes = p + 208u;
            }
            uint a, b, h;
#ifdef DORY2_GDP_PLANE
            if (Plane) {
                a = *reinterpret_cast<device const uint*>(p);
                b = *reinterpret_cast<device const uint*>(p + 128u);
                h = *reinterpret_cast<device const uint*>(p + 256u);
            } else
#endif
            {
#ifdef DORY2_FAST_Q6
                a = q56k_fast_load4(p + loff);
                b = q56k_fast_load4(p + loff + 32u);
                h = q56k_fast_load4(p + 128u + hoff);
#else
                a = dory2_q6_load4(p + loff);
                b = dory2_q6_load4(p + loff + 32u);
                h = dory2_q6_load4(p + 128u + hoff);
#endif
            }
#endif
#ifndef DORY2_PACKED_Q6
#ifdef DORY2_FAST_Q6
            const Q56KFastCodes4 codes = q56k_fast_unpack4(a, b, h);
            const char4 q0 = codes.q0;
            const char4 q1 = codes.q1;
            const char4 q2 = codes.q2;
            const char4 q3 = codes.q3;
#else
            const uchar4 q0 = as_type<uchar4>((a & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4));
            const uchar4 q1 = as_type<uchar4>((b & 0x0f0f0f0fu) | ((h & 0x0c0c0c0cu) << 2));
            const uchar4 q2 = as_type<uchar4>(((a >> 4) & 0x0f0f0f0fu) | (h & 0x30303030u));
            const uchar4 q3 = as_type<uchar4>(((b >> 4) & 0x0f0f0f0fu) | ((h & 0xc0c0c0c0u) >> 2));
#endif
#endif
#ifdef DORY2_GDP_MIXED_FAST
            const char4 sc = packed_sc[row];
#else
            char4 sc;
#ifdef DORY2_GDP_PLANE
            if (Plane) {
                sc = as_type<char4>(*reinterpret_cast<device const uint*>(scale_bytes));
            } else
#endif
#ifdef DORY2_GDP_SLIM
            if (Slim) {
#ifdef DORY2_GDP_SLIM_SIMD
                // Every lane executes all four converged shuffles. An omitted
                // scale uses a safe in-range word index and contributes 0x80.
                const uint s_index0 = is + 0u;
                const uint s_index1 = is + 2u;
                const uint s_index2 = is + 4u;
                const uint s_index3 = is + 6u;
                const bool omit0 = s_index0 == omitted_scale;
                const bool omit1 = s_index1 == omitted_scale;
                const bool omit2 = s_index2 == omitted_scale;
                const bool omit3 = s_index3 == omitted_scale;
                const uint scale_offset0 = ix * 15u + (omit0 ? 0u : (s_index0 < omitted_scale ? s_index0 : s_index0 - 1u));
                const uint scale_offset1 = ix * 15u + (omit1 ? 0u : (s_index1 < omitted_scale ? s_index1 : s_index1 - 1u));
                const uint scale_offset2 = ix * 15u + (omit2 ? 0u : (s_index2 < omitted_scale ? s_index2 : s_index2 - 1u));
                const uint scale_offset3 = ix * 15u + (omit3 ? 0u : (s_index3 < omitted_scale ? s_index3 : s_index3 - 1u));
                const ushort word0 = simd_shuffle(slim_scale_word, ushort(scale_offset0 / 2u));
                const ushort word1 = simd_shuffle(slim_scale_word, ushort(scale_offset1 / 2u));
                const ushort word2 = simd_shuffle(slim_scale_word, ushort(scale_offset2 / 2u));
                const ushort word3 = simd_shuffle(slim_scale_word, ushort(scale_offset3 / 2u));
                const uint byte0 = omit0 ? 0x80u : (uint(word0) >> ((scale_offset0 & 1u) * 8u)) & 0xffu;
                const uint byte1 = omit1 ? 0x80u : (uint(word1) >> ((scale_offset1 & 1u) * 8u)) & 0xffu;
                const uint byte2 = omit2 ? 0x80u : (uint(word2) >> ((scale_offset2 & 1u) * 8u)) & 0xffu;
                const uint byte3 = omit3 ? 0x80u : (uint(word3) >> ((scale_offset3 & 1u) * 8u)) & 0xffu;
                sc = as_type<char4>(byte0 | (byte1 << 8u) | (byte2 << 16u) | (byte3 << 24u));
#else
                sc = char4(dory2_gdp_slim_q6_scale(scale_bytes, omitted_scale, is + 0u),
                           dory2_gdp_slim_q6_scale(scale_bytes, omitted_scale, is + 2u),
                           dory2_gdp_slim_q6_scale(scale_bytes, omitted_scale, is + 4u),
                           dory2_gdp_slim_q6_scale(scale_bytes, omitted_scale, is + 6u));
#endif
            } else
#endif
            {
                sc = char4(*(device const char*)(scale_bytes + is),
                           *(device const char*)(scale_bytes + is + 2u),
                           *(device const char*)(scale_bytes + is + 4u),
                           *(device const char*)(scale_bytes + is + 6u));
            }
#endif
#ifdef DORY2_PACKED_Q6
            const float4 sums = q56k_packed_dot4(a, b, h, yl);
#else
            float4 sums = float4(0.f);
            FOR_UNROLL for (short l = 0; l < 4; ++l) {
#ifdef DORY2_FAST_Q6
                sums[0] += yl[4*l + 0] * float(q0[l]);
                sums[1] += yl[4*l + 1] * float(q1[l]);
                sums[2] += yl[4*l + 2] * float(q2[l]);
                sums[3] += yl[4*l + 3] * float(q3[l]);
#else
                sums[0] += yl[4*l + 0] * (int(q0[l]) - 32);
                sums[1] += yl[4*l + 1] * (int(q1[l]) - 32);
                sums[2] += yl[4*l + 2] * (int(q2[l]) - 32);
                sums[3] += yl[4*l + 3] * (int(q3[l]) - 32);
#endif
            }
#endif
#ifdef DORY2_GDP_MIXED_FAST
            const half d = packed_d[row];
#else
#ifdef DORY2_GDP_SLIM_SIMD
            half d;
            if (Slim) {
                // Lanes 0 and 1 each read one block-parity d value. Every
                // lane executes the matching shuffle at this converged point.
                ushort d_bits = 0u;
                if (uint(lane) == ix) d_bits = *reinterpret_cast<device const ushort*>(d_bytes);
                d_bits = simd_shuffle(d_bits, ushort(ix));
                d = as_type<half>(d_bits);
            } else {
                d = *reinterpret_cast<device const half*>(d_bytes);
            }
#else
            half d = *reinterpret_cast<device const half*>(d_bytes);
#endif
#endif
            acc[row] += d * (sums[0] * sc[0] + sums[1] * sc[1] + sums[2] * sc[2] + sums[3] * sc[3]);
        }
    }
    FOR_UNROLL for (short row = 0; row < 3; ++row) {
        const float value = simd_sum(acc[row]);
        if (lane == 0u) output[first + uint(row)] = value;
    }
}

// Six disjoint projections share one dispatch. The X coordinate selects
// the verifier token and Y selects the weight group. V can use Q6_K,
// while K/Q/Z/alpha/beta always use the packed Q4_K GEMV.
template<bool VQ6, bool Q6Slim = false, bool Q6Plane = false>
kernel void dory2_gdp_decode(
    device const uchar* wv [[buffer(0)]], device const uchar* wk [[buffer(1)]],
    device const uchar* wq [[buffer(2)]], device const uchar* wz [[buffer(3)]],
    device const uchar* wa [[buffer(4)]], device const uchar* wb [[buffer(5)]],
    device const float* input [[buffer(6)]], device float* mixed [[buffer(7)]],
    device float* z [[buffer(8)]], device float* alpha [[buffer(9)]],
    device float* beta [[buffer(10)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
#if defined(DORY2_GDP_WEAVE_PAIR) && !defined(DORY2_GDP_WEAVE)
#error "Dory2 paired GDP weave requires the logical GDP weave"
#endif
#if defined(DORY2_GDP_WEAVE) && (DORY2_GDP_Q4_ROWS != 2 || \
    defined(DORY2_SOLO_GDP) || defined(DORY2_GDP_QUAD) || defined(DORY2_GDP_TILE))
#error "Dory2 GDP weave requires two-row Q4 tiles without another tile schedule"
#endif
    const uint token = group.x;
#if defined(DORY2_GDP_WEAVE_PAIR)
    // A four-SIMD threadgroup expands to two adjacent logical weave slots.
    // Reducing each pair back to one SIMD index preserves the original tile
    // lane mapping; the second pair may be Q4 or, in the tail, another V tile.
    if (VQ6) {
        group.y = group.y * 2u + (uint(simd) >> 1u);
        simd = ushort(uint(simd) & 1u);
    }
#elif defined(DORY2_SOLO_GDP)
    // Restore the original logical tile before transposing or selecting a
    // projection. Each threadgroup executes one of its two SIMD groups.
    simd = ushort(group.y & 1u);
    group.y = group.y >> 1u;
#elif defined(DORY2_GDP_QUAD)
    // Recover the original two-SIMD tile before choosing the matrix.
    // All six projections contain an even number of tiles in both formats.
    group.y = group.y * 2u + (uint(simd) >> 1u);
    simd = simd & 1u;
#endif
#ifdef DORY2_GDP_TILE
    // Transpose 16 streams of logical tiles. This spreads neighboring
    // threadgroups over distant rows and projection boundaries while
    // retaining the original per-tile lane mapping and arithmetic.
    constexpr uint q4_tile = 2u * DORY2_GDP_Q4_ROWS;
    constexpr uint tile_count = VQ6
        ? 9216u / 6u + (1536u + 512u + 3072u + 96u + 288u) / q4_tile
        : 14720u / q4_tile;
    static_assert(tile_count % 16u == 0u, "GDP tile transpose requires complete stripes");
    group.y = (group.y & 15u) * (tile_count / 16u) + (group.y >> 4u);
#endif
#ifdef DORY2_GDP_WEAVE
    if (VQ6) {
        // Alternate complete two-SIMD V and Q4 tiles for the common prefix.
        // The Q4 suffix has 1,376 tiles, so the remaining 160 V tiles form a
        // contiguous tail. Paired mode expands each threadgroup to two slots
        // above and therefore uses this exact same logical permutation.
        constexpr uint weave_v_groups = 9216u / 6u;
        constexpr uint weave_q4_rows = 1536u + 512u + 3072u + 96u + 288u;
        constexpr uint weave_q4_groups = weave_q4_rows / (2u * DORY2_GDP_Q4_ROWS);
        static_assert(weave_q4_groups <= weave_v_groups, "GDP weave requires at least as many V tiles as suffix tiles");
        const uint slot = group.y;
        group.y = slot < 2u * weave_q4_groups
            ? (slot >> 1u) + (slot & 1u) * weave_v_groups
            : slot - weave_q4_groups;
    }
#endif
    input += token * 3072u;
    mixed += token * 11264u;
    // Each logical SIMD pair computes six V rows from the same input.
    constexpr uint v_groups = VQ6 ? 9216u / 6u : 0u;
    if (group.y < v_groups) {
        dory2_v_q6_packed<Q6Slim, Q6Plane>(wv, input, mixed, group.y, lane, simd);
        return;
    }
    // The Q4_K suffix still starts at K after a Q6_K prefix.
    constexpr uint tile = 2u * DORY2_GDP_Q4_ROWS;
    const uint row = (group.y - v_groups) * tile + (VQ6 ? 9216u : 0u);
    device const uchar* weights;
    device float* output;
    uint start;
    if (row < 9216u) {
        weights = wv; output = mixed; start = 0u;
    } else if (row < 10752u) {
        weights = wk; output = mixed + 9216u; start = 9216u;
    } else if (row < 11264u) {
        weights = wq; output = mixed + 10752u; start = 10752u;
    } else if (row < 14336u) {
        weights = wz; output = z + token * 3072u; start = 11264u;
    } else if (row < 14432u) {
        weights = wa; output = alpha + token * 96u; start = 14336u;
    } else {
        weights = wb; output = beta + token * 288u; start = 14432u;
    }
    const uint local_group = (row - start) / tile;
#ifdef DORY2_GDP_Q4_UNIFORM
    // Move the native Q4_K row base to the uniform GDP caller. The shared
    // helper keeps its vector loads, activation reuse and reduction order.
    if (!VQ6) {
        const uint first = local_group * tile + uint(simd) * DORY2_GDP_Q4_ROWS;
        dory2_q4_fixed<false, 3072u, true, DORY2_GDP_Q4_ROWS>(
            weights + first * 1728u, input, output + first, output + first, 0u, lane, 0u);
        return;
    }
#endif
    dory2_q4_fixed<false, 3072u, true, DORY2_GDP_Q4_ROWS>(
        weights, input, output, output, local_group, lane, simd);
}

using Dory2GDPDecode = void(device const uchar*, device const uchar*, device const uchar*,
                             device const uchar*, device const uchar*, device const uchar*,
                             device const float*, device float*, device float*, device float*, device float*,
                             uint3, ushort, ushort);
template [[host_name("dory2_gdp_q4_k_decode")]] kernel Dory2GDPDecode dory2_gdp_decode<false>;
template [[host_name("dory2_gdp_q6_k_decode")]] kernel Dory2GDPDecode dory2_gdp_decode<true, false>;
#ifdef DORY2_GDP_SLIM
template [[host_name("dory2_gdp_q6_k_decode_slim")]] kernel Dory2GDPDecode dory2_gdp_decode<true, true>;
#endif
#ifdef DORY2_GDP_PLANE
template [[host_name("dory2_gdp_q6_k_decode_plane")]] kernel Dory2GDPDecode dory2_gdp_decode<true, false, true>;
#endif

kernel void dory2_adapter_down(
    device const uchar* weights [[buffer(0)]], device const float* x [[buffer(1)]],
    device float* down [[buffer(2)]], device const float* gate [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    simd_mv_q4k_f32_impl<Q4KMatVec::AdapterDown>(weights, x, down, 3072u, 256u, 1u, group, lane, simd, gate);
}

kernel void dory2_adapter_up(
    device const uchar* weights [[buffer(0)]], device const float* down [[buffer(1)]],
    device float* x [[buffer(2)]], uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]])
{
    simd_mv_q4k_f32_impl<Q4KMatVec::AdapterUp>(weights, down, x, 256u, 3072u, 1u, group, lane, simd);
}

kernel void dory2_q6_k_down_residual(
    device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *hidden [[buffer(2)]], device const float *gate [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    simd_mv_q6k_f32_rows<true, 1, 4>(w, x, hidden, 12288u, 3072u, 1u, group, lane, simd, gate);
}
