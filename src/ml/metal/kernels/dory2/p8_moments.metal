#include <metal_stdlib>
using namespace metal;

// Exact unsigned arithmetic for binary16 values expressed in units of 2^-24.
// The sum needs 48 signed bits, and 128*sum(x*x)-sum(x)^2 needs at most
// 95 bits. The latter is the variance numerator in units of 2^-62.
struct Dory2P8U128 {
    ulong lo;
    ulong hi;
};

static inline Dory2P8U128 dory2_p8_add128(Dory2P8U128 a, Dory2P8U128 b) {
    const ulong lo = a.lo + b.lo;
    return {lo, a.hi + b.hi + ulong(lo < a.lo)};
}

static inline Dory2P8U128 dory2_p8_sub128(Dory2P8U128 a, Dory2P8U128 b) {
    return {a.lo - b.lo, a.hi - b.hi - ulong(a.lo < b.lo)};
}

// The argument is at most 48 bits. Split at 32 bits so the products
// themselves fit in a native unsigned integer.
static inline Dory2P8U128 dory2_p8_square48(ulong x) {
    const ulong lo = uint(x);
    const ulong hi = x >> 32;
    const ulong ll = lo * lo;
    const ulong cross = lo * hi;
    const ulong bottom = ll + (cross << 33);
    return {bottom, hi * hi + (cross >> 31) + ulong(bottom < ll)};
}

// Decode a finite half as an integer in units of 2^-24. The square can
// be formed from the 11-bit significand with a shift of at most 58.
static inline void dory2_p8_accumulate_half(ushort bits, thread long &sum,
                                             thread Dory2P8U128 &squares) {
    const uint exponent = (uint(bits) >> 10) & 31u;
    const uint sig = (uint(bits) & 1023u) | (exponent != 0u ? 1024u : 0u);
    const uint shift = exponent != 0u ? exponent - 1u : 0u;
    const ulong mag = ulong(sig) << shift;
    sum += (bits & 0x8000u) != 0u ? -long(mag) : long(mag);
    const ulong sq = ulong(sig * sig);
    const uint sq_shift = 2u * shift;
    const ulong lo = sq << sq_shift;
    const ulong hi = sq_shift == 0u ? 0ul : sq >> (64u - sq_shift);
    squares = dory2_p8_add128(squares, {lo, hi});
}

// Each 16-bit limb is reduced separately, so even 32 maximal limbs
// cannot overflow a uint. Carry propagation then gives the exact sum.
static inline Dory2P8U128 dory2_p8_reduce128(Dory2P8U128 x) {
    uint a0 = simd_sum(uint(x.lo) & 65535u);
    uint a1 = simd_sum(uint(x.lo >> 16) & 65535u) + (a0 >> 16);
    uint a2 = simd_sum(uint(x.lo >> 32) & 65535u) + (a1 >> 16);
    uint a3 = simd_sum(uint(x.lo >> 48) & 65535u) + (a2 >> 16);
    uint a4 = simd_sum(uint(x.hi) & 65535u) + (a3 >> 16);
    uint a5 = simd_sum(uint(x.hi >> 16) & 65535u) + (a4 >> 16);
    return {ulong(a0 & 65535u) | (ulong(a1 & 65535u) << 16) |
            (ulong(a2 & 65535u) << 32) | (ulong(a3 & 65535u) << 48),
            ulong(a4 & 65535u) | (ulong(a5) << 16)};
}

static inline long dory2_p8_reduce_sum(long x) {
    // The signed upper word is small enough for simd_sum(int).
    const uint low = uint(ulong(x));
    const int high = int(x >> 32);
    const uint a0 = simd_sum(low & 65535u);
    const uint a1 = simd_sum(low >> 16);
    const int a2 = simd_sum(high);
    return long(a2) * 4294967296l + long(a0) + (long(a1) << 16);
}

// Convert an unsigned integer to binary32, rounding ties to even. This
// avoids relying on the target's 64-bit integer-to-float conversion.
static inline float dory2_p8_uint_float(ulong x) {
    if (x == 0ul) return 0.0f;
    const uint upper = uint(x >> 32);
    uint k = upper != 0u ? 63u - clz(upper) : 31u - clz(uint(x));
    if (k <= 23u) return float(uint(x));
    const uint shift = k - 23u;
    uint sig = uint(x >> shift);
    const ulong rem = x & ((1ul << shift) - 1ul);
    const ulong halfway = 1ul << (shift - 1u);
    if (rem > halfway || (rem == halfway && (sig & 1u) != 0u)) ++sig;
    if (sig == 0x1000000u) {
        sig >>= 1;
        ++k;
    }
    return as_type<float>(((k + 127u) << 23) | (sig & 0x7fffffu));
}

static inline uint dory2_p8_log2_128(Dory2P8U128 x) {
    const uint h3 = uint(x.hi >> 32);
    const uint h2 = uint(x.hi);
    const uint h1 = uint(x.lo >> 32);
    if (h3 != 0u) return 127u - clz(h3);
    if (h2 != 0u) return 95u - clz(h2);
    if (h1 != 0u) return 63u - clz(h1);
    return 31u - clz(uint(x.lo));
}

static inline ulong dory2_p8_midpoint_square(uint sig, bool upper, uint shift) {
    const ulong twice = ulong(sig) * 2ul;
    const ulong midpoint = upper ? twice + 1ul : twice - 1ul;
    return (midpoint * midpoint) << shift;
}

static inline ulong dory2_p8_distance(ulong a, ulong b) {
    return a > b ? a - b : b - a;
}

// Round sqrt(N)*2^-31 to binary32. Keep the leading 60 bits of N and
// compare with squared binary32 midpoints using integers. Any midpoint
// within the conservative binary64 accumulation error bound is repaired
// by the CPU. N is exact; dropping low bits loses less than one unit in
// this scaled representation.
static inline float dory2_p8_sigma(Dory2P8U128 n, thread bool &repair) {
    if ((n.lo | n.hi) == 0ul) return 0.0f;
    const uint top = dory2_p8_log2_128(n);
    const uint k = top / 2u;
    ulong scaled;
    uint shift;
    if (k < 24u) {
        scaled = n.lo << (48u - 2u * k);
        shift = 0u;
    } else {
        const uint drop = top + 1u > 60u ? top + 1u - 60u : 0u;
        scaled = drop == 0u ? n.lo : (n.lo >> drop) | (n.hi << (64u - drop));
        shift = 2u * k - 48u - drop;
    }

    // The float estimate only seeds the search. Integer midpoint tests
    // determine the result and flag an unexpected estimate as a repair.
    const float approx = float(uint(scaled >> 32)) * 0x1p32f + float(uint(scaled));
    const float unscale = as_type<float>((127u - shift) << 23);
    uint sig = clamp(uint(sqrt(approx * unscale) * 0.5f), 0x800000u, 0x1000000u);
    for (uint i = 0u; i < 4u; ++i) {
        const ulong lower = dory2_p8_midpoint_square(sig, false, shift);
        const ulong upper = dory2_p8_midpoint_square(sig, true, shift);
        if (sig > 0x800000u && scaled < lower) --sig;
        else if (sig < 0x1000000u && scaled > upper) ++sig;
        else break;
    }

    const ulong lower = dory2_p8_midpoint_square(sig, false, shift);
    const ulong upper = dory2_p8_midpoint_square(sig, true, shift);
    // CPU sums 128 rounded binary64 squares in order. Its relative
    // variance error is below 1.5e-14. The 2^-44 bound is wider,
    // and four units cover truncation and the smallest scaled N.
    const ulong tolerance = (scaled >> 44) + 4ul;
    repair = repair ||
             (sig > 0x800000u &&
              (scaled < lower || dory2_p8_distance(scaled, lower) <= tolerance)) ||
             (sig < 0x1000000u &&
              (scaled > upper || dory2_p8_distance(scaled, upper) <= tolerance));
    const float scale = as_type<float>((k + 73u) << 23);
    return float(sig) * scale;
}

// Call uniformly from a 32-lane SIMD group. Each lane supplies four
// consecutive finite half bit patterns. Both outputs are SIMD-uniform.
static inline float2 dory2_p8_moments(ushort4 bits, uint lane, thread bool &repair) {
    (void)lane;
    repair = false;
    long sum = 0l;
    Dory2P8U128 squares = {0ul, 0ul};
    dory2_p8_accumulate_half(bits.x, sum, squares);
    dory2_p8_accumulate_half(bits.y, sum, squares);
    dory2_p8_accumulate_half(bits.z, sum, squares);
    dory2_p8_accumulate_half(bits.w, sum, squares);
    sum = dory2_p8_reduce_sum(sum);
    squares = dory2_p8_reduce128(squares);
    const ulong magnitude = sum < 0l ? ulong(-sum) : ulong(sum);
    const float mean_abs = dory2_p8_uint_float(magnitude) * 0x1p-31f;
    const float mean = sum < 0l ? -mean_abs : mean_abs;
    const Dory2P8U128 times128 = {squares.lo << 7,
                                  (squares.hi << 7) | (squares.lo >> 57)};
    const Dory2P8U128 n = dory2_p8_sub128(times128, dory2_p8_square48(magnitude));
    return float2(mean, dory2_p8_sigma(n, repair));
}
