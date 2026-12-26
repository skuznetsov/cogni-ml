// One 32-lane SIMD group packs one 128-value FP16 head. Concatenate the
// dory2_p8_moments implementation before this source.
#include <metal_stdlib>
using namespace metal;

// The CPU computes the Float32 product and sum separately before FP16 rounding.
#pragma clang fp contract(off)

// Decode binary16 using integer operations so subnormals and signed zero do
// not depend on the device's half arithmetic mode.
static inline float dory2_p8_half_to_float(ushort bits) {
    const uint raw = uint(bits);
    const uint sign = (raw & 0x8000u) << 16u;
    const uint exponent = (raw >> 10u) & 31u;
    const uint mantissa = raw & 1023u;
    if (exponent == 0u) {
        if (mantissa == 0u) return as_type<float>(sign);
        const uint highest = 31u - clz(mantissa);
        return as_type<float>(sign | ((103u + highest) << 23u) |
                              ((mantissa - (1u << highest)) << (23u - highest)));
    }
    return as_type<float>(sign | ((exponent + 112u) << 23u) | (mantissa << 13u));
}

// Round a finite Float32 reconstruction to binary16, ties to even. The
// caller checks the FP16 overflow threshold before calling this function.
static inline ushort dory2_p8_float_to_half(float value) {
    const uint bits = as_type<uint>(value);
    const uint sign = (bits >> 16u) & 0x8000u;
    const uint exponent = (bits >> 23u) & 255u;
    const uint mantissa = bits & 0x007fffffu;
    if (exponent < 102u) return ushort(sign);
    if (exponent >= 113u) {
        const uint rounded = mantissa + 0xfffu + ((mantissa >> 13u) & 1u);
        return ushort(sign | (((exponent - 112u) << 10u) + (rounded >> 13u)));
    }
    const uint significand = 0x00800000u | mantissa;
    const uint shift = 126u - exponent;
    const uint rounded = (significand + ((1u << (shift - 1u)) - 1u) +
                          ((significand >> shift) & 1u)) >> shift;
    return ushort(sign | rounded);
}

// Compare the CPU's rounded Float32 quotient to a positive normal threshold.
// All nonzero centered values, sigmas, and thresholds in this codec are
// normal binary32 numbers. The sigma-zero CPU path defines the quotient as 0.
static inline bool dory2_p8_normalized_leq(float centered, float sigma, float threshold) {
    if (sigma == 0.0f || centered == 0.0f) return true;
    // For a positive normal threshold t, RN(centered/sigma) <= t iff
    // centered is below sigma * (t + half_ulp(t)), with ties to even.
    // Multiplication by this power of two is exact for the codec's range.
    const uint tb = as_type<uint>(threshold);
    const float half_ulp = as_type<float>(((tb >> 23u) - 24u) << 23u);
    const float offset = sigma * half_ulp;
    const float residual = fma(-threshold, sigma, centered);
    // Near the cutoff, put u = 2^(exponent(sigma) + exponent(t) - 47).
    // The offset is a 24-bit integer times u. Both centered and sigma*t
    // are multiples of 2*u there, so the neighboring residuals are exactly
    // representable. FMA cannot round a distinct residual onto the offset.
    return residual < offset || (residual == offset && (tb & 1u) == 0u);
}

// Boundaries are the Float32 midpoints of the unrounded positive Gaussian
// levels. The reconstruction table is separately rounded to BF16.
static inline uint dory2_p8_quantize(float centered, float sigma, bool negative,
                                     device const float *boundaries) {
    uint low = 0u, high = 127u;
    while (low < high) {
        const uint mid = (low + high) >> 1u;
        if (dory2_p8_normalized_leq(centered, sigma, boundaries[mid])) high = mid;
        else low = mid + 1u;
    }
    return negative ? 255u - low : low;
}

// status[0] is an OR of 1=NeedsWide, 2=nonfinite input, 4=non-tail FP16
// overflow, 8=more than eight tails. status[1] counts numerically ambiguous
// heads; the host replaces their output using the CPU codec. Both words must
// be cleared before dispatch. flags bit 0 selects compact, bit 1 refinement.
kernel void dory2_pack_p8(
    device const ushort4 *source [[buffer(0)]],
    device uchar *packed [[buffer(1)]],
    device const float *levels [[buffer(2)]],
    device const float *boundaries [[buffer(3)]],
    device atomic_uint *status [[buffer(4)]],
    constant uint &flags [[buffer(5)]],
    device uint *repair_ids [[buffer(6)]],
    constant uint &heads [[buffer(7)]],
    uint position [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint head = position / 32u;
    if (head >= heads) return;

    const ushort4 bits = source[(size_t)head * 32u + lane];
    const bool invalid = any((bits & ushort4(0x7c00u)) == ushort4(0x7c00u));
    if (simd_any(invalid)) {
        if (lane == 0u) atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }

    bool repair = false;
    const float2 moments = dory2_p8_moments(bits, lane, repair);
    if (repair) {
        if (lane == 0u) {
            const uint slot = atomic_fetch_add_explicit(status + 1, 1u, memory_order_relaxed);
            repair_ids[slot] = head;
        }
        return;
    }

    const float4 values = float4(dory2_p8_half_to_float(bits.x),
                                 dory2_p8_half_to_float(bits.y),
                                 dory2_p8_half_to_float(bits.z),
                                 dory2_p8_half_to_float(bits.w));
    const float limit = abs(levels[127]);
    uint codes[4];
    uint selected_mask = 0u;
    bool overflow = false;
    float4 errors = float4(0.0f);

    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float centered = values[i] - moments.x;
        // The divisor is positive, so use the centered value's sign, including
        // signed zero. The sigma-zero CPU path explicitly uses positive zero.
        const bool negative = moments.y != 0.0f && (as_type<uint>(centered) >> 31u) != 0u;
        const float magnitude = abs(centered);
        codes[i] = dory2_p8_quantize(magnitude, moments.y, negative, boundaries);
        const bool tail = !dory2_p8_normalized_leq(magnitude, moments.y, limit);
        if (tail) {
            selected_mask |= 1u << i;
        } else {
            const float product = moments.y * levels[codes[i]];
            const float reconstructed = moments.x + product;
            if (!isfinite(reconstructed) || abs(reconstructed) >= 65520.0f) {
                overflow = true;
            } else if ((flags & 2u) != 0u) {
                const float rounded = dory2_p8_half_to_float(dory2_p8_float_to_half(reconstructed));
                errors[i] = abs(values[i] - rounded);
            }
        }
    }

    const uint tails = simd_sum(popcount(selected_mask));
    const bool compact = (flags & 1u) != 0u;
    const bool any_overflow = simd_any(overflow);
    if (any_overflow || tails > (compact ? 4u : 8u)) {
        if (lane == 0u) {
            uint failure = any_overflow ? 4u : 0u;
            if (tails > (compact ? 4u : 8u)) failure |= compact ? 1u : 8u;
            atomic_fetch_or_explicit(status, failure, memory_order_relaxed);
        }
        return;
    }

    // The CPU refines up to four total exceptions. Select the largest
    // positive FP16-rounding errors, resolving equal errors by channel index.
    if ((flags & 2u) != 0u && tails < 4u) {
        for (uint slot = tails; slot < 4u; ++slot) {
            const float local_best = max(max(errors.x, errors.y), max(errors.z, errors.w));
            const float best = simd_max(local_best);
            if (best <= 0.0f) break;
            uint local_channel = 255u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                if (errors[i] == best) local_channel = min(local_channel, lane * 4u + i);
            }
            const uint winner = simd_min(local_channel);
            if (lane == (winner >> 2u)) {
                const uint i = winner & 3u;
                selected_mask |= 1u << i;
                errors[i] = 0.0f;
            }
        }
    }

    const uint local_count = popcount(selected_mask);
    const uint base_slot = simd_prefix_exclusive_sum(local_count);
    const uint count = simd_sum(local_count);
    uint indices[2] = {0u, 0u};
    uint payload[4] = {0u, 0u, 0u, 0u};
    uint slot = base_slot;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        if ((selected_mask & (1u << i)) != 0u) {
            const uint channel = lane * 4u + i;
            indices[slot >> 2u] |= channel << ((slot & 3u) * 8u);
            if (compact) {
                codes[i] = uint(bits[i]) & 255u;
                payload[0] |= (uint(bits[i]) >> 8u) << ((slot & 3u) * 8u);
            } else {
                payload[slot >> 1u] |= uint(bits[i]) << ((slot & 1u) * 16u);
            }
            ++slot;
        }
    }

    // Each contribution occupies disjoint bytes, so integer sums combine the
    // metadata without byte writes racing on the same device word.
    const uint index0 = simd_sum(indices[0]);
    const uint data0 = simd_sum(payload[0]);
    uint index1 = 0u, data1 = 0u, data2 = 0u, data3 = 0u;
    if (!compact) {
        index1 = simd_sum(indices[1]);
        data1 = simd_sum(payload[1]);
        data2 = simd_sum(payload[2]);
        data3 = simd_sum(payload[3]);
    }
    const uint head_bytes = compact ? 144u : 160u;
    device uint *out = (device uint *)(packed + (size_t)head * head_bytes);
    out[lane] = codes[0] | (codes[1] << 8u) | (codes[2] << 16u) | (codes[3] << 24u);
    if (lane == 0u) {
        out[32] = as_type<uint>(moments.x);
        out[33] = as_type<uint>(moments.y);
        uint idx0 = index0, idx1 = index1;
        for (uint i = count; i < (compact ? 4u : 8u); ++i) {
            if (i < 4u) idx0 |= 255u << (i * 8u);
            else idx1 |= 255u << ((i - 4u) * 8u);
        }
        out[34] = idx0;
        if (compact) {
            out[35] = data0;
        } else {
            out[35] = idx1;
            out[36] = data0;
            out[37] = data1;
            out[38] = data2;
            out[39] = data3;
        }
    }
}
