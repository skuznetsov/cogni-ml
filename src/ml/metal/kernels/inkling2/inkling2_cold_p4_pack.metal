#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

constant uint inkling2_cold_p4_values = 128u;
constant uint inkling2_cold_p4_words = 18u;
constant uint inkling2_cold_p4_bytes = 72u;

constant uint inkling2_cold_p4_boundary_bits[7] = {
    0x3e21e5fbu, 0x3ea408e6u, 0x3efbd58cu, 0x3f2e0b8au,
    0x3f65bf80u, 0x3f96f2d0u, 0x3fda1771u,
};

struct Inkling2ColdP4DoubleSingle {
    float hi;
    float lo;
};

static inline float inkling2_cold_p4_half_to_float(ushort bits) {
    const uint raw = uint(bits);
    const uint sign = (raw & 0x8000u) << 16u;
    const uint exponent = (raw >> 10u) & 0x1fu;
    const uint mantissa = raw & 0x03ffu;

    if (exponent == 0u) {
        if (mantissa == 0u)
            return as_type<float>(sign);

        const uint highest_bit = 31u - clz(mantissa);
        const uint float_exponent = 103u + highest_bit;
        const uint float_mantissa = (mantissa - (1u << highest_bit)) << (23u - highest_bit);
        return as_type<float>(sign | (float_exponent << 23u) | float_mantissa);
    }

    if (exponent == 0x1fu)
        return 0.0f;

    return as_type<float>(sign | ((exponent + 112u) << 23u) | (mantissa << 13u));
}

// Convert a finite binary16 value into signed integer units of 2^-24.  The
// magnitude is below 2^41, so a signed Metal long holds every value exactly.
static inline long inkling2_cold_p4_half_fixed(ushort bits) {
    const uint raw = uint(bits);
    const uint exponent = (raw >> 10u) & 0x1fu;
    const uint mantissa = raw & 0x03ffu;
    const uint significand = exponent == 0u ? mantissa : 1024u + mantissa;
    const uint shift = exponent == 0u ? 0u : exponent - 1u;
    const long magnitude = long(significand) << shift;
    return (raw & 0x8000u) != 0u ? -magnitude : magnitude;
}

static inline Inkling2ColdP4DoubleSingle inkling2_cold_p4_ds_normalize(float hi, float lo) {
    const float sum = hi + lo;
    const float error = lo - (sum - hi);
    return {sum, error};
}

static inline Inkling2ColdP4DoubleSingle inkling2_cold_p4_ds_add(
    Inkling2ColdP4DoubleSingle a,
    Inkling2ColdP4DoubleSingle b) {
    const float sum = a.hi + b.hi;
    const float virtual_b = sum - a.hi;
    float error = (a.hi - (sum - virtual_b)) + (b.hi - virtual_b);
    error += a.lo + b.lo;
    return inkling2_cold_p4_ds_normalize(sum, error);
}

static inline Inkling2ColdP4DoubleSingle inkling2_cold_p4_ds_subtract(
    Inkling2ColdP4DoubleSingle a,
    Inkling2ColdP4DoubleSingle b) {
    b.hi = -b.hi;
    b.lo = -b.lo;
    return inkling2_cold_p4_ds_add(a, b);
}

static inline Inkling2ColdP4DoubleSingle inkling2_cold_p4_two_product(float a, float b) {
    const float product = a * b;
    const float error = fma(a, b, -product);
    return {product, error};
}

static inline Inkling2ColdP4DoubleSingle inkling2_cold_p4_ds_multiply(
    Inkling2ColdP4DoubleSingle a,
    Inkling2ColdP4DoubleSingle b) {
    Inkling2ColdP4DoubleSingle result = inkling2_cold_p4_two_product(a.hi, b.hi);
    result = inkling2_cold_p4_ds_add(result, inkling2_cold_p4_two_product(a.hi, b.lo));
    result = inkling2_cold_p4_ds_add(result, inkling2_cold_p4_two_product(a.lo, b.hi));
    result = inkling2_cold_p4_ds_add(result, inkling2_cold_p4_two_product(a.lo, b.lo));
    return result;
}

static inline uint inkling2_cold_p4_quantize(float normalized, thread bool &near_boundary) {
    const uint normalized_bits = as_type<uint>(normalized);
    const bool negative = (normalized_bits & 0x80000000u) != 0u;
    const float magnitude = abs(normalized);

    near_boundary = false;
    for (uint index = 0u; index < 7u; ++index) {
        const float boundary = as_type<float>(inkling2_cold_p4_boundary_bits[index]);
        const float distance = abs(magnitude - boundary);
        if (distance <= max(1.0f, magnitude) * 0x1.0p-20f)
            near_boundary = true;
    }

    uint low = 0u;
    uint high = 7u;
    while (low < high) {
        const uint middle = (low + high) / 2u;
        const float boundary = as_type<float>(inkling2_cold_p4_boundary_bits[middle]);
        if (magnitude <= boundary)
            high = middle;
        else
            low = middle + 1u;
    }

    return negative ? 15u - low : low;
}

// One 128-thread threadgroup packs one 128-value FP16 row into 18 little-endian
// uint words.  The host must clear status[0..1] before dispatch.  status[0] is
// an ORed nonfinite-row flag; status[1] is the count of finite rows in
// repair_rows.  The list is bounded by head_rows, so every ambiguous row fits.
kernel void inkling2_cold_p4_pack_f16(
    device const ushort *source [[buffer(0)]],
    device uint *destination [[buffer(1)]],
    device atomic_uint *status [[buffer(2)]],
    constant uint &head_rows [[buffer(3)]],
    device uint *repair_rows [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    if (row >= head_rows)
        return;

    threadgroup int fixed_low_sums[4];
    threadgroup int fixed_high_sums[4];
    threadgroup uint nonfinite_groups[4];
    threadgroup float square_hi_sums[4];
    threadgroup float square_lo_sums[4];
    threadgroup uint repair_groups[4];
    threadgroup float row_mean_hi;
    threadgroup float row_mean_lo;
    threadgroup float row_sigma;
    threadgroup uint row_invalid;
    threadgroup uint row_sigma_ambiguous;
    threadgroup uchar row_codes[128];

    const ushort half_bits = source[row * inkling2_cold_p4_values + lane];
    const bool finite = ((uint(half_bits) & 0x7c00u) != 0x7c00u);
    const float value = finite ? inkling2_cold_p4_half_to_float(half_bits) : 0.0f;
    const long fixed = finite ? inkling2_cold_p4_half_fixed(half_bits) : 0l;

    // Split the signed fixed-point value into two 20-bit limbs.  Each limb's
    // 128-value sum fits in signed int32; only lane zero needs the long merge.
    const int fixed_low = int(fixed & 0x000fffffL);
    const int fixed_high = int(fixed >> 20);
    const int low_sum = simd_sum(fixed_low);
    const int high_sum = simd_sum(fixed_high);
    const bool simd_nonfinite = simd_any(!finite);
    if (simd_lane == 0u) {
        fixed_low_sums[simd_group] = low_sum;
        fixed_high_sums[simd_group] = high_sum;
        nonfinite_groups[simd_group] = simd_nonfinite ? 1u : 0u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        bool invalid = false;
        int low_total = 0;
        int high_total = 0;
        for (uint group = 0u; group < 4u; ++group) {
            invalid = invalid || nonfinite_groups[group] != 0u;
            low_total += fixed_low_sums[group];
            high_total += fixed_high_sums[group];
        }
        row_invalid = invalid ? 1u : 0u;
        if (!invalid) {
            const long fixed_sum = long(high_total) * 1048576L + long(low_total);
            const float mean = float(fixed_sum) * 0x1.0p-31f;
            const long rounded_mean_units = long(mean * 0x1.0p31f);
            const int residual_units = int(fixed_sum - rounded_mean_units);
            row_mean_hi = mean;
            row_mean_lo = float(residual_units) * 0x1.0p-31f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row_invalid != 0u) {
        if (lane < inkling2_cold_p4_words)
            destination[row * inkling2_cold_p4_words + lane] = 0u;
        if (lane == 0u)
            atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
        return;
    }

    // The mean expansion is exact: mean_hi is the correctly rounded Float32
    // CPU statistic, and mean_lo stores the remaining fixed-point bits.  The
    // double-single square/sum keeps sigma far more accurate than Float32; a
    // conservative midpoint guard sends rows too close to Float32 rounding
    // boundaries to the CPU reference.
    Inkling2ColdP4DoubleSingle delta = inkling2_cold_p4_ds_add(
        {value, 0.0f}, {-row_mean_hi, -row_mean_lo});
    Inkling2ColdP4DoubleSingle square = inkling2_cold_p4_ds_multiply(delta, delta);
    for (uint offset = 1u; offset < 32u; offset <<= 1u) {
        Inkling2ColdP4DoubleSingle peer = {
            simd_shuffle_xor(square.hi, ushort(offset)),
            simd_shuffle_xor(square.lo, ushort(offset)),
        };
        square = inkling2_cold_p4_ds_add(square, peer);
    }
    if (simd_lane == 0u) {
        square_hi_sums[simd_group] = square.hi;
        square_lo_sums[simd_group] = square.lo;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        Inkling2ColdP4DoubleSingle squared_sum = {0.0f, 0.0f};
        for (uint group = 0u; group < 4u; ++group) {
            squared_sum = inkling2_cold_p4_ds_add(
                squared_sum,
                {square_hi_sums[group], square_lo_sums[group]});
        }

        // The CPU divides its Float64 squared-deviation total by 128.  Scaling
        // the expansion by 2^-7 is exact and does not change its rounding.
        Inkling2ColdP4DoubleSingle variance = {
            squared_sum.hi * 0x1.0p-7f,
            squared_sum.lo * 0x1.0p-7f,
        };
        if (variance.hi == 0.0f && variance.lo == 0.0f) {
            row_sigma = 0.0f;
            row_sigma_ambiguous = 0u;
        } else {
            const float initial = precise::sqrt(variance.hi);
            const Inkling2ColdP4DoubleSingle initial_square =
                inkling2_cold_p4_ds_multiply({initial, 0.0f}, {initial, 0.0f});
            const Inkling2ColdP4DoubleSingle residual =
                inkling2_cold_p4_ds_subtract(variance, initial_square);
            const float correction = precise::divide(
                residual.hi + residual.lo, 2.0f * initial);
            const Inkling2ColdP4DoubleSingle refined =
                inkling2_cold_p4_ds_add({initial, 0.0f}, {correction, 0.0f});
            row_sigma = refined.hi + refined.lo;

            // A 2^-32 relative exclusion band is much wider than the expected
            // double-single reduction error.  Rows inside it use the exact
            // CPU Float64 sqrt and rounding path.
            const uint sigma_bits = as_type<uint>(refined.hi);
            const float neighbor = as_type<float>(
                refined.lo >= 0.0f ? sigma_bits + 1u : sigma_bits - 1u);
            const float half_gap = abs(neighbor - refined.hi) * 0.5f;
            const float midpoint_distance = half_gap - abs(refined.lo);
            const float guard = refined.hi * 0x1.0p-32f;
            row_sigma_ambiguous = midpoint_distance <= guard ? 1u : 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float normalized = 0.0f;
    if (row_sigma == 0.0f) {
        normalized = 0.0f;
    } else {
        const float centered = value - row_mean_hi;
        normalized = precise::divide(centered, row_sigma);
    }
    bool near_boundary = false;
    row_codes[lane] = uchar(inkling2_cold_p4_quantize(normalized, near_boundary));
    const bool simd_near_boundary = simd_any(near_boundary);
    if (simd_lane == 0u)
        repair_groups[simd_group] = simd_near_boundary ? 1u : 0u;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        bool needs_repair = row_sigma_ambiguous != 0u;
        for (uint group = 0u; group < 4u; ++group)
            needs_repair = needs_repair || repair_groups[group] != 0u;
        if (needs_repair) {
            const uint slot = atomic_fetch_add_explicit(status + 1, 1u, memory_order_relaxed);
            repair_rows[slot] = row;
        }
    }

    if (lane < inkling2_cold_p4_words) {
        device uint *packed_row = destination + row * inkling2_cold_p4_words;
        if (lane == 0u) {
            packed_row[0] = as_type<uint>(row_mean_hi);
        } else if (lane == 1u) {
            packed_row[1] = as_type<uint>(row_sigma);
        } else {
            const uint word = lane - 2u;
            uint packed = 0u;
            for (uint nibble = 0u; nibble < 8u; ++nibble)
                packed |= uint(row_codes[word * 8u + nibble]) << (nibble * 4u);
            packed_row[lane] = packed;
        }
    }
}
