#include <metal_stdlib>
using namespace metal;

// Preserve GGUF codes and half scales. Expand the 12-byte packed scale
// and minimum table to two eight-byte records. Each selects four scales
// and four minima for one subgroup. Store the same word of 32 rows together.
constant uint Q4_CODE_BYTES = 48u * 32u * 128u;
constant uint Q4_TILE_BYTES = 48u * 32u * 148u;

// A 32-row tile holds 48 blocks per row, followed by a shared trailer
// of nonfinite-block masks at the end of the matrix.
kernel void dory2_pack_sparse_q4_down(
    device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    device const uchar *row = src + (group.x * 32u + lane) * 48u * 144u;
    device const uchar *block = row + group.y * 144u;
    device uchar *tile = dst + group.x * Q4_TILE_BYTES;
    device uint *head = reinterpret_cast<device uint*>(tile + Q4_CODE_BYTES);
    const uint4 hd = *reinterpret_cast<device const uint4*>(block);
    head[group.y * 32u + lane] = hd.x;
    for (uint half_idx = 0; half_idx < 2; ++half_idx) {
        const uint shift = half_idx * 16u;
        const ushort a = ushort(hd.y >> shift), b = ushort(hd.z >> shift), c = ushort(hd.w >> shift);
        const ushort4 scales = ushort4(a & 0x3f3fu, b & 0x3f3fu,
            (c & 0x0f0fu) | ((a & 0xc0c0u) >> 2u),
            ((c >> 4u) & 0x0f0fu) | ((b & 0xc0c0u) >> 2u));
        reinterpret_cast<device ushort4*>(head + 48u * 32u)[(group.y * 2u + half_idx) * 32u + lane] = scales;
    }
    device uint *words = reinterpret_cast<device uint*>(tile);
    const uint ix = group.y % 4u, wave = group.y / 4u;
    for (uint low = 0u; low < 8u; ++low) {
        const uint original = ix * 8u + low;
        for (uint k = 0u; k < 4u; ++k) {
            const uint offset = 16u + (k / 2u) * 64u + low * 8u + (k % 2u) * 4u;
            const uint word = *reinterpret_cast<device const uint*>(block + offset);
            words[((original * 12u + wave) * 4u + k) * 32u + lane] = word;
        }
    }
    // Record blocks whose half scales are nonfinite. Such blocks must
    // execute even for all-zero activations to preserve NaN behavior.
    if (group.y == 0u) {
        uint4 required = 0u;
        for (uint b = 0u; b < 48u; ++b) {
            const uint h = *reinterpret_cast<device const uint*>(row + b * 144u);
            if ((h & 0x00007c00u) == 0x00007c00u || (h & 0x7c000000u) == 0x7c000000u)
                required[b % 4u] |= 1u << (b / 4u);
        }
        required = simd_or(required);
        if (lane == 0u)
            reinterpret_cast<device uint4*>(dst + 96u * Q4_TILE_BYTES)[group.x] = required;
    }
}

// Scratch holds 32 uint4 active masks, then 32 * 12 float4 sums.
// A word contains four packed bytes, representing eight input values.
// The range guard prevents intermediate underflow or overflow. Negative
// zero, nonfinite values, or values outside the bound force dense execution
// for the original lane. The sum order matches dory2_q4_fixed.
kernel void dory2_sparse_q4_down_mask(
    device const float *x [[buffer(0)]], device uchar *scratch [[buffer(1)]],
    uint original [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    uint4 active = 0u;
    float4 sumy = 0.f;
    bool unsafe = false;
    if (lane < 12u) {
        const uint base = (original / 8u) * 256u + 64u * ((original % 8u) / 4u) +
                          8u * (original % 4u) + lane * 1024u;
        for (uint k = 0u; k < 4u; ++k) {
            const uint start = base + (k / 2u) * 128u + (k % 2u) * 4u;
            const uint4 lo = as_type<uint4>(*reinterpret_cast<device const float4*>(x + start));
            const uint4 hi = as_type<uint4>(*reinterpret_cast<device const float4*>(x + start + 32u));
            active[k] = uint(any(lo != 0u) || any(hi != 0u));
            const uint4 ml = lo & 0x7fffffffu, mh = hi & 0x7fffffffu;
            unsafe |= any((lo != 0u) & ((ml < 0x1f800000u) | (ml > 0x5f800000u))) ||
                      any((hi != 0u) & ((mh < 0x1f800000u) | (mh > 0x5f800000u)));
        }
        for (uint i = 0u; i < 8u; ++i) {
            sumy[0] += x[base + i];
            sumy[1] += x[base + 32u + i];
            sumy[2] += x[base + 128u + i];
            sumy[3] += x[base + 160u + i];
        }
        reinterpret_cast<device float4*>(scratch + 32u * 16u)[original * 12u + lane] = sumy;
    }
    const uint4 mask = simd_sum(active << lane);
    const bool dense = simd_any(unsafe);
    if (lane == 0u)
        reinterpret_cast<device uint4*>(scratch)[original] = dense ? uint4(0xfffu) : mask;
}

static inline float4 dory2_q4_word_acc(
    float4 acc, uint word, device const float *y)
{
#ifdef DORY2_PACKED_Q4
    // Each halfword feeds four independent sums. Keep the nibble
    // positions and the first/second product order of the dense dot.
    const ushort4 masks = ushort4(0x000fu, 0x0f00u, 0x00f0u, 0xf000u);
    const float4 first = float4(y[0], y[1], y[32], y[33]);
    const float4 second = float4(y[2], y[3], y[34], y[35]);
    acc += first * float4(ushort4(ushort(word)) & masks);
    acc += second * float4(ushort4(ushort(word >> 16u)) & masks);
#else
    const ushort2 a = as_type<ushort2>(word & 0x000f000fu);
    const ushort2 b = as_type<ushort2>(word & 0x0f000f00u);
    const ushort2 c = as_type<ushort2>(word & 0x00f000f0u);
    const ushort2 d = as_type<ushort2>(word & 0xf000f000u);
#ifdef DORY2_FAST_SPARSE
    // Spell out the two packed pairs so this variant has no loop control.
    // Each accumulator still receives its products in i order.
    acc[0] += y[0] * a[0];
    acc[1] += y[1] * b[0];
    acc[2] += y[32] * c[0];
    acc[3] += y[33] * d[0];
    acc[0] += y[2] * a[1];
    acc[1] += y[3] * b[1];
    acc[2] += y[34] * c[1];
    acc[3] += y[35] * d[1];
#else
    for (uint i = 0u; i < 2u; ++i) {
        acc[0] += y[2u * i] * a[i];
        acc[1] += y[2u * i + 1u] * b[i];
        acc[2] += y[2u * i + 32u] * c[i];
        acc[3] += y[2u * i + 33u] * d[i];
    }
#endif
#endif
    return acc;
}

kernel void dory2_sparse_q4_down_residual(
    device const uchar *packed [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *out [[buffer(2)]], device const uchar *scratch [[buffer(3)]],
    device const float *gate [[buffer(4)]], uint tile_index [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint original [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32 * 32];
    device const uchar *tile = packed + tile_index * Q4_TILE_BYTES;
    const uint4 required = reinterpret_cast<device const uint4*>(packed + 96u * Q4_TILE_BYTES)[tile_index];
    // Each original lane owns 12 blocks, with ix = original / 8.
    const uint4 active = reinterpret_cast<device const uint4*>(scratch)[original] | required[original / 8u];
    device const uint *words = reinterpret_cast<device const uint*>(tile);
    device const uint *headers = reinterpret_cast<device const uint*>(tile + Q4_CODE_BYTES);
    device const uint2 *scales = reinterpret_cast<device const uint2*>(headers + 48u * 32u);
    device const float4 *sums = reinterpret_cast<device const float4*>(scratch + 32u * 16u);
    const uint ix = original / 8u, iq = (original % 8u) / 4u, ir = original % 4u;
    float sum = 0.f;
    for (uint waves = active.x | active.y | active.z | active.w; waves; waves &= waves - 1u) {
        const uint wave = ctz(waves);
        const uint bit = 1u << wave;
        const uint b = wave * 4u + ix;
        const half2 dh = as_type<half2>(headers[b * 32u + lane]);
        const uint2 record = scales[(b * 2u + iq) * 32u + lane];
        const uchar4 sc_lo = as_type<uchar4>(record.x), sc_hi = as_type<uchar4>(record.y);
        float4 acc1 = 0.f, acc2 = 0.f;
        device const float *y = x + ix * 256u + 64u * iq + 8u * ir + wave * 1024u;
        for (uint k = 0u; k < 4u; ++k) {
            if (active[k] & bit) {
                const uint word = words[((original * 12u + wave) * 4u + k) * 32u + lane];
                device const float *v = y + (k / 2u) * 128u + (k % 2u) * 4u;
                if (k < 2u) acc1 = dory2_q4_word_acc(acc1, word, v);
                else acc2 = dory2_q4_word_acc(acc2, word, v);
            }
        }
        const float4 sumy = sums[original * 12u + wave];
        sum += dh[0] * ((acc1[0] + (1.f/256.f) * acc1[1]) * sc_lo[0] +
                        (acc1[2] + (1.f/256.f) * acc1[3]) * sc_lo[1] * (1.f/16.f) +
                        (acc2[0] + (1.f/256.f) * acc2[1]) * sc_hi[0] +
                        (acc2[2] + (1.f/256.f) * acc2[3]) * sc_hi[1] * (1.f/16.f)) -
               dh[1] * (sumy[0] * sc_lo[2] + sumy[1] * sc_lo[3] + sumy[2] * sc_hi[2] + sumy[3] * sc_hi[3]);
    }
    partial[original * 32u + lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = simd_sum(partial[lane * 32u + original]);
    if (lane == 0u) {
        const uint dst = tile_index * 32u + original;
        out[dst] += (1.0f + gate[dst]) * total;
    }
}
