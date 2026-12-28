#include <metal_stdlib>
using namespace metal;

// The default layout stores 64 words per original Q6_K block: four
// six-bit codes plus their signed scale. Compact mode stores the same
// 64 groups in 96-byte planar payloads (32 low16 values, then 32 high8
// values) and stores each physical scale once in a transposed plane.
#ifdef DORY2_COMPACT_SPARSE6
constant uint DOWN_Q6_CODE_BYTES = 48u * 64u * 96u;
constant uint DOWN_SCALE_BYTES = 48u * 16u * 32u;
constant uint DOWN_SCALE_OFFSET = DOWN_Q6_CODE_BYTES;
constant uint DOWN_D_OFFSET = DOWN_Q6_CODE_BYTES + DOWN_SCALE_BYTES;
constant uint DOWN_TILE_BYTES = 48u * 32u * 210u;
#else
constant uint DOWN_D_OFFSET = 48u * 32u * 256u;
constant uint DOWN_TILE_BYTES = 48u * 32u * 258u;
#endif

// The optional plane interleaves four neighboring reduction lanes at each
// window and code group. Each SIMD group still accesses 32 consecutive output
// lanes. The scale and d planes and tile stride are unchanged.
static inline uint dory2_sparse6_code_group(uint sg, uint k, uint g) {
#ifdef DORY2_PLANE_SPARSE6
    return (((sg / 4u) * 24u + k) * 4u + g) * 4u + sg % 4u;
#else
    return (sg * 24u + k) * 4u + g;
#endif
}

kernel void dory2_pack_sparse_down(
    device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    device const uchar *row = src + (group.x * 32u + lane) * 48u * 210u;
    device const uchar *b = row + group.y * 210u;
    device uchar *p = dst + group.x * DOWN_TILE_BYTES;
#ifndef DORY2_COMPACT_SPARSE6
    device uint *words = reinterpret_cast<device uint*>(p);
#endif
    for (uint slot = 0; slot < 16u; ++slot) {
        const uint sg = 2u * slot + (group.y & 1u);
        const uint ip = slot / 8u, off = (slot % 8u) * 4u;
        for (uint j = 0; j < 4u; ++j) {
            const uint scale = b[192u + ip * 8u + off / 16u + 2u * j];
            uint word = 0u;
            #pragma clang loop unroll(full)
            for (uint l = 0; l < 4u; ++l) {
                const uint lo = b[ip * 64u + off + l + (j % 2u) * 32u];
                const uint hi = b[128u + ip * 32u + off + l];
                const uint q = ((lo >> (j / 2u * 4u)) & 15u) | (((hi >> (2u * j)) & 3u) << 4u);
                word |= q << (6u * l);
            }
#ifdef DORY2_SIGNED_SPARSE6
            // Toggle each six-bit sign bit so signed shifts decode q - 32.
            word ^= 0x00820820u;
#endif
            const uint code_group = dory2_sparse6_code_group(sg, group.y / 2u, j);
#ifdef DORY2_COMPACT_SPARSE6
            const uint code_base = code_group * 96u;
            *reinterpret_cast<device ushort*>(p + code_base + lane * 2u) = ushort(word);
            p[code_base + 64u + lane] = uchar(word >> 16u);
            // Each scale is shared by the four adjacent slots in one
            // physical 16-code group, so write it only on the first slot.
            if ((slot % 4u) == 0u) {
                const uint scale_index = ip * 8u + off / 16u + 2u * j;
                p[DOWN_SCALE_OFFSET + (group.y * 16u + scale_index) * 32u + lane] = uchar(scale);
            }
#else
            word |= scale << 24u;
            words[code_group * 32u + lane] = word;
#endif
        }
    }
    reinterpret_cast<device ushort*>(p + DOWN_D_OFFSET)[group.y * 32u + lane] =
        *reinterpret_cast<device const ushort*>(b + 208u);
    // A nonfinite d must still multiply zero. Mark that block for the
    // whole tile, even if all four activation masks would skip it.
    if (group.y == 0u) {
        uint2 required = 0u;
        for (uint i = 0; i < 48u; ++i) {
            const ushort bits = *reinterpret_cast<device const ushort*>(row + i * 210u + 208u);
            if ((bits & 0x7c00u) == 0x7c00u) required[i % 2u] |= 1u << (i / 2u);
        }
        required = simd_or(required);
        if (lane == 0u) reinterpret_cast<device uint2*>(dst + 96u * DOWN_TILE_BYTES)[group.x] = required;
    }
}

// Four 24-bit masks per dense GEMV lane, one per float4 in its window.
// Only +0 can be skipped. For nonzero magnitudes in [2^-64, 2^64], FP32
// inputs are multiples of 2^-87. With integer codes/scales and finite
// half d, products stay multiples of 2^-111 and bounded sums cannot
// overflow. Adding zero to a sum initialized to +0 preserves its bits.
// Other inputs force all four masks for the original lane.
kernel void dory2_sparse_down_mask(
    device const float4 *x [[buffer(0)]], device uint4 *masks [[buffer(1)]],
    uint original [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    uint4 active = 0u;
    bool dense = false;
    if (lane < 24u) {
        const uint b = original % 2u + 2u * lane;
        const uint start = b * 64u + original / 16u * 32u + (original / 2u) % 8u;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            const uint4 bits = as_type<uint4>(x[start + 8u * j]);
            const uint4 mag = bits & 0x7fffffffu;
            active[j] = uint(any(bits != 0u));
            dense |= any((bits != 0u) & ((mag < 0x1f800000u) | (mag > 0x5f800000u)));
        }
    }
    const uint4 mask = simd_sum(active << lane);
    const bool all_blocks = simd_any(dense);
    if (lane == 0u) masks[original] = all_blocks ? uint4(0xffffffu) : mask;
}

// One original reduction lane, with windows visited in ascending order.
// The caller can schedule two lanes serially without merging their masks.
static inline float dory2_sparse_down_lane(
    device const uchar *p, device const float4 *x, device const uint4 *masks,
#ifdef DORY2_SHARED_SPARSE_D
    threadgroup const ushort *shared_d,
#else
    device const half *scales,
#endif
    uint2 required, uint sg, uint lane)
{
    const uint ix = sg & 1u;
    const uint slot = sg / 2u;
#if !defined(DORY2_COMPACT_SPARSE6) && !defined(DORY2_PLANE_SPARSE6)
    device const uint *words = reinterpret_cast<device const uint*>(p) + sg * 24u * 4u * 32u;
#endif
    float sum = 0.0f;
    const uint4 active_masks = masks[sg] | required[ix];
    uint active = active_masks.x | active_masks.y | active_masks.z | active_masks.w;
#ifdef DORY2_FIRST_SPARSE6
    // Encode the first set group (x=0, y=1, z=2, w=3) for all 24 windows.
    // Each bit in later also requires an earlier group in the same window.
    const uint low = ~active_masks.x & (active_masks.y | ~active_masks.z);
    const uint high = ~(active_masks.x | active_masks.y);
    const uint4 later = active_masks & uint4(0u, active_masks.x,
        active_masks.x | active_masks.y, active_masks.x | active_masks.y | active_masks.z);
#endif
    for (; active; active &= active - 1u) {
        const uint k = ctz(active), b = ix + 2u * k, bit = 1u << k;
        device const float4 *v = x + b * 64u + (slot / 8u) * 32u + slot % 8u;
#ifdef DORY2_SHARED_SPARSE_D
        const half d = as_type<half>(shared_d[b * 32u + lane]);
#else
        const half d = scales[b * 32u + lane];
#endif
        float4 sums = 0.0f;
        char4 sc = 0;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
#ifdef DORY2_FIRST_SPARSE6
            // Slot zero always has a load. Skip its original slot and keep
            // every later contribution in place for the FP32 reduction.
            if (j == 0u || (later[j] & bit)) {
                const uint g = j == 0u ? (((low >> k) & 1u) | (((high >> k) & 1u) << 1u)) : j;
#else
            if (active_masks[j] & bit) {
                const uint g = j;
#endif
#if defined(DORY2_COMPACT_SPARSE6) || defined(DORY2_PLANE_SPARSE6)
                const uint code_group = dory2_sparse6_code_group(sg, k, g);
#endif
#ifdef DORY2_COMPACT_SPARSE6
                const uint code_base = code_group * 96u;
                const uint q = uint(*reinterpret_cast<device const ushort*>(p + code_base + lane * 2u)) |
                               (uint(p[code_base + 64u + lane]) << 16u);
                const uint scale_index = (slot / 8u) * 8u + ((slot % 8u) / 4u) + 2u * g;
                sc[j] = char(p[DOWN_SCALE_OFFSET + (b * 16u + scale_index) * 32u + lane]);
#else
#ifdef DORY2_PLANE_SPARSE6
                const uint q = reinterpret_cast<device const uint*>(p)[code_group * 32u + lane];
#else
                const uint q = words[(k * 4u + g) * 32u + lane];
#endif
                sc[j] = char(q >> 24u);
#endif
                const float4 y = v[8u * g];
#ifdef DORY2_SIGNED_SPARSE6
                const int4 codes = int4(
                    as_type<int>(q << 26u) >> 26,
                    as_type<int>(q << 20u) >> 26,
                    as_type<int>(q << 14u) >> 26,
                    as_type<int>(q << 8u) >> 26);
                sums[j] += y[0] * codes[0];
                sums[j] += y[1] * codes[1];
                sums[j] += y[2] * codes[2];
                sums[j] += y[3] * codes[3];
#else
                #pragma clang loop unroll(full)
                for (uint l = 0; l < 4u; ++l)
                    sums[j] += y[l] * (int((q >> (6u * l)) & 63u) - 32);
#endif
            }
        }
        sum += d * (sums[0] * sc[0] + sums[1] * sc[1] + sums[2] * sc[2] + sums[3] * sc[3]);
    }
    return sum;
}

static inline void dory2_sparse_down_rows(
    device const uchar *packed, device const float4 *x, device float *output,
    device const uint4 *masks, device const float *gate, threadgroup float *partial,
#ifdef DORY2_SHARED_SPARSE_D
    threadgroup ushort *shared_d,
#endif
    uint tile, uint lane, uint sg)
{
    const uint2 required = reinterpret_cast<device const uint2*>(packed + 96u * DOWN_TILE_BYTES)[tile];
    device const uchar *p = packed + tile * DOWN_TILE_BYTES;
#ifdef DORY2_SERIAL_SPARSE6
    constexpr uint groups = 16u;
#else
    constexpr uint groups = 32u;
#endif
#ifdef DORY2_SHARED_SPARSE_D
    // All groups reach this barrier even for empty masks.
    const uint tid = sg * 32u + lane;
    device const ushort *scales = reinterpret_cast<device const ushort*>(p + DOWN_D_OFFSET);
    for (uint i = tid; i < 48u * 32u; i += groups * 32u) shared_d[i] = scales[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const ushort *d = shared_d;
#else
    device const half *d = reinterpret_cast<device const half*>(p + DOWN_D_OFFSET);
#endif
    // One or two complete columns per SIMD group. The 32x32 partial
    // tile and the order within each column stay identical.
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32u / groups; ++i) {
        const uint col = sg + groups * i;
        partial[col * 32u + lane] = dory2_sparse_down_lane(p, x, masks, d, required, col, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Transpose back before simd_sum to keep the dense FP32 reduction.
    const float total = simd_sum(partial[lane * 32u + sg]);
#ifdef DORY2_SERIAL_SPARSE6
    const float total1 = simd_sum(partial[lane * 32u + sg + 16u]);
#endif
    if (lane == 0u) {
        const uint dst = tile * 32u + sg;
        output[dst] = gate ? output[dst] + (1.0f + gate[dst]) * total : total;
#ifdef DORY2_SERIAL_SPARSE6
        const uint dst1 = dst + 16u;
        output[dst1] = gate ? output[dst1] + (1.0f + gate[dst1]) * total1 : total1;
#endif
    }
}

kernel void dory2_sparse_down(
    device const uchar *packed [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device float *output [[buffer(2)]], device const uint4 *masks [[buffer(3)]],
    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32 * 32];
#ifdef DORY2_SHARED_SPARSE_D
    threadgroup ushort shared_d[48u * 32u];
    dory2_sparse_down_rows(packed, x, output, masks, nullptr, partial, shared_d, tile, lane, sg);
#else
    dory2_sparse_down_rows(packed, x, output, masks, nullptr, partial, tile, lane, sg);
#endif
}

kernel void dory2_sparse_down_residual(
    device const uchar *packed [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device float *hidden [[buffer(2)]], device const uint4 *masks [[buffer(3)]],
    device const float *gate [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32 * 32];
#ifdef DORY2_SHARED_SPARSE_D
    threadgroup ushort shared_d[48u * 32u];
    dory2_sparse_down_rows(packed, x, hidden, masks, gate, partial, shared_d, tile, lane, sg);
#else
    dory2_sparse_down_rows(packed, x, hidden, masks, gate, partial, tile, lane, sg);
#endif
}
