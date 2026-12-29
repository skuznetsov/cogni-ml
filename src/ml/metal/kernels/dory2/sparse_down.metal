#include <metal_stdlib>
using namespace metal;

#if (defined(DORY2_GATHER_SPARSE6) || defined(DORY2_BUNDLE_SPARSE6)) && !defined(DORY2_COMPACT_SPARSE6)
#error "Sparse6 gather and bundle require the compact layout"
#endif
#if defined(DORY2_PACKET_SPARSE6) && \
    (!defined(DORY2_FIRST_SPARSE6) || !defined(DORY2_PLANE_SPARSE6) || \
     !defined(DORY2_COMPACT_SPARSE6) || defined(DORY2_GATHER_SPARSE6) || \
     defined(DORY2_BUNDLE_SPARSE6) || defined(DORY2_PLANE_BASE_SPARSE6) || \
     defined(DORY2_SERIAL_SPARSE6) || defined(DORY2_SHARED_SPARSE_D))
#error "Sparse6 packet mode requires first-active full-size compact four-way planes"
#endif
#if defined(DORY2_PLANE_BASE_SPARSE6) && (!defined(DORY2_PLANE_SPARSE6) || defined(DORY2_COMPACT_SPARSE6))
#error "Sparse6 plane-base addressing requires the expanded plane layout"
#endif
#if defined(DORY2_RESIDUAL_FAST6) && \
    (!defined(DORY2_FIRST_SPARSE6) || !defined(DORY2_PLANE_SPARSE6) || \
     defined(DORY2_COMPACT_SPARSE6) || defined(DORY2_SERIAL_SPARSE6) || \
     defined(DORY2_SHARED_SPARSE_D) || defined(DORY2_PLANE_BASE_SPARSE6) || \
     defined(DORY2_GATHER_SPARSE6) || defined(DORY2_BUNDLE_SPARSE6))
#error "Residual fast6 requires first-active expanded four-way sparse6 planes"
#endif
#if defined(DORY2_PACKED_Q6) && \
    (!defined(DORY2_FIRST_SPARSE6) || !defined(DORY2_PLANE_SPARSE6) || \
     defined(DORY2_COMPACT_SPARSE6) || defined(DORY2_SERIAL_SPARSE6) || \
     defined(DORY2_SHARED_SPARSE_D) || defined(DORY2_PLANE_BASE_SPARSE6) || \
     defined(DORY2_GATHER_SPARSE6) || defined(DORY2_BUNDLE_SPARSE6) || \
     defined(DORY2_PACKET_SPARSE6) || defined(DORY2_SIGNED_SPARSE6) || \
     defined(DORY2_RESIDUAL_FAST6))
#error "Packed Q6 dot requires first-active expanded four-way sparse6 planes"
#endif

// The default layout stores 64 words per original Q6_K block: four
// six-bit codes plus their signed scale. Compact mode stores the same
// 64 groups in 96-byte planar payloads (32 low16 values, then 32 high8
// values) and stores each physical scale once in a transposed plane.
// Bundle mode places each scale vector after its four code packets instead.
// Packet4 interleaves four tiles with the same activation mask. Each
// 96-byte code packet stores 32 low16 values and 32 high8 values; four
// slots share a 128-byte scale vector. Each tile keeps its d array.
#ifdef DORY2_COMPACT_SPARSE6
constant uint DOWN_Q6_CODE_BYTES = 48u * 64u * 96u;
constant uint DOWN_SCALE_BYTES = 48u * 16u * 32u;
#if !defined(DORY2_BUNDLE_SPARSE6) && !defined(DORY2_PACKET_SPARSE6)
constant uint DOWN_SCALE_OFFSET = DOWN_Q6_CODE_BYTES;
#endif
constant uint DOWN_D_OFFSET = DOWN_Q6_CODE_BYTES + DOWN_SCALE_BYTES;
constant uint DOWN_TILE_BYTES = 48u * 32u * 210u;
#else
constant uint DOWN_D_OFFSET = 48u * 32u * 256u;
constant uint DOWN_TILE_BYTES = 48u * 32u * 258u;
#endif

// The optional plane interleaves four neighboring reduction lanes at each
// window and code group. Each SIMD group still accesses 32 consecutive output
// lanes. The scale and d planes and tile stride are unchanged.
#if !defined(DORY2_BUNDLE_SPARSE6) && !defined(DORY2_PACKET_SPARSE6)
static inline uint dory2_sparse6_code_group(uint sg, uint k, uint g) {
#ifdef DORY2_PLANE_SPARSE6
    return (((sg / 4u) * 24u + k) * 4u + g) * 4u + sg % 4u;
#else
    return (sg * 24u + k) * 4u + g;
#endif
}
#endif

#ifdef DORY2_PACKED_Q6
// Inject the six-bit fields into binary16 mantissas. Spacing at 1024 is
// one, so subtracting 1056 produces exact signed codes in [-32, 31].
// Keep the running sum and all products in their original FP32 order.
static inline float dory2_sparse6_packed_dot(uint q, float4 y, float sum) {
    const ushort4 fields = ushort4(q, q >> 6u, q >> 12u, q >> 18u) & ushort4(63u);
    const half4 biased = as_type<half4>(fields | ushort4(0x6400u));
    const float4 codes = float4(biased - half4(1056.f));
    #pragma clang loop unroll(full)
    for (uint l = 0; l < 4u; ++l) sum += y[l] * codes[l];
    return sum;
}
#endif

#ifdef DORY2_COMPACT_SPARSE6
static inline uint dory2_sparse6_scale_index(uint slot, uint g) {
    return (slot / 8u) * 8u + ((slot % 8u) / 4u) + 2u * g;
}
#ifdef DORY2_BUNDLE_SPARSE6
// A frame holds four code packets sharing one physical scale vector.
// Consecutive frames pair the two block parities for each scale.
static inline uint dory2_sparse6_frame(uint ix, uint k, uint scale_index) {
    return k * 32u + scale_index * 2u + ix;
}
#endif
#endif

kernel void dory2_pack_sparse_down(
    device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    device const uchar *row = src + (group.x * 32u + lane) * 48u * 210u;
    device const uchar *b = row + group.y * 210u;
#ifdef DORY2_PACKET_SPARSE6
    const uint tile = group.x;
    const uint sub = tile % 4u;
    const uint slab = (tile / 4u) * 4u * DOWN_TILE_BYTES;
    device uchar *p = dst + slab;
#else
    device uchar *p = dst + group.x * DOWN_TILE_BYTES;
#endif
#ifndef DORY2_COMPACT_SPARSE6
    device uint *words = reinterpret_cast<device uint*>(p);
#endif
    for (uint slot = 0; slot < 16u; ++slot) {
#if !defined(DORY2_BUNDLE_SPARSE6) && !defined(DORY2_PACKET_SPARSE6)
        const uint sg = 2u * slot + (group.y & 1u);
#endif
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
#ifdef DORY2_COMPACT_SPARSE6
            const uint scale_index = dory2_sparse6_scale_index(slot, j);
#ifdef DORY2_PACKET_SPARSE6
            const uint frame = (group.y / 2u) * 32u + scale_index * 2u + (group.y & 1u);
            const uint code_base = (4u * frame + (slot % 4u)) * 384u + sub * 96u;
            const uint scale_base = 4u * DOWN_Q6_CODE_BYTES + frame * 128u + sub * 32u;
#elif defined(DORY2_BUNDLE_SPARSE6)
            const uint frame_base = dory2_sparse6_frame(group.y & 1u, group.y / 2u, scale_index) * 416u;
            const uint code_base = frame_base + (slot % 4u) * 96u;
#else
            const uint code_base = dory2_sparse6_code_group(sg, group.y / 2u, j) * 96u;
#endif
            *reinterpret_cast<device ushort*>(p + code_base + lane * 2u) = ushort(word);
            p[code_base + 64u + lane] = uchar(word >> 16u);
            // Each scale is shared by the four adjacent slots in one
            // physical 16-code group, so write it only on the first slot.
            if ((slot % 4u) == 0u) {
#ifdef DORY2_PACKET_SPARSE6
                p[scale_base + lane] = uchar(scale);
#else
#ifdef DORY2_BUNDLE_SPARSE6
                p[frame_base + 384u + lane] = uchar(scale);
#else
                p[DOWN_SCALE_OFFSET + (group.y * 16u + scale_index) * 32u + lane] = uchar(scale);
#endif
#endif
            }
#else
            const uint code_group = dory2_sparse6_code_group(sg, group.y / 2u, j);
            word |= scale << 24u;
            words[code_group * 32u + lane] = word;
#endif
        }
    }
#ifdef DORY2_PACKET_SPARSE6
    reinterpret_cast<device ushort*>(p + 4u * DOWN_D_OFFSET + sub * (48u * 64u))[group.y * 32u + lane] =
        *reinterpret_cast<device const ushort*>(b + 208u);
#else
    reinterpret_cast<device ushort*>(p + DOWN_D_OFFSET)[group.y * 32u + lane] =
        *reinterpret_cast<device const ushort*>(b + 208u);
#endif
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
    uint2 required,
#ifdef DORY2_PACKET_SPARSE6
    uint sub,
#endif
    uint sg, uint lane)
{
    const uint ix = sg & 1u;
    const uint slot = sg / 2u;
#if defined(DORY2_GATHER_SPARSE6) || defined(DORY2_BUNDLE_SPARSE6)
    // Each lane loads one aligned word. Shuffles recover this lane's low16,
    // high8 and signed scale from the words loaded by the group.
    const ushort low_lane = ushort(lane / 2u);
    const ushort high_lane = ushort(16u + lane / 4u);
    const ushort scale_lane = ushort(24u + lane / 4u);
    const uint low_shift = (lane % 2u) * 16u;
    const uint byte_shift = (lane % 4u) * 8u;
#endif
#if !defined(DORY2_COMPACT_SPARSE6) && !defined(DORY2_PLANE_SPARSE6)
    device const uint *words = reinterpret_cast<device const uint*>(p) + sg * 24u * 4u * 32u;
#endif
    float sum = 0.0f;
    const uint4 active_masks = masks[sg] | required[ix];
    uint active = active_masks.x | active_masks.y | active_masks.z | active_masks.w;
#ifdef DORY2_PLANE_BASE_SPARSE6
    device const uint *stripe = reinterpret_cast<device const uint*>(p) +
        (sg / 4u) * (24u * 512u) + (sg & 3u) * 32u + lane;
#endif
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
#ifdef DORY2_PLANE_BASE_SPARSE6
        device const uint *base = stripe + k * 512u;
#endif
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
#ifdef DORY2_COMPACT_SPARSE6
                const uint scale_index = dory2_sparse6_scale_index(slot, g);
#ifdef DORY2_PACKET_SPARSE6
                const uint frame = k * 32u + scale_index * 2u + ix;
                const uint code_base = (4u * frame + (slot % 4u)) * 384u + sub * 96u;
                const uint scale_base = 4u * DOWN_Q6_CODE_BYTES + frame * 128u + sub * 32u;
#else
#ifdef DORY2_BUNDLE_SPARSE6
                const uint frame_base = dory2_sparse6_frame(ix, k, scale_index) * 416u;
                const uint code_base = frame_base + (slot % 4u) * 96u;
                const uint scale_base = frame_base + 384u;
#else
                const uint code_group = dory2_sparse6_code_group(sg, k, g);
                const uint code_base = code_group * 96u;
                const uint scale_base = DOWN_SCALE_OFFSET + (b * 16u + scale_index) * 32u;
#endif
#endif
#if defined(DORY2_GATHER_SPARSE6) || defined(DORY2_BUNDLE_SPARSE6)
                const uint word_index = lane < 24u ? lane : (scale_base - code_base) / 4u + lane - 24u;
                const uint word = reinterpret_cast<device const uint*>(p + code_base)[word_index];
                const uint low = (simd_shuffle(word, low_lane) >> low_shift) & 0xffffu;
                const uint high = (simd_shuffle(word, high_lane) >> byte_shift) & 0xffu;
                const uint q = low | (high << 16u);
                sc[j] = char((simd_shuffle(word, scale_lane) >> byte_shift) & 0xffu);
#else
                const uint q = uint(*reinterpret_cast<device const ushort*>(p + code_base + lane * 2u)) |
                               (uint(p[code_base + 64u + lane]) << 16u);
                sc[j] = char(p[scale_base + lane]);
#endif
#elif defined(DORY2_PLANE_SPARSE6)
#ifdef DORY2_PLANE_BASE_SPARSE6
                const uint q = base[g * 128u];
#else
                const uint code_group = dory2_sparse6_code_group(sg, k, g);
                const uint q = reinterpret_cast<device const uint*>(p)[code_group * 32u + lane];
#endif
                sc[j] = char(q >> 24u);
#else
                const uint q = words[(k * 4u + g) * 32u + lane];
                sc[j] = char(q >> 24u);
#endif
                const float4 y = v[8u * g];
#ifdef DORY2_PACKED_Q6
                sums[j] = dory2_sparse6_packed_dot(q, y, sums[j]);
#else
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
#endif
            }
        }
        sum += d * (sums[0] * sc[0] + sums[1] * sc[1] + sums[2] * sc[2] + sums[3] * sc[3]);
    }
    return sum;
}

template<bool Add = false>
static inline void dory2_sparse_down_rows(
    uint partial_pitch,
    device const uchar *packed, device const float4 *x, device float *output,
    device const uint4 *masks, device const float *gate, threadgroup float *partial,
#ifdef DORY2_SHARED_SPARSE_D
    threadgroup ushort *shared_d,
#endif
    uint tile, uint lane, uint sg)
{
    const uint2 required = reinterpret_cast<device const uint2*>(packed + 96u * DOWN_TILE_BYTES)[tile];
#ifdef DORY2_PACKET_SPARSE6
    const uint sub = tile % 4u;
    const uint slab = (tile / 4u) * 4u * DOWN_TILE_BYTES;
    device const uchar *p = packed + slab;
#else
    device const uchar *p = packed + tile * DOWN_TILE_BYTES;
#endif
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
#ifdef DORY2_PACKET_SPARSE6
    device const half *d = reinterpret_cast<device const half*>(
        p + 4u * DOWN_D_OFFSET + sub * (48u * 64u));
#else
    device const half *d = reinterpret_cast<device const half*>(p + DOWN_D_OFFSET);
#endif
#endif
    // One or two complete columns per SIMD group. The reduction order
    // within each column stays identical for either scratch pitch.
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32u / groups; ++i) {
        const uint col = sg + groups * i;
        partial[col * partial_pitch + lane] = dory2_sparse_down_lane(p, x, masks, d, required,
#ifdef DORY2_PACKET_SPARSE6
                                                                      sub,
#endif
                                                                      col, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Transpose back before simd_sum to keep the dense FP32 reduction.
    const float total = simd_sum(partial[lane * partial_pitch + sg]);
#ifdef DORY2_SERIAL_SPARSE6
    const float total1 = simd_sum(partial[lane * partial_pitch + sg + 16u]);
#endif
    if (lane == 0u) {
        const uint dst = tile * 32u + sg;
        output[dst] = gate ? output[dst] + (1.0f + gate[dst]) * total :
                    (Add ? output[dst] + total : total);
#ifdef DORY2_SERIAL_SPARSE6
        const uint dst1 = dst + 16u;
        output[dst1] = gate ? output[dst1] + (1.0f + gate[dst1]) * total1 :
                     (Add ? output[dst1] + total1 : total1);
#endif
    }
}

// The cooperative reader needs the full 32-column group. Without the
// explicit limit the M2 Max compiler can cap it at 832 threads, causing
// the host to discard the optional sparse cache. Paired columns use 512.
#if (defined(DORY2_GATHER_SPARSE6) || defined(DORY2_PACKET_SPARSE6)) && !defined(DORY2_SERIAL_SPARSE6)
[[max_total_threads_per_threadgroup(1024)]]
#endif
kernel void dory2_sparse_down(
    device const uchar *packed [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device float *output [[buffer(2)]], device const uint4 *masks [[buffer(3)]],
    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32 * 32];
#ifdef DORY2_SHARED_SPARSE_D
    threadgroup ushort shared_d[48u * 32u];
    dory2_sparse_down_rows<false>(32u, packed, x, output, masks, nullptr, partial, shared_d, tile, lane, sg);
#else
    dory2_sparse_down_rows<false>(32u, packed, x, output, masks, nullptr, partial, tile, lane, sg);
#endif
}

#if (defined(DORY2_GATHER_SPARSE6) || defined(DORY2_PACKET_SPARSE6)) && !defined(DORY2_SERIAL_SPARSE6)
[[max_total_threads_per_threadgroup(1024)]]
#endif
kernel void dory2_sparse_down_add(
    device const uchar *packed [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device float *hidden [[buffer(2)]], device const uint4 *masks [[buffer(3)]],
    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32u * 32u];
#ifdef DORY2_SHARED_SPARSE_D
    threadgroup ushort shared_d[48u * 32u];
    dory2_sparse_down_rows<true>(32u, packed, x, hidden, masks, nullptr, partial, shared_d, tile, lane, sg);
#else
    dory2_sparse_down_rows<true>(32u, packed, x, hidden, masks, nullptr, partial, tile, lane, sg);
#endif
}

#if (defined(DORY2_GATHER_SPARSE6) || defined(DORY2_PACKET_SPARSE6)) && !defined(DORY2_SERIAL_SPARSE6)
[[max_total_threads_per_threadgroup(1024)]]
#endif
kernel void dory2_sparse_down_residual(
    device const uchar *packed [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device float *hidden [[buffer(2)]], device const uint4 *masks [[buffer(3)]],
    device const float *gate [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    // Change only the transposed read stride. Keep all 32 products in
    // their original reduction lanes, with one barrier in either layout.
#ifdef DORY2_RESIDUAL_FAST6
    constexpr uint pitch = 33u;
#else
    constexpr uint pitch = 32u;
#endif
    threadgroup float partial[32u * pitch];
#ifdef DORY2_SHARED_SPARSE_D
    threadgroup ushort shared_d[48u * 32u];
    dory2_sparse_down_rows<false>(pitch, packed, x, hidden, masks, gate, partial, shared_d, tile, lane, sg);
#else
    dory2_sparse_down_rows<false>(pitch, packed, x, hidden, masks, gate, partial, tile, lane, sg);
#endif
}
