#include <metal_stdlib>
using namespace metal;

// Transpose the 48 Q6_K blocks of 32 adjacent rows together. Each of the
// 16 input windows then has three contiguous planes of 32 code words.
// Preserve the original 210 bytes per block, including all scales and d.
constant uint DOWN_TILE_BYTES = 48u * 32u * 210u;

kernel void dory2_pack_sparse_down(
    device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    device const uchar *row = src + (group.x * 32u + lane) * 48u * 210u;
    device const uchar *b = row + group.y * 210u;
    device uchar *tile = dst + group.x * DOWN_TILE_BYTES;
    device uchar *p = tile + group.y * 32u * 210u;
    device uint *words = reinterpret_cast<device uint*>(p);
    for (uint slot = 0; slot < 16; ++slot) {
        const uint half_block = slot / 8u, offset = (slot % 8u) * 4u;
        device const uchar *lo = b + half_block * 64u + offset;
        device const uchar *hi = b + 128u + half_block * 32u + offset;
        // Odd GGUF blocks are only two-byte aligned.
        words[96u * slot + lane] = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(lo)));
        words[96u * slot + 32u + lane] = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(lo + 32u)));
        words[96u * slot + 64u + lane] = as_type<uint>(ushort2(*reinterpret_cast<device const packed_ushort2*>(hi)));
    }
    for (uint i = 0; i < 4; ++i) {
        device const uchar *sc = b + 192u + (i / 2u) * 8u + i % 2u;
        words[1536u + i * 32u + lane] = as_type<uint>(uchar4(sc[0], sc[2], sc[4], sc[6]));
    }
    reinterpret_cast<device ushort*>(p + 208u * 32u)[lane] = *reinterpret_cast<device const ushort*>(b + 208u);

    // Even zero activations must visit a block with a nonfinite scale.
    // Store one bit per block parity and index, shared by all 32 rows.
    if (group.y == 0u) {
        uint2 required = 0u;
        for (uint i = 0; i < 48; ++i) {
            ushort bits = *reinterpret_cast<device const ushort*>(row + i * 210u + 208u);
            if ((bits & 0x7c00u) == 0x7c00u) required[i % 2u] |= 1u << (i / 2u);
        }
        required = simd_or(required);
        if (lane == 0u) reinterpret_cast<device uint2*>(dst + 96u * DOWN_TILE_BYTES)[group.x] = required;
    }
}

// One 24-bit mask per lane of the original dense GEMV. Only +0 may be
// skipped. For |x| in [2^-64, 2^64], FP32 inputs are multiples of 2^-87.
// With integer codes/scales and finite half d, products stay multiples of
// 2^-111 and the bounded sums cannot overflow. Adding zero to a running
// sum initialized to +0 preserves its bits. Other inputs keep all blocks.
kernel void dory2_sparse_down_mask(
    device const float4 *x [[buffer(0)]], device uint *masks [[buffer(1)]],
    uint original [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
    bool active = false, dense = false;
    if (lane < 24u) {
        const uint b = original % 2u + 2u * lane;
        const uint start = b * 64u + original / 16u * 32u + (original / 2u) % 8u;
        for (uint j = 0; j < 4; ++j) {
            const uint4 bits = as_type<uint4>(x[start + 8u * j]);
            const uint4 mag = bits & 0x7fffffffu;
            active |= any(bits != 0u);
            dense |= any((bits != 0u) & ((mag < 0x1f800000u) | (mag > 0x5f800000u)));
        }
    }
    const uint mask = simd_sum(uint(active) << lane);
    const bool all_blocks = simd_any(dense);
    if (lane == 0u) masks[original] = all_blocks ? 0xffffffu : mask;
}

static inline void dory2_sparse_down_rows(
    device const uchar *packed, device const float4 *x, device float *output,
    device const uint *masks, device const float *gate, threadgroup float *partial,
    uint tile, uint lane, uint sg)
{
    const uint2 required = reinterpret_cast<device const uint2*>(packed + 96u * DOWN_TILE_BYTES)[tile];
    // One SIMD group traverses the same active blocks for 32 output rows.
    for (uint original = sg; original < 32u; original += 8u) {
        const uint ix = original & 1u;
        const uint slot = original / 2u;
        float sum = 0.0f;
        uint active = masks[original] | required[ix];
        for (; active; active &= active - 1u) {
            const uint b = ix + 2u * ctz(active);
            device const float4 *v = x + b * 64u + (slot / 8u) * 32u + slot % 8u;
            const float4 y0 = v[0], y1 = v[8], y2 = v[16], y3 = v[24];
            device const uchar *p = packed + tile * DOWN_TILE_BYTES + b * 32u * 210u;
            device const uint *u = reinterpret_cast<device const uint*>(p);
            const uint q1 = u[slot * 96u + lane];
            const uint q2 = u[slot * 96u + 32u + lane];
            const uint qh = u[slot * 96u + 64u + lane];
            const char4 sc = as_type<char4>(u[1536u + (slot / 4u) * 32u + lane]);
            const half d = reinterpret_cast<device const half*>(p + 208u * 32u)[lane];
            float4 sums = 0.0f;
            #pragma clang loop unroll(full)
            for (uint l = 0; l < 4u; ++l) {
                const uint a = (q1 >> (8u * l)) & 255u;
                const uint c = (q2 >> (8u * l)) & 255u;
                const uint h = (qh >> (8u * l)) & 255u;
                sums[0] += y0[l] * (int((a & 15u) | ((h & 3u) << 4u)) - 32);
                sums[1] += y1[l] * (int((c & 15u) | ((h & 12u) << 2u)) - 32);
                sums[2] += y2[l] * (int((a >> 4u) | (h & 48u)) - 32);
                sums[3] += y3[l] * (int((c >> 4u) | ((h & 192u) >> 2u)) - 32);
            }
            sum += d * (sums[0] * sc[0] + sums[1] * sc[1] + sums[2] * sc[2] + sums[3] * sc[3]);
        }
        partial[original * 32u + lane] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Recover the original lane order before the native FP32 reduction.
    for (uint row = sg; row < 32u; row += 8u) {
        const float total = simd_sum(partial[lane * 32u + row]);
        if (lane == 0u) {
            const uint dst = tile * 32u + row;
            output[dst] = gate ? output[dst] + (1.0f + gate[dst]) * total : total;
        }
    }
}

kernel void dory2_sparse_down(
    device const uchar *packed [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device float *output [[buffer(2)]], device const uint *masks [[buffer(3)]],
    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32 * 32];
    dory2_sparse_down_rows(packed, x, output, masks, nullptr, partial, tile, lane, sg);
}

kernel void dory2_sparse_down_residual(
    device const uchar *packed [[buffer(0)]], device const float4 *x [[buffer(1)]],
    device float *hidden [[buffer(2)]], device const uint *masks [[buffer(3)]],
    device const float *gate [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float partial[32 * 32];
    dory2_sparse_down_rows(packed, x, hidden, masks, gate, partial, tile, lane, sg);
}
