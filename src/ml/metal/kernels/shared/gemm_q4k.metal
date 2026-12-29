// Q4_K Metal matmul kernels — F32 input, F32 output.
// Used by Qwen 3.5/3.6 (and any arch with Q4_K weights).
//
// Two variants:
//   simd_mv_q4k_f32  — GEMV for decode (n_tokens=1). Ported from llama.cpp
//                      kernel_mul_mv_q4_K_f32_impl. Packed int accumulation:
//                      integer quant values accumulated separately from scales
//                      to preserve F32 precision with many terms.
//   simd_mm_q4k_f32  — GEMM for prefill (n_tokens>1). Adapted from our
//                      simd_mm_q5k with Q4_K dequant swap and F32 output.
//                      Keeps double-buffered shmem + cooperative write.
//
// Q4_K block layout: [d:2B][dmin:2B][scales:12B][qs:128B] = 144 bytes.
// 256 elements per block (QK_K). 16 sub-blocks of 16 elements each.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define FOR_UNROLL _Pragma("clang loop unroll(full)")

constant uint QK_K = 256;

// ============================================================================
// Q4_K block structure and dequant helper (for GEMM path)
// ============================================================================
struct block_q4_K {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

static inline uchar2 get_scale_min_k4_scalar(uint j, device const uchar * q) {
    if (j < 4) {
        return uchar2{uchar(q[j] & 63), uchar(q[j + 4] & 63)};
    }
    return uchar2{
        uchar((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)),
        uchar((q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    };
}

// Extract 6-bit (scale, min) pair for sub-block index j, k from packed scales.
// Matches llama.cpp get_scale_min_k4_just2.
static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q) {
    return j < 4 ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)),
                          uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}

kernel void embed_q4k_f32_from_token_id(
    device const uint8_t* w_raw       [[buffer(0)]],
    device const uint*    token_ids   [[buffer(1)]],
    device       float*   output      [[buffer(2)]],
    constant     uint&    hidden_dim  [[buffer(3)]],
    constant     uint&    vocab_size  [[buffer(4)]],
    constant     uint&    token_index [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= hidden_dim) return;

    const uint token_id = token_ids[token_index];
    if (token_id >= vocab_size) {
        output[tid] = 0.0f;
        return;
    }

    const uint nb = hidden_dim / QK_K;
    const uint row_bytes = nb * 144;
    const uint block_id = tid / QK_K;
    const uint within = tid - block_id * QK_K;
    const uint group = within / 64;
    const uint rem = within - group * 64;
    const uint lane = rem & 31;
    const uint scale_idx = group * 2 + (rem >= 32 ? 1 : 0);

    device const block_q4_K * row = (device const block_q4_K *)(w_raw + token_id * row_bytes);
    device const block_q4_K * blk = row + block_id;
    const uchar2 sc_min = get_scale_min_k4_scalar(scale_idx, blk->scales);
    const uchar q = blk->qs[group * 32 + lane];
    const float qv = rem < 32 ? float(q & 0x0F) : float(q >> 4);
    output[tid] = float(blk->d) * float(sc_min.x) * qv - float(blk->dmin) * float(sc_min.y);
}

kernel void embed_q4k_f32_from_token_ids(
    device const uint8_t* w_raw      [[buffer(0)]],
    device const uint*    token_ids  [[buffer(1)]],
    device       float*   output     [[buffer(2)]],
    constant     uint&    hidden_dim [[buffer(3)]],
    constant     uint&    vocab_size [[buffer(4)]],
    constant     uint&    batch      [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    const uint total = hidden_dim * batch;
    if (tid >= total) return;

    const uint row_idx = tid / hidden_dim;
    const uint col = tid - row_idx * hidden_dim;
    const uint token_id = token_ids[row_idx];
    if (token_id >= vocab_size) {
        output[tid] = 0.0f;
        return;
    }

    const uint nb = hidden_dim / QK_K;
    const uint row_bytes = nb * 144;
    const uint block_id = col / QK_K;
    const uint within = col - block_id * QK_K;
    const uint group = within / 64;
    const uint rem = within - group * 64;
    const uint lane = rem & 31;
    const uint scale_idx = group * 2 + (rem >= 32 ? 1 : 0);

    device const block_q4_K * row = (device const block_q4_K *)(w_raw + token_id * row_bytes);
    device const block_q4_K * blk = row + block_id;
    const uchar2 sc_min = get_scale_min_k4_scalar(scale_idx, blk->scales);
    const uchar q = blk->qs[group * 32 + lane];
    const float qv = rem < 32 ? float(q & 0x0F) : float(q >> 4);
    output[tid] = float(blk->d) * float(sc_min.x) * qv - float(blk->dmin) * float(sc_min.y);
}

// Dequantize 16 elements of sub-block `il` (0..15) into a 4x4 half register.
// Matches llama.cpp dequantize_q4_K.
void dequantize_q4_K_fn(device const block_q4_K *xb, short il, thread half4x4 & reg) {
    device const uint8_t * q = xb->qs;

    short is = (il/4) * 2;
    q = q + (il/4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d   = il < 2 ? (float)xb->d : (float)xb->d / 16.f;
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    const ushort mask = il < 2 ? 0x0F : 0xF0;
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * (q[i] & mask) - ml;
    }
}

// ============================================================================
// simd_mv_q4k_f32 — GEMV for decode (n_tokens==1 or small batch).
// Direct port of llama.cpp kernel_mul_mv_q4_K_f32_impl, simplified for our
// flat memory layout: weight [out_dim, in_dim] row-major Q4_K,
//                    input  [batch, in_dim] row-major F32,
//                    output [batch, out_dim] row-major F32.
//
// Dispatch:
//   threadgroups   = [ceil(out_dim / (NSG*NR0)), batch, 1]
//   threads/tg     = [32 * NSG, 1, 1]          (NSG simdgroups of 32 threads)
// ============================================================================
constant short MV_NSG = 2;   // simdgroups per threadgroup
constant short MV_NR0 = 2;   // output rows per simdgroup (amortize y loads)

#ifdef DORY2_FAST_Q4
// Decode two scales and two minima per word. Duplicating c at bit 12
// places its high nibbles in the upper byte pair. The overlap at bits
// 12..15 is discarded by the mask. The two high bits come from a and b.
static inline void q4k_unpack_scales(ushort a, ushort b, ushort c, thread ushort* sc16) {
    const uint ab = as_type<uint>(ushort2(a, b));
    const uint lo = ab & 0x3f3f3f3fu;
    const uint hi = ((uint(c) | (uint(c) << 12u)) & 0x0f0f0f0fu)
                  | ((ab & 0xc0c0c0c0u) >> 2u);
    const ushort4 sc = as_type<ushort4>(uint2(lo, hi));
    FOR_UNROLL for (short i = 0; i < 4; ++i) sc16[i] = sc[i];
}
#endif

// Q4_K code windows start at byte 16 of a 144-byte block. For callers
// with 8-byte-aligned rows, load eight bytes at once and mask two 16-bit
// words per integer operation. Keep the four FP32 sums in their original
// order, including the 1/256 and 1/16 compensations in the caller.
static inline float4 q4k_dot_packed(uint2 bits, thread const float* y) {
#ifdef DORY2_PACKED_Q4
    // Split eight bytes with two masks. Keep the upper nibble in place
    // (16 * code) and restore the odd bytes' 256 factor once per sum.
    // This power-of-two shift is exact for normal-range Dory activations.
    const uint2 low = bits & 0x0f0f0f0fu;
    const uint2 high = bits & 0xf0f0f0f0u;
    float4 acc = 0.f;
    FOR_UNROLL for (short i = 0; i < 2; ++i) {
        const uchar4 lo = as_type<uchar4>(low[i]);
        const uchar4 hi = as_type<uchar4>(high[i]);
        acc += float4(y[4*i], y[4*i+1], y[4*i+8], y[4*i+9]) * float4(uchar4(lo.xy, hi.xy));
        acc += float4(y[4*i+2], y[4*i+3], y[4*i+10], y[4*i+11]) * float4(uchar4(lo.zw, hi.zw));
    }
    acc.yw *= 256.f;
    return acc;
#else
    const ushort4 a = as_type<ushort4>(bits & 0x000f000fu);
    const ushort4 b = as_type<ushort4>(bits & 0x0f000f00u);
    const ushort4 c = as_type<ushort4>(bits & 0x00f000f0u);
    const ushort4 d = as_type<ushort4>(bits & 0xf000f000u);
    float4 acc = 0.f;
    FOR_UNROLL for (short i = 0; i < 4; ++i) {
        acc[0] += y[2*i + 0] * a[i];
        acc[1] += y[2*i + 1] * b[i];
        acc[2] += y[2*i + 8] * c[i];
        acc[3] += y[2*i + 9] * d[i];
    }
    return acc;
#endif
}

// Packed modes require an 8-byte-aligned block. Grouped GDP keeps the
// halfword scale reads. Standalone projections read the full scale words.
enum class Q4KMatVec { Scalar, Packed, WordScales, AdapterDown, AdapterUp };

template<Q4KMatVec Mode = Q4KMatVec::Scalar, bool Relu2 = false,
         uint AdapterDownRows = 1u, bool AlignedHeader = Relu2,
         typename XPointer = device const float*>
static inline void simd_mv_q4k_f32_impl(
    device const uint8_t* w_raw, XPointer x, device float* output,
    uint in_dim, uint out_dim, uint batch, uint3 tgpig, ushort tiisg, ushort sgitg,
    device const float* gate = nullptr)
{
    constexpr bool AdapterUp = Mode == Q4KMatVec::AdapterUp;
    constexpr bool AdapterDown = Mode == Q4KMatVec::AdapterDown;
    constexpr bool WordScales = Mode == Q4KMatVec::WordScales || AdapterUp || AdapterDown;
    constexpr short Rows = AdapterDown ? short(AdapterDownRows) : (AdapterUp ? 1 : MV_NR0);
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    // Adapter up has just one 256-element block per row. Each octet
    // processes a different row using the same 256 input values.
    const short ix = AdapterUp ? 0 : tiisg / 8;
    const short it = tiisg % 8;   // 0..7
    const short iq = it / 4;      // 0 or 1
    const short ir = it % 4;      // 0..3

    const uint nb = in_dim / QK_K;

    const uint subgroup = tgpig.x * MV_NSG + sgitg;
    const uint first_row = AdapterUp ? subgroup * 4u + tiisg / 8u : subgroup * Rows;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 144;  // Q4_K block = 144 B

    // Input pointer for this batch row, offset to this thread's y-window.
    XPointer y_base = x + n * in_dim;
    XPointer y4 = y_base + ix * QK_K + 64 * iq + 8 * ir;

    float yl[16];
    float yh[16];
    float sumf[Rows] = {0.f};

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (uint ib = ix; ib < nb; ib += 4) {
        // Load y block (32 floats total for this thread's lane).
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        for (short row = 0; row < Rows; ++row) {
            device const block_q4_K * blk =
                (device const block_q4_K *)(w_raw + (first_row + row) * row_bytes) + ib;

            device const uint16_t * q1 = (device const uint16_t *)blk->qs + 16 * iq + 4 * ir;
            half2 dh;
            ushort a, b, c;
            if (AlignedHeader) {
                // Fused FFN up and RMS adapter down check 16-byte alignment.
                // Each 144-byte block keeps the entire header aligned.
                const uint4 header = *reinterpret_cast<device const uint4*>(blk);
                dh = as_type<half2>(header.x);
                const uint shift = 16u * iq;
                a = ushort(header.y >> shift);
                b = ushort(header.z >> shift);
                c = ushort(header.w >> shift);
            } else if (WordScales) {
                dh = half2(blk->d, blk->dmin);
                // The 12 scale bytes start at offset 4 in each 144-byte
                // block. Select the same three halfwords as the scalar path.
                device const uint* words = reinterpret_cast<device const uint*>(blk->scales);
                const uint shift = 16u * iq;
                a = ushort(words[0] >> shift);
                b = ushort(words[1] >> shift);
                c = ushort(words[2] >> shift);
            } else {
                dh = half2(blk->d, blk->dmin);
                device const ushort* sc = reinterpret_cast<device const ushort*>(blk->scales) + iq;
                a = sc[0];
                b = sc[2];
                c = sc[4];
            }
#ifdef DORY2_FAST_Q4
            q4k_unpack_scales(a, b, c, sc16);
#else
            sc16[0] = a & kmask1;
            sc16[1] = b & kmask1;
            sc16[2] = (c & kmask2) | ((a & kmask3) >> 2);
            sc16[3] = ((c >> 4) & kmask2) | ((b & kmask3) >> 2);
#endif

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            if (Mode != Q4KMatVec::Scalar) {
                acc1 = q4k_dot_packed(*reinterpret_cast<device const uint2*>(q1), yl);
                acc2 = q4k_dot_packed(*reinterpret_cast<device const uint2*>(q2), yh);
            } else {
                FOR_UNROLL for (short i = 0; i < 4; ++i) {
                    acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                    acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                    acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                    acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                    acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                    acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                    acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                    acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
                }
            }

            // Shift compensations: 0x0F00 = 16 << 8 (value × 256 pre-shift,
            // so multiply by 1/256 to recover real nibble value).
            // 0xF0 = 16 × value, so multiply by 1/16 to recover.
            sumf[row] += dh[0] * ((acc1[0] + (1.f/256.f) * acc1[1]) * sc8[0] +
                                  (acc1[2] + (1.f/256.f) * acc1[3]) * sc8[1] * (1.f/16.f) +
                                  (acc2[0] + (1.f/256.f) * acc2[1]) * sc8[4] +
                                  (acc2[2] + (1.f/256.f) * acc2[3]) * sc8[5] * (1.f/16.f)) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                  sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }

        y4 += 4 * QK_K;
    }

    for (short row = 0; row < Rows && first_row + row < out_dim; ++row) {
        float sum = sumf[row];
        if (AdapterUp) {
            // Restore the strict GEMV's eight active lanes and 24 zeros
            // for each row. Keep the native reduction order on every GPU.
            const float4 parts(sum, simd_shuffle_xor(sum, 8u), simd_shuffle_xor(sum, 16u), simd_shuffle_xor(sum, 24u));
            const float4 totals = simd_sum(tiisg < 8u ? parts : float4(0.f));
            sum = totals[tiisg / 8u];
        } else {
            sum = simd_sum(sum);
        }
        if (AdapterUp ? (tiisg % 8u == 0) : (tiisg == 0)) {
            if (AdapterDown) sum *= gate[first_row + row];
            if (AdapterUp) sum = output[first_row] + sum;
            if (Relu2) {
                const float v = max(sum, 0.0f);
                sum = v * v;
            }
            output[n * out_dim + first_row + row] = sum;
        }
    }
}

kernel void simd_mv_q4k_f32(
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
    simd_mv_q4k_f32_impl(w_raw, x, output, in_dim, out_dim, batch, tgpig, tiisg, sgitg);
}

// Same arithmetic as two simd_mv_q4k_f32 launches over matching Q4_K matrices,
// but shares the input-vector loads and dispatch for decode batch=1 FFN gate/up.
kernel void simd_mv_q4k_dual_f32(
    device const uint8_t* gate_w_raw [[buffer(0)]],
    device const uint8_t* up_w_raw   [[buffer(1)]],
    device const float*   x          [[buffer(2)]],
    device       float*   gate_out   [[buffer(3)]],
    device       float*   up_out     [[buffer(4)]],
    constant     uint&    in_dim     [[buffer(5)]],
    constant     uint&    out_dim    [[buffer(6)]],
    constant     uint&    batch      [[buffer(7)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;

    const uint nb = in_dim / QK_K;

    const uint first_row = (tgpig.x * MV_NSG + sgitg) * MV_NR0;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 144;

    device const float * y_base = x + n * in_dim;
    device const float * y4 = y_base + ix * QK_K + 64 * iq + 8 * ir;

    float yl[16];
    float yh[16];
    float gate_sum[MV_NR0] = {0.f};
    float up_sum[MV_NR0] = {0.f};

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (uint ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        for (short row = 0; row < MV_NR0; ++row) {
            device const block_q4_K * gate_blk =
                (device const block_q4_K *)(gate_w_raw + (first_row + row) * row_bytes) + ib;
            device const block_q4_K * up_blk =
                (device const block_q4_K *)(up_w_raw + (first_row + row) * row_bytes) + ib;

            device const uint16_t * gate_sc = (device const uint16_t *)gate_blk->scales + iq;
            device const uint16_t * gate_q1 = (device const uint16_t *)gate_blk->qs + 16 * iq + 4 * ir;
            device const half     * gate_dh = &gate_blk->d;

            sc16[0] = gate_sc[0] & kmask1;
            sc16[1] = gate_sc[2] & kmask1;
            sc16[2] = ((gate_sc[4] >> 0) & kmask2) | ((gate_sc[0] & kmask3) >> 2);
            sc16[3] = ((gate_sc[4] >> 4) & kmask2) | ((gate_sc[2] & kmask3) >> 2);

            device const uint16_t * gate_q2 = gate_q1 + 32;

            float4 gate_acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 gate_acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL for (short i = 0; i < 4; ++i) {
                gate_acc1[0] += yl[2*i + 0] * (gate_q1[i] & 0x000F);
                gate_acc1[1] += yl[2*i + 1] * (gate_q1[i] & 0x0F00);
                gate_acc1[2] += yl[2*i + 8] * (gate_q1[i] & 0x00F0);
                gate_acc1[3] += yl[2*i + 9] * (gate_q1[i] & 0xF000);
                gate_acc2[0] += yh[2*i + 0] * (gate_q2[i] & 0x000F);
                gate_acc2[1] += yh[2*i + 1] * (gate_q2[i] & 0x0F00);
                gate_acc2[2] += yh[2*i + 8] * (gate_q2[i] & 0x00F0);
                gate_acc2[3] += yh[2*i + 9] * (gate_q2[i] & 0xF000);
            }

            gate_sum[row] += gate_dh[0] * ((gate_acc1[0] + (1.f/256.f) * gate_acc1[1]) * sc8[0] +
                                           (gate_acc1[2] + (1.f/256.f) * gate_acc1[3]) * sc8[1] * (1.f/16.f) +
                                           (gate_acc2[0] + (1.f/256.f) * gate_acc2[1]) * sc8[4] +
                                           (gate_acc2[2] + (1.f/256.f) * gate_acc2[3]) * sc8[5] * (1.f/16.f)) -
                             gate_dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                           sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            device const uint16_t * up_sc = (device const uint16_t *)up_blk->scales + iq;
            device const uint16_t * up_q1 = (device const uint16_t *)up_blk->qs + 16 * iq + 4 * ir;
            device const half     * up_dh = &up_blk->d;

            sc16[0] = up_sc[0] & kmask1;
            sc16[1] = up_sc[2] & kmask1;
            sc16[2] = ((up_sc[4] >> 0) & kmask2) | ((up_sc[0] & kmask3) >> 2);
            sc16[3] = ((up_sc[4] >> 4) & kmask2) | ((up_sc[2] & kmask3) >> 2);

            device const uint16_t * up_q2 = up_q1 + 32;

            float4 up_acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 up_acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL for (short i = 0; i < 4; ++i) {
                up_acc1[0] += yl[2*i + 0] * (up_q1[i] & 0x000F);
                up_acc1[1] += yl[2*i + 1] * (up_q1[i] & 0x0F00);
                up_acc1[2] += yl[2*i + 8] * (up_q1[i] & 0x00F0);
                up_acc1[3] += yl[2*i + 9] * (up_q1[i] & 0xF000);
                up_acc2[0] += yh[2*i + 0] * (up_q2[i] & 0x000F);
                up_acc2[1] += yh[2*i + 1] * (up_q2[i] & 0x0F00);
                up_acc2[2] += yh[2*i + 8] * (up_q2[i] & 0x00F0);
                up_acc2[3] += yh[2*i + 9] * (up_q2[i] & 0xF000);
            }

            up_sum[row] += up_dh[0] * ((up_acc1[0] + (1.f/256.f) * up_acc1[1]) * sc8[0] +
                                       (up_acc1[2] + (1.f/256.f) * up_acc1[3]) * sc8[1] * (1.f/16.f) +
                                       (up_acc2[0] + (1.f/256.f) * up_acc2[1]) * sc8[4] +
                                       (up_acc2[2] + (1.f/256.f) * up_acc2[3]) * sc8[5] * (1.f/16.f)) -
                           up_dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                       sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }

        y4 += 4 * QK_K;
    }

    for (short row = 0; row < MV_NR0 && first_row + row < out_dim; ++row) {
        const float gate_tot = simd_sum(gate_sum[row]);
        const float up_tot = simd_sum(up_sum[row]);
        if (tiisg == 0) {
            const uint out_idx = n * out_dim + first_row + row;
            gate_out[out_idx] = gate_tot;
            up_out[out_idx] = up_tot;
        }
    }
}

// Q4_K GEMV variant that splits each simdgroup into two independent
// 16-lane reductions. This mirrors llama.cpp's useful b1 shape at a local
// buffer-contract level: two output rows per simdgroup, fewer lanes per row.
kernel void simd_mv_q4k_f32_x16(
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
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tx = tiisg & 15;  // reduction lane within the row
    const short ty = tiisg >> 4;  // row lane within the simdgroup: 0..1
    const short ix = tx / 8;      // 0..1 block stride within this row group
    const short it = tx % 8;
    const short iq = it / 4;
    const short ir = it % 4;

    const uint nb = in_dim / QK_K;
    const uint row = (tgpig.x * MV_NSG + sgitg) * 2 + ty;
    const uint n = tgpig.y;
    if (row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 144;
    device const float * y_base = x + n * in_dim;
    device const float * y4 = y_base + ix * QK_K + 64 * iq + 8 * ir;

    float yl[16];
    float yh[16];
    float sumf = 0.0f;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (uint ib = ix; ib < nb; ib += 2) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        device const block_q4_K * blk =
            (device const block_q4_K *)(w_raw + row * row_bytes) + ib;

        device const uint16_t * sc = (device const uint16_t *)blk->scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)blk->qs + 16 * iq + 4 * ir;
        device const half     * dh = &blk->d;

        sc16[0] = sc[0] & kmask1;
        sc16[1] = sc[2] & kmask1;
        sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
        sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

        device const uint16_t * q2 = q1 + 32;

        float4 acc1 = {0.f, 0.f, 0.f, 0.f};
        float4 acc2 = {0.f, 0.f, 0.f, 0.f};

        FOR_UNROLL for (short i = 0; i < 4; ++i) {
            acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
            acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
            acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
            acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
            acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
            acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
            acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
            acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
        }

        sumf += dh[0] * ((acc1[0] + (1.f/256.f) * acc1[1]) * sc8[0] +
                         (acc1[2] + (1.f/256.f) * acc1[3]) * sc8[1] * (1.f/16.f) +
                         (acc2[0] + (1.f/256.f) * acc2[1]) * sc8[4] +
                         (acc2[2] + (1.f/256.f) * acc2[3]) * sc8[5] * (1.f/16.f)) -
                dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                         sumy[2] * sc8[6] + sumy[3] * sc8[7]);

        y4 += 2 * QK_K;
    }

    sumf += simd_shuffle_down(sumf, 8);
    sumf += simd_shuffle_down(sumf, 4);
    sumf += simd_shuffle_down(sumf, 2);
    sumf += simd_shuffle_down(sumf, 1);

    if (tx == 0) {
        output[n * out_dim + row] = sumf;
    }
}

// Same arithmetic as simd_mv_q4k_f32, but folds the final residual add into
// the output write. Used by the decode FFN-down path to remove one add kernel.
kernel void simd_mv_q4k_f32_add(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const float*   x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    device const float*   residual[[buffer(6)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;

    const uint nb = in_dim / QK_K;

    const uint first_row = (tgpig.x * MV_NSG + sgitg) * MV_NR0;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 144;

    device const float * y_base = x + n * in_dim;
    device const float * y4 = y_base + ix * QK_K + 64 * iq + 8 * ir;

    float yl[16];
    float yh[16];
    float sumf[MV_NR0] = {0.f};

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (uint ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        for (short row = 0; row < MV_NR0; ++row) {
            device const block_q4_K * blk =
                (device const block_q4_K *)(w_raw + (first_row + row) * row_bytes) + ib;

            device const uint16_t * sc = (device const uint16_t *)blk->scales + iq;
            device const uint16_t * q1 = (device const uint16_t *)blk->qs + 16 * iq + 4 * ir;
            device const half     * dh = &blk->d;

            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t * q2 = q1 + 32;

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + (1.f/256.f) * acc1[1]) * sc8[0] +
                                  (acc1[2] + (1.f/256.f) * acc1[3]) * sc8[1] * (1.f/16.f) +
                                  (acc2[0] + (1.f/256.f) * acc2[1]) * sc8[4] +
                                  (acc2[2] + (1.f/256.f) * acc2[3]) * sc8[5] * (1.f/16.f)) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                  sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }

        y4 += 4 * QK_K;
    }

    for (short row = 0; row < MV_NR0 && first_row + row < out_dim; ++row) {
        float sum = simd_sum(sumf[row]);
        if (tiisg == 0) {
            const uint out_idx = n * out_dim + first_row + row;
            output[out_idx] = residual[out_idx] + sum;
        }
    }
}

// ============================================================================
// simd_mm_q4k_f32 — GEMM for prefill (batch>1).
// Adapted from our simd_mm_q5k. F32 input + F32 output, no bias, no GELU.
// Double-buffered tile load (1 barrier per iter instead of 2).
// Cooperative output write (128 threads vs 32).
//
// Output tile: 64 rows × 32 batch elements.
// Dispatch:
//   threadgroups   = [ceil(batch/32), ceil(out_dim/64), 1]
//   threads/tg     = [128, 1, 1]     (4 simdgroups)
//   threadgroup_memory = 16384 B     (double buffer, 6144 B per tile,
//                                     reused for output scratch)
// ============================================================================
constant int MM_NR0 = 64;
constant int MM_NR1 = 32;
constant int MM_NK  = 32;
constant int MM_NL0 = 2;     // NK/16
constant int MM_NL1 = 4;     // NK/8
constant int MM_NL  = 16;    // QK_NL — sub-blocks per super-block (256/16)

constant int MM_SA_SIZE   = 4096;                     // per-tile weight shmem (fp16)
constant int MM_SB_SIZE   = 2048;                     // per-tile input shmem  (fp16)
constant int MM_TILE_SIZE = MM_SA_SIZE + MM_SB_SIZE;  // 6144 B per tile

constant int MM48_NR0 = 64;
constant int MM48_NR1 = 48;
constant int MM48_SA_SIZE   = 4096;
constant int MM48_SB_SIZE   = 3072;
constant int MM48_TILE_SIZE = MM48_SA_SIZE + MM48_SB_SIZE;

// Wider batch tile variant for pre-converted H16 inputs. It keeps the same
// 64 output rows but uses 8 simdgroups to cover 64 batch rows, so one
// dequantized weight tile feeds twice as many prompt rows.
constant int MM64_NR0 = 64;
constant int MM64_NR1 = 64;
constant int MM64_SA_SIZE   = 4096;
constant int MM64_SB_SIZE   = 4096;
constant int MM64_TILE_SIZE = MM64_SA_SIZE + MM64_SB_SIZE;

// B128 experiment which retains the proven 8-simdgroup launch shape. Each
// simdgroup consumes one weight tile and two independent 16-row input bands.
constant int MM128_SG8_NR0 = 64;
constant int MM128_SG8_NR1 = 128;
constant int MM128_SG8_SA_SIZE   = 4096;
constant int MM128_SG8_SB_SIZE   = 8192;
constant int MM128_SG8_TILE_SIZE = MM128_SG8_SA_SIZE + MM128_SG8_SB_SIZE;

constant int MM80_NR0 = 64;
constant int MM80_NR1 = 80;
constant int MM80_SA_SIZE   = 4096;
constant int MM80_SB_SIZE   = 5120;
constant int MM80_TILE_SIZE = MM80_SA_SIZE + MM80_SB_SIZE;

constant int MM96_NR0 = 64;
constant int MM96_NR1 = 96;
constant int MM96_SA_SIZE   = 4096;
constant int MM96_SB_SIZE   = 6144;
constant int MM96_TILE_SIZE = MM96_SA_SIZE + MM96_SB_SIZE;

constant int MM112_NR0 = 64;
constant int MM112_NR1 = 112;
constant int MM112_SA_SIZE   = 4096;
constant int MM112_SB_SIZE   = 7168;
constant int MM112_TILE_SIZE = MM112_SA_SIZE + MM112_SB_SIZE;

kernel void simd_mm_q4k_f32(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const float*   x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    // Double-buffered shmem: tile 0 and tile 1 alternate
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM_SA_SIZE),
        (threadgroup half *)(shmem + MM_TILE_SIZE + MM_SA_SIZE)
    };

    const int r0 = tgpig.y * MM_NR0;  // first output row in this tile
    const int r1 = tgpig.x * MM_NR1;  // first batch row in this tile

    const short nr0 = min(MM_NR0, (int)out_dim - r0);
    const short nr1 = min(MM_NR1, (int)batch   - r1);

    const short lr0 = min((short)(tiitg / MM_NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / MM_NL1), (short)(nr1 - 1));

    const short il0 = tiitg % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const float * y = x + (r1 + lr1) * in_dim + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    // Preload first tile into buffer 0.
    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        half4x4 temp_a;
        dequantize_q4_K_fn(xw, il, temp_a);
        FOR_UNROLL for (short i = 0; i < 16; i++) {
            const short sx = 2*il0 + i/8;
            const short sy = (tiitg/MM_NL0)/8;
            const short lx = (tiitg/MM_NL0)%8;
            const short ly = i%8;
            *(sa + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
        }
        {
            // Convert 8 F32 inputs to half on load into shmem.
            const short sx = (tiitg % MM_NL1);
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst = sb + 64*(4*sx + sy) + 8*ly;
            FOR_UNROLL for (short i = 0; i < 8; i++) {
                dst[i] = (half)y[i];
            }
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        short cur = iter % 2;
        short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        // Compute from current buffer
        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sgitg / 2);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64; lsmb += 4*64;
        }

        // Load next tile into alternate buffer (overlap with compute)
        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/MM_NL0)/8;
                const short lx = (tiitg/MM_NL0)%8;
                const short ly = i%8;
                *(sa_n + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
            {
                const short sx = (tiitg % MM_NL1);
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst = sb_n + 64*(4*sx + sy) + 8*ly;
                FOR_UNROLL for (short i = 0; i < 8; i++) {
                    dst[i] = (half)y[i];
                }
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Most Qwen prefill shapes are exact 64x32 tiles. For those, write the
    // simdgroup accumulators directly to device memory and avoid the extra
    // shmem staging barrier. Keep the cooperative path for edge tiles.
    if (nr0 == MM_NR0 && nr1 == MM_NR1) {
        device float * C = output + (r0 + 32*(sgitg & 1)) + (r1 + 16*(sgitg >> 1))*out_dim;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*out_dim*(i/4), out_dim, 0, false);
        }
        return;
    }

    // Stage edge-tile accumulators to shmem, then cooperative F32 output write.
    threadgroup float * temp = (threadgroup float *)shmem;
    {
        threadgroup float * sg_out = temp + 32*(sgitg & 1) + 16*(sgitg >> 1)*MM_NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], sg_out + 8*(i%4) + 8*MM_NR0*(i/4), MM_NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ALL 128 threads cooperatively write output.
    const int total_out = nr0 * nr1;
    for (int idx = (int)tiitg; idx < total_out; idx += 128) {
        const int i = idx % nr0;
        const int j = idx / nr0;
        output[(r1 + j) * out_dim + r0 + i] = temp[j * MM_NR0 + i];
    }
}

// ============================================================================
// simd_mm_q4k_h16 — same GEMM as simd_mm_q4k_f32, but with pre-converted
// F16 input. This is exact for the current F32 kernel because it also rounds
// F32 inputs to half before simdgroup MMA, but does so per output tile.
// ============================================================================
kernel void simd_mm_q4k_h16(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    // Double-buffered shmem: tile 0 and tile 1 alternate
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM_SA_SIZE),
        (threadgroup half *)(shmem + MM_TILE_SIZE + MM_SA_SIZE)
    };

    const int r0 = tgpig.y * MM_NR0;  // first output row in this tile
    const int r1 = tgpig.x * MM_NR1;  // first batch row in this tile

    const short nr0 = min(MM_NR0, (int)out_dim - r0);
    const short nr1 = min(MM_NR1, (int)batch   - r1);

    const short lr0 = min((short)(tiitg / MM_NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / MM_NL1), (short)(nr1 - 1));

    const short il0 = tiitg % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y = x + (r1 + lr1) * in_dim + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    // Preload first tile into buffer 0.
    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        half4x4 temp_a;
        dequantize_q4_K_fn(xw, il, temp_a);
        FOR_UNROLL for (short i = 0; i < 16; i++) {
            const short sx = 2*il0 + i/8;
            const short sy = (tiitg/MM_NL0)/8;
            const short lx = (tiitg/MM_NL0)%8;
            const short ly = i%8;
            *(sa + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
        }
        {
            // Input is pre-converted to F16 once per matmul.
            const short sx = (tiitg % MM_NL1);
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst = sb + 64*(4*sx + sy) + 8*ly;
            *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        short cur = iter % 2;
        short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        // Compute from current buffer
        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sgitg / 2);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64; lsmb += 4*64;
        }

        // Load next tile into alternate buffer (overlap with compute)
        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/MM_NL0)/8;
                const short lx = (tiitg/MM_NL0)%8;
                const short ly = i%8;
                *(sa_n + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
            {
                const short sx = (tiitg % MM_NL1);
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst = sb_n + 64*(4*sx + sy) + 8*ly;
                *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Most Qwen prefill shapes are exact 64x32 tiles. For those, write the
    // simdgroup accumulators directly to device memory and avoid the extra
    // shmem staging barrier. Keep the cooperative path for edge tiles.
    if (nr0 == MM_NR0 && nr1 == MM_NR1) {
        device float * C = output + (r0 + 32*(sgitg & 1)) + (r1 + 16*(sgitg >> 1))*out_dim;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*out_dim*(i/4), out_dim, 0, false);
        }
        return;
    }

    // Stage edge-tile accumulators to shmem, then cooperative F32 output write.
    threadgroup float * temp = (threadgroup float *)shmem;
    {
        threadgroup float * sg_out = temp + 32*(sgitg & 1) + 16*(sgitg >> 1)*MM_NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], sg_out + 8*(i%4) + 8*MM_NR0*(i/4), MM_NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ALL 128 threads cooperatively write output.
    const int total_out = nr0 * nr1;
    for (int idx = (int)tiitg; idx < total_out; idx += 128) {
        const int i = idx % nr0;
        const int j = idx / nr0;
        output[(r1 + j) * out_dim + r0 + i] = temp[j * MM_NR0 + i];
    }
}

kernel void simd_mm_q4k_h16_b48(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM48_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM48_SA_SIZE),
        (threadgroup half *)(shmem + MM48_TILE_SIZE + MM48_SA_SIZE)
    };

    const int r0 = tgpig.y * MM48_NR0;
    const int r1 = tgpig.x * MM48_NR1;

    const short nr0 = min(MM48_NR0, (int)out_dim - r0);
    const short nr1 = min(MM48_NR1, (int)batch   - r1);

    const ushort tidw = tiitg & 127;
    const short lr0 = min((short)(tidw / MM_NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / MM_NL1), (short)(nr1 - 1));

    const short il0 = tidw % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y = x + (r1 + lr1) * in_dim + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        if (tiitg < 128) {
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tidw/MM_NL0)/8;
                const short lx = (tidw/MM_NL0)%8;
                const short ly = i%8;
                *(sa + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        {
            const short sx = (tiitg % MM_NL1);
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst = sb + 64*(6*sx + sy) + 8*ly;
            *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        short cur = iter % 2;
        short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sgitg / 2);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64;
            lsmb += 6*64;
        }

        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            if (tiitg < 128) {
                half4x4 temp_a;
                dequantize_q4_K_fn(xw, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    const short sx = 2*il0 + i/8;
                    const short sy = (tidw/MM_NL0)/8;
                    const short lx = (tidw/MM_NL0)%8;
                    const short ly = i%8;
                    *(sa_n + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
                }
            }
            {
                const short sx = (tiitg % MM_NL1);
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst = sb_n + 64*(6*sx + sy) + 8*ly;
                *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (nr0 == MM48_NR0 && nr1 == MM48_NR1) {
        device float * C = output + (r0 + 32*(sgitg & 1)) + (r1 + 16*(sgitg >> 1))*out_dim;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*out_dim*(i/4), out_dim, 0, false);
        }
        return;
    }

    threadgroup float * temp = (threadgroup float *)shmem;
    {
        threadgroup float * sg_out = temp + 32*(sgitg & 1) + 16*(sgitg >> 1)*MM48_NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], sg_out + 8*(i%4) + 8*MM48_NR0*(i/4), MM48_NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_out = nr0 * nr1;
    for (int idx = (int)tiitg; idx < total_out; idx += 192) {
        const int i = idx % nr0;
        const int j = idx / nr0;
        output[(r1 + j) * out_dim + r0 + i] = temp[j * MM48_NR0 + i];
    }
}

kernel void simd_mm_q4k_h16_b64(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM64_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM64_SA_SIZE),
        (threadgroup half *)(shmem + MM64_TILE_SIZE + MM64_SA_SIZE)
    };

    const int r0 = tgpig.y * MM64_NR0;
    const int r1 = tgpig.x * MM64_NR1;

    const short nr0 = min(MM64_NR0, (int)out_dim - r0);
    const short nr1 = min(MM64_NR1, (int)batch   - r1);

    const ushort tidw = tiitg & 127;
    const short lr0 = min((short)(tidw / MM_NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / MM_NL1), (short)(nr1 - 1));

    const short il0 = tidw % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y = x + (r1 + lr1) * in_dim + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        if (tiitg < 128) {
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tidw/MM_NL0)/8;
                const short lx = (tidw/MM_NL0)%8;
                const short ly = i%8;
                *(sa + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        {
            const short sx = (tiitg % MM_NL1);
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst = sb + 64*(8*sx + sy) + 8*ly;
            *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        short cur = iter % 2;
        short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sgitg / 2);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64;
            lsmb += 8*64;
        }

        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            if (tiitg < 128) {
                half4x4 temp_a;
                dequantize_q4_K_fn(xw, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    const short sx = 2*il0 + i/8;
                    const short sy = (tidw/MM_NL0)/8;
                    const short lx = (tidw/MM_NL0)%8;
                    const short ly = i%8;
                    *(sa_n + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
                }
            }
            {
                const short sx = (tiitg % MM_NL1);
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst = sb_n + 64*(8*sx + sy) + 8*ly;
                *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (nr0 == MM64_NR0 && nr1 == MM64_NR1) {
        device float * C = output + (r0 + 32*(sgitg & 1)) + (r1 + 16*(sgitg >> 1))*out_dim;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*out_dim*(i/4), out_dim, 0, false);
        }
        return;
    }

    threadgroup float * temp = (threadgroup float *)shmem;
    {
        threadgroup float * sg_out = temp + 32*(sgitg & 1) + 16*(sgitg >> 1)*MM64_NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], sg_out + 8*(i%4) + 8*MM64_NR0*(i/4), MM64_NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_out = nr0 * nr1;
    for (int idx = (int)tiitg; idx < total_out; idx += 256) {
        const int i = idx % nr0;
        const int j = idx / nr0;
        output[(r1 + j) * out_dim + r0 + i] = temp[j * MM64_NR0 + i];
    }
}

// Exact-shape B128 variant: reuse each dequantized 64x32 weight tile across
// two 64-row input bands while preserving the B64 kernel's 8-simdgroup launch.
// The host admits only complete 64x128 tiles, so no cooperative tail store is
// needed and the 24-KiB threadgroup allocation is entirely double buffering.
kernel void simd_mm_q4k_h16_b128_sg8(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM128_SG8_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM128_SG8_SA_SIZE),
        (threadgroup half *)(shmem + MM128_SG8_TILE_SIZE + MM128_SG8_SA_SIZE)
    };

    const int r0 = tgpig.y * MM128_SG8_NR0;
    const int r1 = tgpig.x * MM128_SG8_NR1;
    if (r0 + MM128_SG8_NR0 > (int)out_dim ||
        r1 + MM128_SG8_NR1 > (int)batch) return;

    const ushort tidw = tiitg & 127;
    const short lr0 = (short)(tidw / MM_NL0);
    const short lr1 = (short)(tiitg / MM_NL1);
    const short il0 = tidw % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y0 = x + (r1 + lr1) * in_dim + iy;
    device const half * y1 = y0 + 64 * in_dim;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb0[2];
    simdgroup_half8x8  mb1[2];
    simdgroup_float8x8 mc0[8];
    simdgroup_float8x8 mc1[8];
    FOR_UNROLL for (short i = 0; i < 8; i++) {
        mc0[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
        mc1[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        if (tiitg < 128) {
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tidw/MM_NL0)/8;
                const short lx = (tidw/MM_NL0)%8;
                const short ly = i%8;
                *(sa + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        {
            const short sx = tiitg % MM_NL1;
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst0 = sb + 64*(16*sx + sy) + 8*ly;
            threadgroup half * dst1 = sb + 64*(16*sx + sy + 8) + 8*ly;
            *(threadgroup half2x4 *)dst0 = *(device const half2x4 *)y0;
            *(threadgroup half2x4 *)dst1 = *(device const half2x4 *)y1;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y0 += MM_NK;
        y1 += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        const short cur = iter % 2;
        const short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb0 = sb + 2*64*(sgitg / 2);
        threadgroup const half * lsmb1 = sb + 2*64*((sgitg / 2) + 4);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) {
                simdgroup_load(mb0[i], lsmb0 + 64*i, 8, 0, false);
                simdgroup_load(mb1[i], lsmb1 + 64*i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc0[i], mb0[i/4], ma[i%4], mc0[i]);
                simdgroup_multiply_accumulate(mc1[i], mb1[i/4], ma[i%4], mc1[i]);
            }
            lsma += 8*64;
            lsmb0 += 16*64;
            lsmb1 += 16*64;
        }

        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            if (tiitg < 128) {
                half4x4 temp_a;
                dequantize_q4_K_fn(xw, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    const short sx = 2*il0 + i/8;
                    const short sy = (tidw/MM_NL0)/8;
                    const short lx = (tidw/MM_NL0)%8;
                    const short ly = i%8;
                    *(sa_n + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
                }
            }
            {
                const short sx = tiitg % MM_NL1;
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst0 = sb_n + 64*(16*sx + sy) + 8*ly;
                threadgroup half * dst1 = sb_n + 64*(16*sx + sy + 8) + 8*ly;
                *(threadgroup half2x4 *)dst0 = *(device const half2x4 *)y0;
                *(threadgroup half2x4 *)dst1 = *(device const half2x4 *)y1;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y0 += MM_NK;
            y1 += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * C0 = output + (r0 + 32*(sgitg & 1)) +
                         (r1 + 16*(sgitg >> 1))*out_dim;
    device float * C1 = C0 + 64*out_dim;
    FOR_UNROLL for (short i = 0; i < 8; i++) {
        simdgroup_store(mc0[i], C0 + 8*(i%4) + 8*out_dim*(i/4), out_dim, 0, false);
        simdgroup_store(mc1[i], C1 + 8*(i%4) + 8*out_dim*(i/4), out_dim, 0, false);
    }
}

// B128 companion for the default H16 FFN corridor. It reuses the same weight
// tile for both 64-row input bands, then serializes the two elementwise
// epilogues through the reusable 64x64 F32 threadgroup tile.
kernel void simd_mm_q4k_h16_b128_sg8_swiglu_h16(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device const float*   gate    [[buffer(2)]],
    device       half*    output  [[buffer(3)]],
    constant     uint&    in_dim  [[buffer(4)]],
    constant     uint&    out_dim [[buffer(5)]],
    constant     uint&    batch   [[buffer(6)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM128_SG8_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM128_SG8_SA_SIZE),
        (threadgroup half *)(shmem + MM128_SG8_TILE_SIZE + MM128_SG8_SA_SIZE)
    };

    const int r0 = tgpig.y * MM128_SG8_NR0;
    const int r1 = tgpig.x * MM128_SG8_NR1;
    if (r0 + MM128_SG8_NR0 > (int)out_dim ||
        r1 + MM128_SG8_NR1 > (int)batch) return;

    const ushort tidw = tiitg & 127;
    const short lr0 = (short)(tidw / MM_NL0);
    const short lr1 = (short)(tiitg / MM_NL1);
    const short il0 = tidw % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y0 = x + (r1 + lr1) * in_dim + iy;
    device const half * y1 = y0 + 64 * in_dim;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb0[2];
    simdgroup_half8x8  mb1[2];
    simdgroup_float8x8 mc0[8];
    simdgroup_float8x8 mc1[8];
    FOR_UNROLL for (short i = 0; i < 8; i++) {
        mc0[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
        mc1[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];
        if (tiitg < 128) {
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tidw/MM_NL0)/8;
                const short lx = (tidw/MM_NL0)%8;
                const short ly = i%8;
                *(sa + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        {
            const short sx = tiitg % MM_NL1;
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst0 = sb + 64*(16*sx + sy) + 8*ly;
            threadgroup half * dst1 = sb + 64*(16*sx + sy + 8) + 8*ly;
            *(threadgroup half2x4 *)dst0 = *(device const half2x4 *)y0;
            *(threadgroup half2x4 *)dst1 = *(device const half2x4 *)y1;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y0 += MM_NK;
        y1 += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        const short cur = iter % 2;
        const short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb0 = sb + 2*64*(sgitg / 2);
        threadgroup const half * lsmb1 = sb + 2*64*((sgitg / 2) + 4);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) {
                simdgroup_load(mb0[i], lsmb0 + 64*i, 8, 0, false);
                simdgroup_load(mb1[i], lsmb1 + 64*i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc0[i], mb0[i/4], ma[i%4], mc0[i]);
                simdgroup_multiply_accumulate(mc1[i], mb1[i/4], ma[i%4], mc1[i]);
            }
            lsma += 8*64;
            lsmb0 += 16*64;
            lsmb1 += 16*64;
        }

        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            if (tiitg < 128) {
                half4x4 temp_a;
                dequantize_q4_K_fn(xw, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    const short sx = 2*il0 + i/8;
                    const short sy = (tidw/MM_NL0)/8;
                    const short lx = (tidw/MM_NL0)%8;
                    const short ly = i%8;
                    *(sa_n + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
                }
            }
            {
                const short sx = tiitg % MM_NL1;
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst0 = sb_n + 64*(16*sx + sy) + 8*ly;
                threadgroup half * dst1 = sb_n + 64*(16*sx + sy + 8) + 8*ly;
                *(threadgroup half2x4 *)dst0 = *(device const half2x4 *)y0;
                *(threadgroup half2x4 *)dst1 = *(device const half2x4 *)y1;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y0 += MM_NK;
            y1 += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * temp = (threadgroup float *)shmem;
    threadgroup float * sg_out = temp + 32*(sgitg & 1) +
                                 16*(sgitg >> 1)*MM128_SG8_NR0;
    FOR_UNROLL for (short i = 0; i < 8; i++) {
        simdgroup_store(mc0[i], sg_out + 8*(i%4) + 8*MM128_SG8_NR0*(i/4), MM128_SG8_NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int half_tile = MM128_SG8_NR0 * 64;
    for (int idx = (int)tiitg; idx < half_tile; idx += 256) {
        const int i = idx % MM128_SG8_NR0;
        const int j = idx / MM128_SG8_NR0;
        const uint out_idx = (r1 + j) * out_dim + r0 + i;
        const float g = gate[out_idx];
        const float sig = 1.0f / (1.0f + exp(-g));
        output[out_idx] = half((g * sig) * temp[idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL for (short i = 0; i < 8; i++) {
        simdgroup_store(mc1[i], sg_out + 8*(i%4) + 8*MM128_SG8_NR0*(i/4), MM128_SG8_NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = (int)tiitg; idx < half_tile; idx += 256) {
        const int i = idx % MM128_SG8_NR0;
        const int j = idx / MM128_SG8_NR0;
        const uint out_idx = (r1 + 64 + j) * out_dim + r0 + i;
        const float g = gate[out_idx];
        const float sig = 1.0f / (1.0f + exp(-g));
        output[out_idx] = half((g * sig) * temp[idx]);
    }
}

// Exact B64 up-projection + SwiGLU consumer fusion. This is only legal for
// full 64x64 tiles: it computes the Q4_K up projection, reads the already
// materialized gate projection, and writes silu(gate) * up to the output
// activation buffer. It intentionally stays opt-in because it trades the B64
// direct device store for a producer-consumer fusion.
kernel void simd_mm_q4k_h16_b64_swiglu(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device const float*   gate    [[buffer(2)]],
    device       float*   output  [[buffer(3)]],
    constant     uint&    in_dim  [[buffer(4)]],
    constant     uint&    out_dim [[buffer(5)]],
    constant     uint&    batch   [[buffer(6)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM64_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM64_SA_SIZE),
        (threadgroup half *)(shmem + MM64_TILE_SIZE + MM64_SA_SIZE)
    };

    const int r0 = tgpig.y * MM64_NR0;
    const int r1 = tgpig.x * MM64_NR1;

    const short nr0 = min(MM64_NR0, (int)out_dim - r0);
    const short nr1 = min(MM64_NR1, (int)batch   - r1);
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const ushort tidw = tiitg & 127;
    const short lr0 = min((short)(tidw / MM_NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / MM_NL1), (short)(nr1 - 1));

    const short il0 = tidw % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y = x + (r1 + lr1) * in_dim + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        if (tiitg < 128) {
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tidw/MM_NL0)/8;
                const short lx = (tidw/MM_NL0)%8;
                const short ly = i%8;
                *(sa + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        {
            const short sx = (tiitg % MM_NL1);
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst = sb + 64*(8*sx + sy) + 8*ly;
            *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        short cur = iter % 2;
        short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sgitg / 2);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64;
            lsmb += 8*64;
        }

        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            if (tiitg < 128) {
                half4x4 temp_a;
                dequantize_q4_K_fn(xw, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    const short sx = 2*il0 + i/8;
                    const short sy = (tidw/MM_NL0)/8;
                    const short lx = (tidw/MM_NL0)%8;
                    const short ly = i%8;
                    *(sa_n + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
                }
            }
            {
                const short sx = (tiitg % MM_NL1);
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst = sb_n + 64*(8*sx + sy) + 8*ly;
                *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * temp = (threadgroup float *)shmem;
    {
        threadgroup float * sg_out = temp + 32*(sgitg & 1) + 16*(sgitg >> 1)*MM64_NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], sg_out + 8*(i%4) + 8*MM64_NR0*(i/4), MM64_NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_out = nr0 * nr1;
    for (int idx = (int)tiitg; idx < total_out; idx += 256) {
        const int i = idx % nr0;
        const int j = idx / nr0;
        const uint out_idx = (r1 + j) * out_dim + r0 + i;
        const float g = gate[out_idx];
        const float sig = 1.0f / (1.0f + exp(-g));
        output[out_idx] = (g * sig) * temp[j * MM64_NR0 + i];
    }
}
// Exact B64 up-projection + GELU consumer fusion. This is only legal for
// full 64x64 tiles: it computes the Q4_K up projection, reads the already
// materialized gate projection, and writes gelu(gate) * up to the output
// activation buffer. It intentionally stays opt-in because it trades the B64
// direct device store for a producer-consumer fusion.
kernel void simd_mm_q4k_h16_b64_gelu_mul(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device const float*   gate    [[buffer(2)]],
    device       float*   output  [[buffer(3)]],
    constant     uint&    in_dim  [[buffer(4)]],
    constant     uint&    out_dim [[buffer(5)]],
    constant     uint&    batch   [[buffer(6)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM64_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM64_SA_SIZE),
        (threadgroup half *)(shmem + MM64_TILE_SIZE + MM64_SA_SIZE)
    };

    const int r0 = tgpig.y * MM64_NR0;
    const int r1 = tgpig.x * MM64_NR1;

    const short nr0 = min(MM64_NR0, (int)out_dim - r0);
    const short nr1 = min(MM64_NR1, (int)batch   - r1);
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const ushort tidw = tiitg & 127;
    const short lr0 = min((short)(tidw / MM_NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / MM_NL1), (short)(nr1 - 1));

    const short il0 = tidw % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y = x + (r1 + lr1) * in_dim + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        if (tiitg < 128) {
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tidw/MM_NL0)/8;
                const short lx = (tidw/MM_NL0)%8;
                const short ly = i%8;
                *(sa + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        {
            const short sx = (tiitg % MM_NL1);
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst = sb + 64*(8*sx + sy) + 8*ly;
            *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        short cur = iter % 2;
        short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sgitg / 2);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64;
            lsmb += 8*64;
        }

        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            if (tiitg < 128) {
                half4x4 temp_a;
                dequantize_q4_K_fn(xw, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    const short sx = 2*il0 + i/8;
                    const short sy = (tidw/MM_NL0)/8;
                    const short lx = (tidw/MM_NL0)%8;
                    const short ly = i%8;
                    *(sa_n + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
                }
            }
            {
                const short sx = (tiitg % MM_NL1);
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst = sb_n + 64*(8*sx + sy) + 8*ly;
                *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * temp = (threadgroup float *)shmem;
    {
        threadgroup float * sg_out = temp + 32*(sgitg & 1) + 16*(sgitg >> 1)*MM64_NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], sg_out + 8*(i%4) + 8*MM64_NR0*(i/4), MM64_NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_out = nr0 * nr1;
    for (int idx = (int)tiitg; idx < total_out; idx += 256) {
        const int i = idx % nr0;
        const int j = idx / nr0;
        const uint out_idx = (r1 + j) * out_dim + r0 + i;
        const float g = gate[out_idx];
        const float arg = clamp(0.7978845608028654f * g * (1.0f + 0.044715f * g * g), -10.0f, 10.0f);
        const float gelu = 0.5f * g * (1.0f + tanh(arg));
        output[out_idx] = gelu * temp[j * MM64_NR0 + i];
    }
}

// Exact B64 up-projection + SwiGLU fusion for downstream H16 FFN-down.
// This is exact relative to the existing swiglu_h16 route because the
// activation is rounded to half at the same producer-consumer boundary.
kernel void simd_mm_q4k_h16_b64_swiglu_h16(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device const float*   gate    [[buffer(2)]],
    device       half*    output  [[buffer(3)]],
    constant     uint&    in_dim  [[buffer(4)]],
    constant     uint&    out_dim [[buffer(5)]],
    constant     uint&    batch   [[buffer(6)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM64_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM64_SA_SIZE),
        (threadgroup half *)(shmem + MM64_TILE_SIZE + MM64_SA_SIZE)
    };

    const int r0 = tgpig.y * MM64_NR0;
    const int r1 = tgpig.x * MM64_NR1;

    const short nr0 = min(MM64_NR0, (int)out_dim - r0);
    const short nr1 = min(MM64_NR1, (int)batch   - r1);
    if (nr0 <= 0 || nr1 <= 0) {
        return;
    }

    const ushort tidw = tiitg & 127;
    const short lr0 = min((short)(tidw / MM_NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / MM_NL1), (short)(nr1 - 1));

    const short il0 = tidw % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y = x + (r1 + lr1) * in_dim + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        if (tiitg < 128) {
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tidw/MM_NL0)/8;
                const short lx = (tidw/MM_NL0)%8;
                const short ly = i%8;
                *(sa + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        {
            const short sx = (tiitg % MM_NL1);
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst = sb + 64*(8*sx + sy) + 8*ly;
            *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        short cur = iter % 2;
        short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sgitg / 2);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64;
            lsmb += 8*64;
        }

        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            if (tiitg < 128) {
                half4x4 temp_a;
                dequantize_q4_K_fn(xw, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    const short sx = 2*il0 + i/8;
                    const short sy = (tidw/MM_NL0)/8;
                    const short lx = (tidw/MM_NL0)%8;
                    const short ly = i%8;
                    *(sa_n + 64*(8*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
                }
            }
            {
                const short sx = (tiitg % MM_NL1);
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst = sb_n + 64*(8*sx + sy) + 8*ly;
                *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float * temp = (threadgroup float *)shmem;
    {
        threadgroup float * sg_out = temp + 32*(sgitg & 1) + 16*(sgitg >> 1)*MM64_NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], sg_out + 8*(i%4) + 8*MM64_NR0*(i/4), MM64_NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_out = nr0 * nr1;
    for (int idx = (int)tiitg; idx < total_out; idx += 256) {
        const int i = idx % nr0;
        const int j = idx / nr0;
        const uint out_idx = (r1 + j) * out_dim + r0 + i;
        const float g = gate[out_idx];
        const float sig = 1.0f / (1.0f + exp(-g));
        output[out_idx] = half((g * sig) * temp[j * MM64_NR0 + i]);
    }
}
// 96-row batch tile variant. Crystal only routes exact 96-token chunks here:
// broader use regressed because edge tiles waste too many simdgroups.

kernel void simd_mm_q4k_h16_b80(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM80_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM80_SA_SIZE),
        (threadgroup half *)(shmem + MM80_TILE_SIZE + MM80_SA_SIZE)
    };

    const int r0 = tgpig.y * MM80_NR0;
    const int r1 = tgpig.x * MM80_NR1;

    const short nr0 = min(MM80_NR0, (int)out_dim - r0);
    const short nr1 = min(MM80_NR1, (int)batch   - r1);

    const ushort tidw = tiitg & 127;
    const short lr0 = min((short)(tidw / MM_NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / MM_NL1), (short)(nr1 - 1));

    const short il0 = tidw % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y = x + (r1 + lr1) * in_dim + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        if (tiitg < 128) {
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tidw/MM_NL0)/8;
                const short lx = (tidw/MM_NL0)%8;
                const short ly = i%8;
                *(sa + 64*(10*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        {
            const short sx = (tiitg % MM_NL1);
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst = sb + 64*(10*sx + sy) + 8*ly;
            *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        short cur = iter % 2;
        short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sgitg / 2);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64;
            lsmb += 10*64;
        }

        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            if (tiitg < 128) {
                half4x4 temp_a;
                dequantize_q4_K_fn(xw, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    const short sx = 2*il0 + i/8;
                    const short sy = (tidw/MM_NL0)/8;
                    const short lx = (tidw/MM_NL0)%8;
                    const short ly = i%8;
                    *(sa_n + 64*(10*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
                }
            }
            {
                const short sx = (tiitg % MM_NL1);
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst = sb_n + 64*(10*sx + sy) + 8*ly;
                *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (nr0 == MM80_NR0 && nr1 == MM80_NR1) {
        device float * C = output + (r0 + 32*(sgitg & 1)) + (r1 + 16*(sgitg >> 1))*out_dim;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*out_dim*(i/4), out_dim, 0, false);
        }
        return;
    }

    threadgroup float * temp = (threadgroup float *)shmem;
    {
        threadgroup float * sg_out = temp + 32*(sgitg & 1) + 16*(sgitg >> 1)*MM80_NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], sg_out + 8*(i%4) + 8*MM80_NR0*(i/4), MM80_NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_out = nr0 * nr1;
    for (int idx = (int)tiitg; idx < total_out; idx += 256) {
        const int i = idx % nr0;
        const int j = idx / nr0;
        output[(r1 + j) * out_dim + r0 + i] = temp[j * MM80_NR0 + i];
    }
}
kernel void simd_mm_q4k_h16_b96(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM96_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM96_SA_SIZE),
        (threadgroup half *)(shmem + MM96_TILE_SIZE + MM96_SA_SIZE)
    };

    const int r0 = tgpig.y * MM96_NR0;
    const int r1 = tgpig.x * MM96_NR1;

    const short nr0 = min(MM96_NR0, (int)out_dim - r0);
    const short nr1 = min(MM96_NR1, (int)batch   - r1);

    const ushort tidw = tiitg & 127;
    const short lr0 = min((short)(tidw / MM_NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / MM_NL1), (short)(nr1 - 1));

    const short il0 = tidw % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y = x + (r1 + lr1) * in_dim + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        if (tiitg < 128) {
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tidw/MM_NL0)/8;
                const short lx = (tidw/MM_NL0)%8;
                const short ly = i%8;
                *(sa + 64*(12*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        {
            const short sx = (tiitg % MM_NL1);
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst = sb + 64*(12*sx + sy) + 8*ly;
            *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        short cur = iter % 2;
        short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sgitg / 2);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64;
            lsmb += 12*64;
        }

        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            if (tiitg < 128) {
                half4x4 temp_a;
                dequantize_q4_K_fn(xw, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    const short sx = 2*il0 + i/8;
                    const short sy = (tidw/MM_NL0)/8;
                    const short lx = (tidw/MM_NL0)%8;
                    const short ly = i%8;
                    *(sa_n + 64*(12*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
                }
            }
            {
                const short sx = (tiitg % MM_NL1);
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst = sb_n + 64*(12*sx + sy) + 8*ly;
                *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (nr0 == MM96_NR0 && nr1 == MM96_NR1) {
        device float * C = output + (r0 + 32*(sgitg & 1)) + (r1 + 16*(sgitg >> 1))*out_dim;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*out_dim*(i/4), out_dim, 0, false);
        }
        return;
    }

    threadgroup float * temp = (threadgroup float *)shmem;
    {
        threadgroup float * sg_out = temp + 32*(sgitg & 1) + 16*(sgitg >> 1)*MM96_NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], sg_out + 8*(i%4) + 8*MM96_NR0*(i/4), MM96_NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_out = nr0 * nr1;
    for (int idx = (int)tiitg; idx < total_out; idx += 256) {
        const int i = idx % nr0;
        const int j = idx / nr0;
        output[(r1 + j) * out_dim + r0 + i] = temp[j * MM96_NR0 + i];
    }
}

kernel void simd_mm_q4k_h16_b112(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const half*    x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    threadgroup  char*    shmem   [[threadgroup(0)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup half * sa_buf[2] = {
        (threadgroup half *)(shmem),
        (threadgroup half *)(shmem + MM112_TILE_SIZE)
    };
    threadgroup half * sb_buf[2] = {
        (threadgroup half *)(shmem + MM112_SA_SIZE),
        (threadgroup half *)(shmem + MM112_TILE_SIZE + MM112_SA_SIZE)
    };

    const int r0 = tgpig.y * MM112_NR0;
    const int r1 = tgpig.x * MM112_NR1;

    const short nr0 = min(MM112_NR0, (int)out_dim - r0);
    const short nr1 = min(MM112_NR1, (int)batch   - r1);

    const ushort tidw = tiitg & 127;
    const short lr0 = min((short)(tidw / MM_NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / MM_NL1), (short)(nr1 - 1));

    const short il0 = tidw % MM_NL0;
    short il = il0;

    const uint row_bytes = (in_dim / QK_K) * 144;
    device const block_q4_K * xw =
        (device const block_q4_K *)(w_raw + (r0 + lr0) * row_bytes) + il0 / MM_NL;

    const short iy = 8 * (tiitg % MM_NL1);
    device const half * y = x + (r1 + lr1) * in_dim + iy;

    simdgroup_half8x8  ma[4];
    simdgroup_half8x8  mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    {
        threadgroup half * sa = sa_buf[0];
        threadgroup half * sb = sb_buf[0];

        if (tiitg < 128) {
            half4x4 temp_a;
            dequantize_q4_K_fn(xw, il, temp_a);
            FOR_UNROLL for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tidw/MM_NL0)/8;
                const short lx = (tidw/MM_NL0)%8;
                const short ly = i%8;
                *(sa + 64*(14*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }
        {
            const short sx = (tiitg % MM_NL1);
            const short sy = (tiitg/MM_NL1)/8;
            const short ly = (tiitg/MM_NL1)%8;
            threadgroup half * dst = sb + 64*(14*sx + sy) + 8*ly;
            *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
        }
        il = (il + 2 < MM_NL) ? il + 2 : il % 2;
        xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
        y += MM_NK;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_iter = (in_dim + MM_NK - 1) / MM_NK;
    for (uint iter = 0; iter < n_iter; iter++) {
        short cur = iter % 2;
        short nxt = 1 - cur;
        threadgroup half * sa = sa_buf[cur];
        threadgroup half * sb = sb_buf[cur];

        threadgroup const half * lsma = sa + 4*64*(sgitg % 2);
        threadgroup const half * lsmb = sb + 2*64*(sgitg / 2);
        FOR_UNROLL for (short ik = 0; ik < MM_NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 4; i++) simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 2; i++) simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            FOR_UNROLL for (short i = 0; i < 8; i++) simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            lsma += 8*64;
            lsmb += 14*64;
        }

        if (iter + 1 < n_iter) {
            threadgroup half * sa_n = sa_buf[nxt];
            threadgroup half * sb_n = sb_buf[nxt];
            if (tiitg < 128) {
                half4x4 temp_a;
                dequantize_q4_K_fn(xw, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    const short sx = 2*il0 + i/8;
                    const short sy = (tidw/MM_NL0)/8;
                    const short lx = (tidw/MM_NL0)%8;
                    const short ly = i%8;
                    *(sa_n + 64*(14*sx + sy) + 8*ly + lx) = temp_a[i/4][i%4];
                }
            }
            {
                const short sx = (tiitg % MM_NL1);
                const short sy = (tiitg/MM_NL1)/8;
                const short ly = (tiitg/MM_NL1)%8;
                threadgroup half * dst = sb_n + 64*(14*sx + sy) + 8*ly;
                *(threadgroup half2x4 *)dst = *(device const half2x4 *)y;
            }
            il = (il + 2 < MM_NL) ? il + 2 : il % 2;
            xw = (il < 2) ? xw + (2 + MM_NL - 1)/MM_NL : xw;
            y += MM_NK;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (nr0 == MM112_NR0 && nr1 == MM112_NR1) {
        device float * C = output + (r0 + 32*(sgitg & 1)) + (r1 + 16*(sgitg >> 1))*out_dim;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*out_dim*(i/4), out_dim, 0, false);
        }
        return;
    }

    threadgroup float * temp = (threadgroup float *)shmem;
    {
        threadgroup float * sg_out = temp + 32*(sgitg & 1) + 16*(sgitg >> 1)*MM112_NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], sg_out + 8*(i%4) + 8*MM112_NR0*(i/4), MM112_NR0, 0, false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total_out = nr0 * nr1;
    for (int idx = (int)tiitg; idx < total_out; idx += 448) {
        const int i = idx % nr0;
        const int j = idx / nr0;
        output[(r1 + j) * out_dim + r0 + i] = temp[j * MM112_NR0 + i];
    }
}

// ============================================================================
// simd_mm_q4k_tensor_f32out — optional llama.cpp-style tensor_ops GEMM.
// Default-off. The legacy simdgroup kernels above remain the production route
// unless QWEN35_Q4K_TENSOR_MM=1 selects this path.
// ============================================================================
constant int TQ4_SZ_SIMDGROUP = 16;
constant int TQ4_N_MM_NK = 2;
constant int TQ4_N_MM_NK_TOTAL = 32;
constant int TQ4_N_MM_BLOCK_X = 4;
constant int TQ4_N_MM_BLOCK_Y = 2;
constant int TQ4_N_MM_SIMD_GROUP_X = 2;
constant int TQ4_N_MM_SIMD_GROUP_Y = 2;
constant int TQ4_NRB = TQ4_SZ_SIMDGROUP * TQ4_N_MM_BLOCK_X * TQ4_N_MM_SIMD_GROUP_X; // 128 batch columns
constant int TQ4_NRA = TQ4_SZ_SIMDGROUP * TQ4_N_MM_BLOCK_Y * TQ4_N_MM_SIMD_GROUP_Y; // 64 output rows
constant int TQ4_A_WORK_ITEMS = TQ4_NRA*TQ4_N_MM_NK;
constant int TQ4_NUM_THREADS = 32*TQ4_N_MM_SIMD_GROUP_X*TQ4_N_MM_SIMD_GROUP_Y;

kernel void simd_mm_q4k_tensor_f32out(
    device const uint8_t* w_raw [[buffer(0)]],
    device const half* x [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    threadgroup char* shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]])
{
    constexpr int NRB = TQ4_NRB;
    constexpr int NRA = TQ4_NRA;
    constexpr int NK  = TQ4_N_MM_NK_TOTAL;
    const int M = int(out_dim);
    const int N = int(batch);
    const int K = int(in_dim);
    const int ra = int(tgpig.y) * NRA;
    const int rb = int(tgpig.x) * NRB;
    if (ra >= M || rb >= N) return;

    threadgroup half* sa = (threadgroup half*)shmem;
    const uint row_bytes = (in_dim / QK_K) * 144u;

    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA));
    device half* ptrB = (device half*)x;
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, K}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, NK, false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<TQ4_N_MM_SIMD_GROUP_X * TQ4_N_MM_SIMD_GROUP_Y>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        for (int work = int(tiitg); work < TQ4_A_WORK_ITEMS; work += TQ4_NUM_THREADS) {
            const int row = work / TQ4_N_MM_NK;
            const int k_chunk = work % TQ4_N_MM_NK;
            const int k_pos = loop_k + k_chunk * 16;
            const short k_base = short(k_chunk * 16);
            threadgroup half* dst = sa + row * NK + int(k_base);

            if (ra + row < M) {
                const int block_idx = k_pos / int(QK_K);
                const short il = short((k_pos / 16) & 15);
                device const block_q4_K* row_ptr = (device const block_q4_K*)(w_raw + uint(ra + row) * row_bytes);
                half4x4 temp_a;
                dequantize_q4_K_fn(row_ptr + block_idx, il, temp_a);
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    dst[int(i)] = (k_pos + int(i) < K) ? temp_a[i/4][i%4] : half(0.0h);
                }
            } else {
                FOR_UNROLL for (short i = 0; i < 16; i++) {
                    dst[int(i)] = half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mA = tA.slice(0, 0);
        auto mB = tB.slice(loop_k, rb);
        mm.run(mB, mA, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tD = tensor(output, dextents<int32_t, 2>(M, N), array<int, 2>({1, M}));
    cT.store(tD.slice(ra, rb));
}
