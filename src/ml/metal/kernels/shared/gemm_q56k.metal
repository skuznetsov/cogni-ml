// Q5_K and Q6_K Metal matmul kernels — F32 input, F32 output, no bias.
// Direct ports of llama.cpp's kernel_mul_mv_q{5,6}_K_f32_impl.
//
// Phase 2.5: GEMV only (batch=1) — sufficient for single-token decode
// and for lm_head (Q6_K 4096→248320 per token). Prefill currently uses
// CPU for Q5_K/Q6_K weights. GEMM ports are a Phase 4 optimization.
//
// Q5_K block: [d:2B][dmin:2B][scales:12B][qh:32B][qs:128B] = 176 bytes.
// Q6_K block: [ql:128B][qh:64B][scales:16B int8][d:2B]      = 210 bytes.

#include <metal_stdlib>
using namespace metal;

#define FOR_UNROLL _Pragma("clang loop unroll(full)")

constant uint Q56K_QK_K = 256;
constant uint Q8_0_QK = 32;
constant uint IQ4_NL_QK = 32;

// llama.cpp IQ4_NL non-linear codebook.
constant int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};
constant float kvalues_iq4nl_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f,
};

// ============================================================================
// Q8_0
// ============================================================================
struct block_q8_0_56 {
    half   d;
    int8_t qs[32];
};

struct block_iq4_nl_56 {
    half d;
    uint8_t qs[16];
};

// Decode the sixteen IQ4_NL values owned by one (it) lane half and return their
// dot product with the corresponding input values. Keep this operation order
// shared by the existing GEMV and Inkling2's expert matvec.
inline float iq4_nl_dot_half(
    device const block_iq4_nl_56* blk,
    ushort it,
    float4 yl0,
    float4 yl1,
    float4 yl2,
    float4 yl3)
{
    device const uint16_t* q4 = (device const uint16_t*)(blk->qs + 8 * it);
    uint32_t aux32[2];
    thread const uint8_t* q8 = (thread const uint8_t*)aux32;

    aux32[0] = q4[0] | (q4[1] << 16);
    aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
    aux32[0] &= 0x0f0f0f0f;
    const float4 qf10 = {kvalues_iq4nl_f[q8[0]], kvalues_iq4nl_f[q8[1]], kvalues_iq4nl_f[q8[2]], kvalues_iq4nl_f[q8[3]]};
    const float4 qf11 = {kvalues_iq4nl_f[q8[4]], kvalues_iq4nl_f[q8[5]], kvalues_iq4nl_f[q8[6]], kvalues_iq4nl_f[q8[7]]};

    aux32[0] = q4[2] | (q4[3] << 16);
    aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
    aux32[0] &= 0x0f0f0f0f;
    const float4 qf20 = {kvalues_iq4nl_f[q8[0]], kvalues_iq4nl_f[q8[1]], kvalues_iq4nl_f[q8[2]], kvalues_iq4nl_f[q8[3]]};
    const float4 qf21 = {kvalues_iq4nl_f[q8[4]], kvalues_iq4nl_f[q8[5]], kvalues_iq4nl_f[q8[6]], kvalues_iq4nl_f[q8[7]]};

    const float4 acc = yl0 * qf10 + yl1 * qf11 + yl2 * qf20 + yl3 * qf21;
    return acc[0] + acc[1] + acc[2] + acc[3];
}

constant short MV8_NSG = 4;
constant short MV8_NR0 = 1;
constant short MVF32_NSG = 4;
constant short MVF32_NR0 = 1;

kernel void simd_mv_f32_f32(
    device const float*   w       [[buffer(0)]],
    device const float*   x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const uint first_row = (tgpig.x * MVF32_NSG + sgitg) * MVF32_NR0;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    device const float * y_base = x + n * in_dim;
    float sumf[MVF32_NR0] = {0.f};

    for (uint col = tiisg; col < in_dim; col += 32) {
        const float y = y_base[col];
        for (short row = 0; row < MVF32_NR0; ++row) {
            const uint row_id = first_row + row;
            if (row_id >= out_dim) continue;
            sumf[row] += w[row_id * in_dim + col] * y;
        }
    }

    for (short row = 0; row < MVF32_NR0 && first_row + row < out_dim; ++row) {
        float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            output[n * out_dim + first_row + row] = tot;
        }
    }
}

kernel void simd_mv_q8_0_f32(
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
    const uint nb = in_dim / Q8_0_QK;
    const uint first_row = (tgpig.x * MV8_NSG + sgitg) * MV8_NR0;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 34;
    device const float * y_base = x + n * in_dim;
    float sumf[MV8_NR0] = {0.f};

    for (uint ib = 0; ib < nb; ++ib) {
        const float y = y_base[ib * Q8_0_QK + tiisg];
        for (short row = 0; row < MV8_NR0; ++row) {
            const uint row_id = first_row + row;
            if (row_id >= out_dim) continue;
            device const block_q8_0_56 * blk =
                (device const block_q8_0_56 *)(w_raw + row_id * row_bytes) + ib;
            sumf[row] += (float)blk->d * y * (float)blk->qs[tiisg];
        }
    }

    for (short row = 0; row < MV8_NR0 && first_row + row < out_dim; ++row) {
        float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            output[n * out_dim + first_row + row] = tot;
        }
    }
}

kernel void simd_mv_iq4_nl_f32(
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
    const uint nb = in_dim / IQ4_NL_QK;
    const uint first_row = (tgpig.x * 2 + sgitg) * 2;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 18;
    device const float * y_base = x + n * in_dim;
    float sumf[2] = {0.f, 0.f};

    const ushort ix = tiisg / 2;
    const ushort it = tiisg & 1;
    device const float * yb = y_base + ix * IQ4_NL_QK + it * 8;

    for (uint ib = ix; ib < nb; ib += 16) {
        device const float4 * y4 = (device const float4 *)yb;
        const float4 yl0 = y4[0];
        const float4 yl1 = y4[4];
        const float4 yl2 = y4[1];
        const float4 yl3 = y4[5];

        for (short row = 0; row < 2; ++row) {
            const uint row_id = first_row + row;
            if (row_id >= out_dim) continue;
            device const block_iq4_nl_56 * blk =
                (device const block_iq4_nl_56 *)(w_raw + row_id * row_bytes) + ib;
            sumf[row] += (float)blk->d * iq4_nl_dot_half(blk, it, yl0, yl1, yl2, yl3);
        }

        yb += 16 * IQ4_NL_QK;
    }

    for (short row = 0; row < 2 && first_row + row < out_dim; ++row) {
        float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            output[n * out_dim + first_row + row] = tot;
        }
    }
}

// Same arithmetic as simd_mv_q8_0_f32, but folds the final residual add into
// the output write. Used by the Q8_0 draft decode FFN-down path.
kernel void simd_mv_q8_0_f32_add(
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
    const uint nb = in_dim / Q8_0_QK;
    const uint first_row = (tgpig.x * MV8_NSG + sgitg) * MV8_NR0;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 34;
    device const float * y_base = x + n * in_dim;
    float sumf[MV8_NR0] = {0.f};

    for (uint ib = 0; ib < nb; ++ib) {
        const float y = y_base[ib * Q8_0_QK + tiisg];
        for (short row = 0; row < MV8_NR0; ++row) {
            const uint row_id = first_row + row;
            if (row_id >= out_dim) continue;
            device const block_q8_0_56 * blk =
                (device const block_q8_0_56 *)(w_raw + row_id * row_bytes) + ib;
            sumf[row] += (float)blk->d * y * (float)blk->qs[tiisg];
        }
    }

    for (short row = 0; row < MV8_NR0 && first_row + row < out_dim; ++row) {
        float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            const uint out_idx = n * out_dim + first_row + row;
            output[out_idx] = residual[out_idx] + tot;
        }
    }
}

kernel void simd_mv_q8_0_dual_f32(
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
    const uint nb = in_dim / Q8_0_QK;
    const uint first_row = (tgpig.x * MV8_NSG + sgitg) * MV8_NR0;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 34;
    device const float * y_base = x + n * in_dim;
    float gate_sum[MV8_NR0] = {0.f};
    float up_sum[MV8_NR0] = {0.f};

    for (uint ib = 0; ib < nb; ++ib) {
        const float y = y_base[ib * Q8_0_QK + tiisg];
        for (short row = 0; row < MV8_NR0; ++row) {
            const uint row_id = first_row + row;
            if (row_id >= out_dim) continue;
            device const block_q8_0_56 * gate_blk =
                (device const block_q8_0_56 *)(gate_w_raw + row_id * row_bytes) + ib;
            device const block_q8_0_56 * up_blk =
                (device const block_q8_0_56 *)(up_w_raw + row_id * row_bytes) + ib;
            gate_sum[row] += (float)gate_blk->d * y * (float)gate_blk->qs[tiisg];
            up_sum[row] += (float)up_blk->d * y * (float)up_blk->qs[tiisg];
        }
    }

    for (short row = 0; row < MV8_NR0 && first_row + row < out_dim; ++row) {
        const float gate_tot = simd_sum(gate_sum[row]);
        const float up_tot = simd_sum(up_sum[row]);
        if (tiisg == 0) {
            const uint out_idx = n * out_dim + first_row + row;
            gate_out[out_idx] = gate_tot;
            up_out[out_idx] = up_tot;
        }
    }
}

constant short MV8_TOP_ROWS_PER_TG = 12;

static inline void qwen35_update_top2(float v,
                                      uint id,
                                      thread float &best,
                                      thread uint &best_id,
                                      thread float &second,
                                      thread uint &second_id)
{
    if (v > best || (v == best && id < best_id)) {
        second = best;
        second_id = best_id;
        best = v;
        best_id = id;
    } else if (id != best_id && (v > second || (v == second && id < second_id))) {
        second = v;
        second_id = id;
    }
}

kernel void simd_mv_q8_0_top1_tiles_f32(
    device const uint8_t* w_raw       [[buffer(0)]],
    device const float*   x           [[buffer(1)]],
    device       float*   tile_values [[buffer(2)]],
    device       uint*    tile_ids    [[buffer(3)]],
    constant     uint&    in_dim      [[buffer(4)]],
    constant     uint&    out_dim     [[buffer(5)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const uint nb = in_dim / Q8_0_QK;
    const uint row_bytes = nb * 34;

    threadgroup float sg_values[MV8_NSG];
    threadgroup uint  sg_ids[MV8_NSG];

    float best = -INFINITY;
    uint best_id = 0;

    for (short tile_row = 0; tile_row < (MV8_TOP_ROWS_PER_TG + MV8_NSG - 1) / MV8_NSG; ++tile_row) {
        const uint row_id = tgpig.x * MV8_TOP_ROWS_PER_TG + tile_row * MV8_NSG + sgitg;
        if (row_id >= out_dim) continue;

        float sumf = 0.0f;
        for (uint ib = 0; ib < nb; ++ib) {
            device const block_q8_0_56 * blk =
                (device const block_q8_0_56 *)(w_raw + row_id * row_bytes) + ib;
            sumf += (float)blk->d * x[ib * Q8_0_QK + tiisg] * (float)blk->qs[tiisg];
        }

        const float total = simd_sum(sumf);
        if (tiisg == 0 && (total > best || (total == best && row_id < best_id))) {
            best = total;
            best_id = row_id;
        }
    }

    if (tiisg == 0) {
        sg_values[sgitg] = best;
        sg_ids[sgitg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg == 0) {
        float group_best = sg_values[0];
        uint group_best_id = sg_ids[0];
        for (uint i = 1; i < MV8_NSG; ++i) {
            const float v = sg_values[i];
            const uint id = sg_ids[i];
            if (v > group_best || (v == group_best && id < group_best_id)) {
                group_best = v;
                group_best_id = id;
            }
        }
        tile_values[tgpig.x] = group_best;
        tile_ids[tgpig.x] = group_best_id;
    }
}

// ============================================================================
// Q5_K
// ============================================================================
struct block_q5_K_56 {
    half    d;
    half    dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

// Match llama.cpp ggml-metal-impl.h: N_SG_Q5_K=2, N_R0_Q5_K=1.
constant short MV5_NSG = 2;
constant short MV5_NR0 = 1;

// GEMV for Q5_K, direct port of llama.cpp kernel_mul_mv_q5_K_f32_impl.
template <bool Packed>
inline void simd_mv_q5k_f32_impl(
    device const uint8_t* w_raw,
    device const float* x,
    device float* output,
    uint in_dim, uint out_dim, uint batch,
    uint3 tgpig, ushort tiisg, ushort sgitg)
{
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg / 4;
    const short ix  = tiisg % 4;
    const short iq  = tid / 4;
    const short ir  = tid % 4;

    const short l0 = 8 * ir;
    const short q_offset = 32 * iq + l0;
    const short y_offset = 64 * iq + l0;

    const uint8_t hm1 = 1u << (2 * iq);
    const uint8_t hm2 = hm1 << 1;
    const uint8_t hm3 = hm1 << 4;
    const uint8_t hm4 = hm2 << 4;

    const uint nb = in_dim / Q56K_QK_K;
    const uint first_row = (tgpig.x * MV5_NSG + sgitg) * MV5_NR0;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 176;

    float sumf[MV5_NR0] = {0.f};
    float yl[16], yh[16];
    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y_base = x + n * in_dim;
    device const float * y1 = y_base + ix * Q56K_QK_K + y_offset;

    for (uint i = ix; i < nb; i += 4) {
        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l + 0] = y1[l +  0]; sumy[0] += yl[l + 0];
            yl[l + 8] = y1[l + 32]; sumy[1] += yl[l + 8];
            yh[l + 0] = y2[l +  0]; sumy[2] += yh[l + 0];
            yh[l + 8] = y2[l + 32]; sumy[3] += yh[l + 8];
        }

        for (short row = 0; row < MV5_NR0; ++row) {
            device const block_q5_K_56 * blk =
                (device const block_q5_K_56 *)(w_raw + (first_row + row) * row_bytes) + i;

            device const uint8_t  * q1 = blk->qs + q_offset;
            device const uint8_t  * q2 = q1 + 64;
            device const uint8_t  * qh = blk->qh + l0;
            device const half     * dh = &blk->d;
            device const uint16_t * a  = (device const uint16_t *)blk->scales + iq;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            uint2 high_bits, low0_bits, low1_bits;
            if (Packed) {
                // The packed entry point requires 8-byte-aligned weights. All
                // block fields and lane offsets used here preserve that alignment.
                high_bits = *reinterpret_cast<device const uint2*>(qh);
                low0_bits = *reinterpret_cast<device const uint2*>(q1);
                low1_bits = *reinterpret_cast<device const uint2*>(q2);
            }
            FOR_UNROLL for (short l = 0; l < 8; ++l) {
                const uint shift = (l & 3) * 8;
                const uint h = Packed ? high_bits[l >> 2] >> shift : qh[l];
                const uint q_low = Packed ? low0_bits[l >> 2] >> shift : q1[l];
                const uint q_high = Packed ? low1_bits[l >> 2] >> shift : q2[l];
                acc1[0] += yl[l + 0] * (q_low & 0x0F);
                acc1[1] += yl[l + 8] * (q_low & 0xF0);
                acc1[2] += yh[l + 0] * (q_high & 0x0F);
                acc1[3] += yh[l + 8] * (q_high & 0xF0);
                acc2[0] += h & hm1 ? yl[l + 0] : 0.f;
                acc2[1] += h & hm2 ? yl[l + 8] : 0.f;
                acc2[2] += h & hm3 ? yh[l + 0] : 0.f;
                acc2[3] += h & hm4 ? yh[l + 8] : 0.f;
            }

            sumf[row] += dh[0] * (sc8[0] * (acc1[0]        + 16.f * acc2[0]) +
                                  sc8[1] * (acc1[1] / 16.f + 16.f * acc2[1]) +
                                  sc8[4] * (acc1[2]        + 16.f * acc2[2]) +
                                  sc8[5] * (acc1[3] / 16.f + 16.f * acc2[3])) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] +
                                  sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }

        y1 += 4 * Q56K_QK_K;
    }

    for (short row = 0; row < MV5_NR0 && first_row + row < out_dim; ++row) {
        float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            output[n * out_dim + first_row + row] = tot;
        }
    }
}

kernel void simd_mv_q5k_f32(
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
    simd_mv_q5k_f32_impl<false>(w_raw, x, output, in_dim, out_dim, batch, tgpig, tiisg, sgitg);
}

kernel void simd_mv_q5k_f32_packed(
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
    simd_mv_q5k_f32_impl<true>(w_raw, x, output, in_dim, out_dim, batch, tgpig, tiisg, sgitg);
}

// ============================================================================
// Q6_K
// ============================================================================
struct block_q6_K_56 {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    half    d;
};

kernel void embed_q6k_f32_from_token_id(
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

    const uint nb = hidden_dim / Q56K_QK_K;
    const uint row_bytes = nb * 210;
    const uint block_id = tid / Q56K_QK_K;
    const uint within = tid - block_id * Q56K_QK_K;
    const uint half_id = within / 128;
    const uint rem = within - half_id * 128;
    const uint seg = rem / 32;
    const uint lane = rem - seg * 32;
    const uint ql_base = half_id * 64;
    const uint qh_base = half_id * 32;
    const uint sc_base = half_id * 8;
    const uint is = lane / 16;

    device const block_q6_K_56 * row = (device const block_q6_K_56 *)(w_raw + token_id * row_bytes);
    device const block_q6_K_56 * blk = row + block_id;
    const uint8_t qh = blk->qh[qh_base + lane];

    int q = 0;
    int8_t sc = 0;
    if (seg == 0) {
        q = int((blk->ql[ql_base + lane] & 0x0F) | ((qh & 0x03) << 4)) - 32;
        sc = blk->scales[sc_base + is];
    } else if (seg == 1) {
        q = int((blk->ql[ql_base + 32 + lane] & 0x0F) | ((qh & 0x0C) << 2)) - 32;
        sc = blk->scales[sc_base + is + 2];
    } else if (seg == 2) {
        q = int((blk->ql[ql_base + lane] >> 4) | (qh & 0x30)) - 32;
        sc = blk->scales[sc_base + is + 4];
    } else {
        q = int((blk->ql[ql_base + 32 + lane] >> 4) | ((qh & 0xC0) >> 2)) - 32;
        sc = blk->scales[sc_base + is + 6];
    }

    output[tid] = float(blk->d) * float(sc) * float(q);
}

kernel void embed_q6k_f32_from_token_ids_scaled(
    device const uint8_t* w_raw      [[buffer(0)]],
    device const uint*    token_ids  [[buffer(1)]],
    device       float*   output     [[buffer(2)]],
    constant     uint&    hidden_dim [[buffer(3)]],
    constant     uint&    vocab_size [[buffer(4)]],
    constant     uint&    batch      [[buffer(5)]],
    constant     float&   scale      [[buffer(6)]],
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

    const uint nb = hidden_dim / Q56K_QK_K;
    const uint row_bytes = nb * 210;
    const uint block_id = col / Q56K_QK_K;
    const uint within = col - block_id * Q56K_QK_K;
    const uint half_id = within / 128;
    const uint rem = within - half_id * 128;
    const uint seg = rem / 32;
    const uint lane = rem - seg * 32;
    const uint ql_base = half_id * 64;
    const uint qh_base = half_id * 32;
    const uint sc_base = half_id * 8;
    const uint is = lane / 16;

    device const block_q6_K_56 * row = (device const block_q6_K_56 *)(w_raw + token_id * row_bytes);
    device const block_q6_K_56 * blk = row + block_id;
    const uint8_t qh = blk->qh[qh_base + lane];

    int q = 0;
    int8_t sc = 0;
    if (seg == 0) {
        q = int((blk->ql[ql_base + lane] & 0x0F) | ((qh & 0x03) << 4)) - 32;
        sc = blk->scales[sc_base + is];
    } else if (seg == 1) {
        q = int((blk->ql[ql_base + 32 + lane] & 0x0F) | ((qh & 0x0C) << 2)) - 32;
        sc = blk->scales[sc_base + is + 2];
    } else if (seg == 2) {
        q = int((blk->ql[ql_base + lane] >> 4) | (qh & 0x30)) - 32;
        sc = blk->scales[sc_base + is + 4];
    } else {
        q = int((blk->ql[ql_base + 32 + lane] >> 4) | ((qh & 0xC0) >> 2)) - 32;
        sc = blk->scales[sc_base + is + 6];
    }

    output[tid] = scale * float(blk->d) * float(sc) * float(q);
}

// Default Q6_K geometry. Dory's short V projection shares each input
// window across several rows, with the same lane reduction for each row.
constant short MV6_NSG = 2;
constant short MV6_NR0 = 1;

#if defined(DORY2_FAST_Q6) || defined(DORY2_PACKED_Q6)
// The 210-byte Q6_K stride permits halfword loads, including odd blocks.
static inline uint q56k_fast_load4(device const uint8_t* p) {
    const ushort2 halves = ushort2(*reinterpret_cast<device const packed_ushort2*>(p));
    return as_type<uint>(halves);
}
#endif

#ifdef DORY2_PACKED_Q6
// Adding 96 maps each unsigned code to [96, 159] without a carry into
// the next byte. Flipping bit 7 then gives four signed codes in [-32, 31].
// In particular, a zero-point correction never moves across an FP32 sum.
static inline char4 q56k_center4(uint codes) {
    return as_type<char4>((codes + 0x60606060u) ^ 0x80808080u);
}

static inline float4 q56k_packed_dot4(uint a, uint b, uint h, thread const float* y) {
    const char4 q0 = q56k_center4((a & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4u));
    const char4 q1 = q56k_center4((b & 0x0f0f0f0fu) | ((h & 0x0c0c0c0cu) << 2u));
    const char4 q2 = q56k_center4(((a >> 4u) & 0x0f0f0f0fu) | (h & 0x30303030u));
    const char4 q3 = q56k_center4(((b >> 4u) & 0x0f0f0f0fu) | ((h & 0xc0c0c0c0u) >> 2u));
    float4 sums = 0.f;
    FOR_UNROLL for (short l = 0; l < 4; ++l) {
        sums[0] += y[4*l + 0] * float(q0[l]);
        sums[1] += y[4*l + 1] * float(q1[l]);
        sums[2] += y[4*l + 2] * float(q2[l]);
        sums[3] += y[4*l + 3] * float(q3[l]);
    }
    return sums;
}
#endif

#ifdef DORY2_FAST_Q6
// The 210-byte Q6_K stride guarantees only two-byte alignment. Read each
// four-code window as two packed halfwords so the fast path stays valid for
// odd blocks while doing the bit extraction four bytes at a time.
struct Q56KFastCodes4 {
    char4 q0;
    char4 q1;
    char4 q2;
    char4 q3;
};

static inline Q56KFastCodes4 q56k_fast_unpack4(uint a, uint b, uint h) {
    Q56KFastCodes4 q;
    q.q0 = as_type<char4>((a & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4)) - char4(32);
    q.q1 = as_type<char4>((b & 0x0f0f0f0fu) | ((h & 0x0c0c0c0cu) << 2)) - char4(32);
    q.q2 = as_type<char4>(((a >> 4) & 0x0f0f0f0fu) | (h & 0x30303030u)) - char4(32);
    q.q3 = as_type<char4>(((b >> 4) & 0x0f0f0f0fu) | ((h & 0xc0c0c0c0u) >> 2)) - char4(32);
    return q;
}
#endif

// GEMV for Q6_K. Direct port of llama.cpp kernel_mul_mv_q6_K_f32_impl.
template <bool PackedScales, short Rows, short Groups, bool Indexed = false>
static inline void simd_mv_q6k_f32_rows(
    device const uint8_t* w_raw, device const float* x, device float* output,
    uint in_dim, uint out_dim, uint batch, uint3 tgpig, ushort tiisg, ushort sgitg,
    device const float* gate = nullptr, device const uint* logical_ids = nullptr)
{
#if !defined(DORY2_PACKED_Q6) && !defined(DORY2_FAST_Q6)
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;
#endif

    const uint nb = in_dim / Q56K_QK_K;
    const uint first_row = (tgpig.x * Groups + sgitg) * Rows;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 210;

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    float sumf[Rows] = {0.f};
    float yl[16];

    device const float * y_base = x + n * in_dim;

    for (uint i = ix; i < nb; i += 2) {
        device const float * y = y_base + i * Q56K_QK_K + y_offset;
        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < Rows; ++row) {
            device const block_q6_K_56 * blk =
                (device const block_q6_K_56 *)(w_raw + (first_row + row) * row_bytes) + i;

            device const uint8_t * q1 = blk->ql + q_offset_l;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = blk->qh + q_offset_h;
#ifdef DORY2_FAST_Q6
            const Q56KFastCodes4 codes = q56k_fast_unpack4(
                q56k_fast_load4(q1), q56k_fast_load4(q2), q56k_fast_load4(qh));
#endif
            char4 sc;
            if (PackedScales) {
                // Adjacent 210-byte Q6_K blocks are only halfword aligned.
                // Select the same byte from each pair of signed sub-block scales.
                const ushort4 words = ushort4(*reinterpret_cast<device const packed_ushort4*>(blk->scales + 8 * ip));
                sc = as_type<char4>(uchar4(words >> ushort4((l0 / 16) * 8)));
            } else {
                device const int8_t* scales = blk->scales + is;
                sc = char4(scales[0], scales[2], scales[4], scales[6]);
            }
            device const half    * dh = &blk->d;

#ifdef DORY2_PACKED_Q6
            const float4 sums = q56k_packed_dot4(
                q56k_fast_load4(q1), q56k_fast_load4(q2), q56k_fast_load4(qh), yl);
#else
            float4 sums = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL for (short l = 0; l < 4; ++l) {
#ifdef DORY2_FAST_Q6
                sums[0] += yl[4*l + 0] * float(codes.q0[l]);
                sums[1] += yl[4*l + 1] * float(codes.q1[l]);
                sums[2] += yl[4*l + 2] * float(codes.q2[l]);
                sums[3] += yl[4*l + 3] * float(codes.q3[l]);
#else
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
#endif
            }
#endif

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[1] +
                                  sums[2] * sc[2] + sums[3] * sc[3]);
        }
    }

    for (short row = 0; row < Rows && first_row + row < out_dim; ++row) {
        float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            const uint local_row = first_row + row;
            const uint dst = Indexed ? logical_ids[local_row] : n * out_dim + local_row;
            // Only the gated FFN specialization reads the residual in place.
            if (gate) tot = output[dst] + (1.0f + gate[first_row + row]) * tot;
            output[dst] = tot;
        }
    }
}

template <bool PackedScales>
kernel void simd_mv_q6k_f32_impl(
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
    simd_mv_q6k_f32_rows<PackedScales, MV6_NR0, MV6_NSG>(
        w_raw, x, output, in_dim, out_dim, batch, tgpig, tiisg, sgitg);
}

using Q6KMatVec = void(device const uint8_t*, device const float*, device float*,
                       constant uint&, constant uint&, constant uint&, uint3, ushort, ushort);
#ifdef DORY2_FAST_Q6
// Dory compiles a separate source for the packed path. Do not publish
// the shared GEMV names from it. The pipeline cache is keyed by name.
template [[host_name("dory2_mv_q6_k_packed")]] kernel Q6KMatVec simd_mv_q6k_f32_impl<true>;
#elif defined(DORY2_PACKED_Q6)
// The new transform has distinct cache keys for packed and plain scale reads.
template [[host_name("dory2_mv_q6_k_plain")]] kernel Q6KMatVec simd_mv_q6k_f32_impl<false>;
template [[host_name("dory2_mv_q6_k_packed")]] kernel Q6KMatVec simd_mv_q6k_f32_impl<true>;
#else
template [[host_name("simd_mv_q6k_f32")]] kernel Q6KMatVec simd_mv_q6k_f32_impl<false>;
template [[host_name("simd_mv_q6k_f32_packed")]] kernel Q6KMatVec simd_mv_q6k_f32_impl<true>;
#endif

#ifdef DORY2_ADAPTIVE_HEAD
// Segmented vocabulary-head projection. The tile and reduction are exactly
// the packed Q6_K matvec above; only the final row addresses come from the
// caller's segment-sized logical-id slice.
kernel void dory2_head_q6_k_indexed(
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
    if (in_dim != 3072u || batch != 1u) return;
    simd_mv_q6k_f32_rows<true, MV6_NR0, MV6_NSG, true>(
        w_raw, x, output, in_dim, out_dim, batch, tgpig, tiisg, sgitg, nullptr, logical_ids);
}
#endif

// Same arithmetic as simd_mv_q6k_f32, but folds the final residual add into
// the output write. Used by the decode FFN-down path to remove one add kernel.
kernel void simd_mv_q6k_f32_add(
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
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const uint nb = in_dim / Q56K_QK_K;
    const uint first_row = (tgpig.x * MV6_NSG + sgitg) * MV6_NR0;
    const uint n = tgpig.y;
    if (first_row >= out_dim || n >= batch) return;

    const uint row_bytes = nb * 210;

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    float sumf[MV6_NR0] = {0.f};
    float yl[16];

    device const float * y_base = x + n * in_dim;

    for (uint i = ix; i < nb; i += 2) {
        device const float * y = y_base + i * Q56K_QK_K + y_offset;
        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < MV6_NR0; ++row) {
            device const block_q6_K_56 * blk =
                (device const block_q6_K_56 *)(w_raw + (first_row + row) * row_bytes) + i;

            device const uint8_t * q1 = blk->ql + q_offset_l;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = blk->qh + q_offset_h;
            device const int8_t  * sc = blk->scales + is;
            device const half    * dh = &blk->d;

            float4 sums = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL for (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] +
                                  sums[2] * sc[4] + sums[3] * sc[6]);
        }
    }

    for (short row = 0; row < MV6_NR0 && first_row + row < out_dim; ++row) {
        float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            const uint out_idx = n * out_dim + first_row + row;
            output[out_idx] = residual[out_idx] + tot;
        }
    }
}

kernel void simd_mv_q8_0_top2_tiles_f32(
    device const uint8_t* w_raw              [[buffer(0)]],
    device const float*   x                  [[buffer(1)]],
    device       float*   tile_values        [[buffer(2)]],
    device       uint*    tile_ids           [[buffer(3)]],
    device       float*   tile_second_values [[buffer(4)]],
    device       uint*    tile_second_ids    [[buffer(5)]],
    constant     uint&    in_dim             [[buffer(6)]],
    constant     uint&    out_dim            [[buffer(7)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const uint nb = in_dim / Q8_0_QK;
    const uint row_bytes = nb * 34;

    threadgroup float sg_values[MV8_NSG];
    threadgroup uint  sg_ids[MV8_NSG];
    threadgroup float sg_second_values[MV8_NSG];
    threadgroup uint  sg_second_ids[MV8_NSG];

    float best = -INFINITY;
    uint best_id = 0;
    float second = -INFINITY;
    uint second_id = 0;

    for (short tile_row = 0; tile_row < (MV8_TOP_ROWS_PER_TG + MV8_NSG - 1) / MV8_NSG; ++tile_row) {
        const uint row_id = tgpig.x * MV8_TOP_ROWS_PER_TG + tile_row * MV8_NSG + sgitg;
        if (row_id >= out_dim) continue;

        float sumf = 0.0f;
        for (uint ib = 0; ib < nb; ++ib) {
            device const block_q8_0_56 * blk =
                (device const block_q8_0_56 *)(w_raw + row_id * row_bytes) + ib;
            sumf += (float)blk->d * x[ib * Q8_0_QK + tiisg] * (float)blk->qs[tiisg];
        }

        const float total = simd_sum(sumf);
        if (tiisg == 0) {
            qwen35_update_top2(total, row_id, best, best_id, second, second_id);
        }
    }

    if (tiisg == 0) {
        sg_values[sgitg] = best;
        sg_ids[sgitg] = best_id;
        sg_second_values[sgitg] = second;
        sg_second_ids[sgitg] = second_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg == 0) {
        float group_best = -INFINITY;
        uint group_best_id = 0;
        float group_second = -INFINITY;
        uint group_second_id = 0;
        for (uint i = 0; i < MV8_NSG; ++i) {
            qwen35_update_top2(sg_values[i], sg_ids[i],
                               group_best, group_best_id, group_second, group_second_id);
            qwen35_update_top2(sg_second_values[i], sg_second_ids[i],
                               group_best, group_best_id, group_second, group_second_id);
        }
        tile_values[tgpig.x] = group_best;
        tile_ids[tgpig.x] = group_best_id;
        tile_second_values[tgpig.x] = group_second;
        tile_second_ids[tgpig.x] = group_second_id;
    }
}

// Q6_K lm-head greedy top1. This computes the same per-row dot products as
// `simd_mv_q6k_f32`, but each threadgroup emits only the best row in a small
// tile instead of materializing the full vocab logits vector. It is intended
// only for greedy decode experiments where full logits are not needed.
constant short MV6_TOP_ROWS_PER_TG = 12;

kernel void simd_mv_q6k_top1_tiles_f32(
    device const uint8_t* w_raw       [[buffer(0)]],
    device const float*   x           [[buffer(1)]],
    device       float*   tile_values [[buffer(2)]],
    device       uint*    tile_ids    [[buffer(3)]],
    constant     uint&    in_dim      [[buffer(4)]],
    constant     uint&    out_dim     [[buffer(5)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const uint nb = in_dim / Q56K_QK_K;
    const uint row_bytes = nb * 210;

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    threadgroup float sg_values[MV6_NSG];
    threadgroup uint  sg_ids[MV6_NSG];

    float best = -INFINITY;
    uint best_id = 0;

    for (short tile_row = 0; tile_row < MV6_TOP_ROWS_PER_TG / MV6_NSG; ++tile_row) {
        const uint row_id = tgpig.x * MV6_TOP_ROWS_PER_TG + tile_row * MV6_NSG + sgitg;
        if (row_id >= out_dim) continue;

        float sumf = 0.0f;
        float yl[16];

        for (uint i = ix; i < nb; i += 2) {
            device const float * y = x + i * Q56K_QK_K + y_offset;
            for (short l = 0; l < 4; ++l) {
                yl[4*l + 0] = y[l +  0];
                yl[4*l + 1] = y[l + 32];
                yl[4*l + 2] = y[l + 64];
                yl[4*l + 3] = y[l + 96];
            }

            device const block_q6_K_56 * blk =
                (device const block_q6_K_56 *)(w_raw + row_id * row_bytes) + i;

            device const uint8_t * q1 = blk->ql + q_offset_l;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = blk->qh + q_offset_h;
            device const int8_t  * sc = blk->scales + is;
            device const half    * dh = &blk->d;

            float4 sums = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL for (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] +
                             sums[2] * sc[4] + sums[3] * sc[6]);
        }

        const float total = simd_sum(sumf);
        if (tiisg == 0 && (total > best || (total == best && row_id < best_id))) {
            best = total;
            best_id = row_id;
        }
    }

    if (tiisg == 0) {
        sg_values[sgitg] = best;
        sg_ids[sgitg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg == 0) {
        float group_best = sg_values[0];
        uint group_best_id = sg_ids[0];
        for (uint i = 1; i < MV6_NSG; ++i) {
            const float v = sg_values[i];
            const uint id = sg_ids[i];
            if (v > group_best || (v == group_best && id < group_best_id)) {
                group_best = v;
                group_best_id = id;
            }
        }
        tile_values[tgpig.x] = group_best;
        tile_ids[tgpig.x] = group_best_id;
    }
}

// Q6_K top1 over an explicit allowed-id list. This is exact only over the
// supplied candidate set; callers must prove excluded tokens are invalid (for
// example by grammar/schema state) before using it as constrained decoding.
kernel void simd_mv_q6k_top1_allowed_tiles_f32(
    device const uint8_t* w_raw       [[buffer(0)]],
    device const float*   x           [[buffer(1)]],
    device const uint*    allowed_ids [[buffer(2)]],
    device       float*   tile_values [[buffer(3)]],
    device       uint*    tile_ids    [[buffer(4)]],
    constant     uint&    in_dim      [[buffer(5)]],
    constant     uint&    out_dim     [[buffer(6)]],
    constant     uint&    allowed_n   [[buffer(7)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const uint nb = in_dim / Q56K_QK_K;
    const uint row_bytes = nb * 210;

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    threadgroup float sg_values[MV6_NSG];
    threadgroup uint  sg_ids[MV6_NSG];

    float best = -INFINITY;
    uint best_id = 0;

    for (short tile_row = 0; tile_row < MV6_TOP_ROWS_PER_TG / MV6_NSG; ++tile_row) {
        const uint allowed_index = tgpig.x * MV6_TOP_ROWS_PER_TG + tile_row * MV6_NSG + sgitg;
        if (allowed_index >= allowed_n) continue;

        const uint row_id = allowed_ids[allowed_index];
        if (row_id >= out_dim) continue;

        float sumf = 0.0f;
        float yl[16];

        for (uint i = ix; i < nb; i += 2) {
            device const float * y = x + i * Q56K_QK_K + y_offset;
            for (short l = 0; l < 4; ++l) {
                yl[4*l + 0] = y[l +  0];
                yl[4*l + 1] = y[l + 32];
                yl[4*l + 2] = y[l + 64];
                yl[4*l + 3] = y[l + 96];
            }

            device const block_q6_K_56 * blk =
                (device const block_q6_K_56 *)(w_raw + row_id * row_bytes) + i;

            device const uint8_t * q1 = blk->ql + q_offset_l;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = blk->qh + q_offset_h;
            device const int8_t  * sc = blk->scales + is;
            device const half    * dh = &blk->d;

            float4 sums = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL for (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] +
                             sums[2] * sc[4] + sums[3] * sc[6]);
        }

        const float total = simd_sum(sumf);
        if (tiisg == 0 && (total > best || (total == best && row_id < best_id))) {
            best = total;
            best_id = row_id;
        }
    }

    if (tiisg == 0) {
        sg_values[sgitg] = best;
        sg_ids[sgitg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg == 0) {
        float group_best = sg_values[0];
        uint group_best_id = sg_ids[0];
        for (uint i = 1; i < MV6_NSG; ++i) {
            const float v = sg_values[i];
            const uint id = sg_ids[i];
            if (v > group_best || (v == group_best && id < group_best_id)) {
                group_best = v;
                group_best_id = id;
            }
        }
        tile_values[tgpig.x] = group_best;
        tile_ids[tgpig.x] = group_best_id;
    }
}

kernel void simd_mv_q6k_top2_tiles_f32(
    device const uint8_t* w_raw              [[buffer(0)]],
    device const float*   x                  [[buffer(1)]],
    device       float*   tile_values        [[buffer(2)]],
    device       uint*    tile_ids           [[buffer(3)]],
    device       float*   tile_second_values [[buffer(4)]],
    device       uint*    tile_second_ids    [[buffer(5)]],
    constant     uint&    in_dim             [[buffer(6)]],
    constant     uint&    out_dim            [[buffer(7)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const uint nb = in_dim / Q56K_QK_K;
    const uint row_bytes = nb * 210;

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    threadgroup float sg_values[MV6_NSG];
    threadgroup uint  sg_ids[MV6_NSG];
    threadgroup float sg_second_values[MV6_NSG];
    threadgroup uint  sg_second_ids[MV6_NSG];

    float best = -INFINITY;
    uint best_id = 0;
    float second = -INFINITY;
    uint second_id = 0;

    for (short tile_row = 0; tile_row < MV6_TOP_ROWS_PER_TG / MV6_NSG; ++tile_row) {
        const uint row_id = tgpig.x * MV6_TOP_ROWS_PER_TG + tile_row * MV6_NSG + sgitg;
        if (row_id >= out_dim) continue;

        float sumf = 0.0f;
        float yl[16];

        for (uint i = ix; i < nb; i += 2) {
            device const float * y = x + i * Q56K_QK_K + y_offset;
            for (short l = 0; l < 4; ++l) {
                yl[4*l + 0] = y[l +  0];
                yl[4*l + 1] = y[l + 32];
                yl[4*l + 2] = y[l + 64];
                yl[4*l + 3] = y[l + 96];
            }

            device const block_q6_K_56 * blk =
                (device const block_q6_K_56 *)(w_raw + row_id * row_bytes) + i;

            device const uint8_t * q1 = blk->ql + q_offset_l;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = blk->qh + q_offset_h;
            device const int8_t  * sc = blk->scales + is;
            device const half    * dh = &blk->d;

            float4 sums = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL for (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] +
                             sums[2] * sc[4] + sums[3] * sc[6]);
        }

        const float total = simd_sum(sumf);
        if (tiisg == 0) {
            qwen35_update_top2(total, row_id, best, best_id, second, second_id);
        }
    }

    if (tiisg == 0) {
        sg_values[sgitg] = best;
        sg_ids[sgitg] = best_id;
        sg_second_values[sgitg] = second;
        sg_second_ids[sgitg] = second_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg == 0) {
        float group_best = -INFINITY;
        uint group_best_id = 0;
        float group_second = -INFINITY;
        uint group_second_id = 0;
        for (uint i = 0; i < MV6_NSG; ++i) {
            qwen35_update_top2(sg_values[i], sg_ids[i],
                               group_best, group_best_id, group_second, group_second_id);
            qwen35_update_top2(sg_second_values[i], sg_second_ids[i],
                               group_best, group_best_id, group_second, group_second_id);
        }
        tile_values[tgpig.x] = group_best;
        tile_ids[tgpig.x] = group_best_id;
        tile_second_values[tgpig.x] = group_second;
        tile_second_ids[tgpig.x] = group_second_id;
    }
}

// Hoist the input fragment across output rows while keeping each row's
// block accumulation and SIMD reduction in the original order.
template <uint ReusedRows>
inline void simd_mv_q6k_top1_tiles_batch_impl(
    device const uint8_t* w_raw, device const float* x,
    device float* tile_values, device uint* tile_ids,
    uint in_dim, uint out_dim, uint tile_count,
    uint3 tgpig, ushort tiisg, ushort sgitg,
    threadgroup float* sg_values, threadgroup uint* sg_ids)
{
    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const uint nb = in_dim / Q56K_QK_K;
    const uint row_bytes = nb * 210;
    const uint batch_id = tgpig.y;
    device const float* x_row = x + batch_id * in_dim;

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    float best = -INFINITY;
    uint best_id = 0;

    constexpr uint tile_rows_per_sg = MV6_TOP_ROWS_PER_TG / MV6_NSG;
    static_assert(tile_rows_per_sg % ReusedRows == 0);
    const uint first_row = tgpig.x * MV6_TOP_ROWS_PER_TG + sgitg;
    for (uint tile_row = 0; tile_row < tile_rows_per_sg; tile_row += ReusedRows) {
        if (first_row + tile_row * MV6_NSG >= out_dim) break;
        float sumf[ReusedRows] = {};
        for (uint i = ix; i < nb; i += 2) {
            float yl[16];
            device const float * y = x_row + i * Q56K_QK_K + y_offset;
            for (short l = 0; l < 4; ++l) {
                yl[4*l + 0] = y[l +  0];
                yl[4*l + 1] = y[l + 32];
                yl[4*l + 2] = y[l + 64];
                yl[4*l + 3] = y[l + 96];
            }
            FOR_UNROLL for (uint r = 0; r < ReusedRows; ++r) {
                const uint row_id = first_row + (tile_row + r) * MV6_NSG;
                if (row_id >= out_dim) continue;
                device const block_q6_K_56 * blk =
                    (device const block_q6_K_56 *)(w_raw + row_id * row_bytes) + i;

                device const uint8_t * q1 = blk->ql + q_offset_l;
                device const uint8_t * q2 = q1 + 32;
                device const uint8_t * qh = blk->qh + q_offset_h;
                device const int8_t  * sc = blk->scales + is;
                device const half    * dh = &blk->d;

                float4 sums = {0.f, 0.f, 0.f, 0.f};
                FOR_UNROLL for (short l = 0; l < 4; ++l) {
                    sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                    sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                    sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                    sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
                }

                sumf[r] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] +
                                    sums[2] * sc[4] + sums[3] * sc[6]);
            }
        }

        FOR_UNROLL for (uint r = 0; r < ReusedRows; ++r) {
            const uint row_id = first_row + (tile_row + r) * MV6_NSG;
            if (row_id >= out_dim) continue;
            const float total = simd_sum(sumf[r]);
            if (tiisg == 0 && (total > best || (total == best && row_id < best_id))) {
                best = total;
                best_id = row_id;
            }
        }
    }

    if (tiisg == 0) {
        sg_values[sgitg] = best;
        sg_ids[sgitg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg == 0) {
        float group_best = sg_values[0];
        uint group_best_id = sg_ids[0];
        for (uint i = 1; i < MV6_NSG; ++i) {
            const float v = sg_values[i];
            const uint id = sg_ids[i];
            if (v > group_best || (v == group_best && id < group_best_id)) {
                group_best = v;
                group_best_id = id;
            }
        }
        const uint out_idx = batch_id * tile_count + tgpig.x;
        tile_values[out_idx] = group_best;
        tile_ids[out_idx] = group_best_id;
    }
}

kernel void simd_mv_q6k_top1_tiles_batch_f32(
    device const uint8_t* w_raw       [[buffer(0)]],
    device const float*   x           [[buffer(1)]],
    device       float*   tile_values [[buffer(2)]],
    device       uint*    tile_ids    [[buffer(3)]],
    constant     uint&    in_dim      [[buffer(4)]],
    constant     uint&    out_dim     [[buffer(5)]],
    constant     uint&    tile_count  [[buffer(6)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sg_values[MV6_NSG];
    threadgroup uint  sg_ids[MV6_NSG];
    simd_mv_q6k_top1_tiles_batch_impl<1>(
        w_raw, x, tile_values, tile_ids, in_dim, out_dim, tile_count, tgpig, tiisg, sgitg,
        sg_values, sg_ids);
}

kernel void qwen4_q6k_top1_tiles_batch_f32(
    device const uint8_t* w_raw       [[buffer(0)]],
    device const float*   x           [[buffer(1)]],
    device       float*   tile_values [[buffer(2)]],
    device       uint*    tile_ids    [[buffer(3)]],
    constant     uint&    in_dim      [[buffer(4)]],
    constant     uint&    out_dim     [[buffer(5)]],
    constant     uint&    tile_count  [[buffer(6)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float sg_values[MV6_NSG];
    threadgroup uint  sg_ids[MV6_NSG];
    simd_mv_q6k_top1_tiles_batch_impl<MV6_TOP_ROWS_PER_TG / MV6_NSG>(
        w_raw, x, tile_values, tile_ids, in_dim, out_dim, tile_count, tgpig, tiisg, sgitg,
        sg_values, sg_ids);
}

kernel void qwen35_top1_reduce_tiles(
    device const float* tile_values [[buffer(0)]],
    device const uint*  tile_ids    [[buffer(1)]],
    device       uint*  top_id      [[buffer(2)]],
    device       float* top_value   [[buffer(3)]],
    constant     uint&  tile_count  [[buffer(4)]],
    ushort tid [[thread_index_in_threadgroup]])
{
    threadgroup float local_values[256];
    threadgroup uint  local_ids[256];

    float best = -INFINITY;
    uint best_id = 0;
    for (uint i = tid; i < tile_count; i += 256) {
        const float v = tile_values[i];
        const uint id = tile_ids[i];
        if (v > best || (v == best && id < best_id)) {
            best = v;
            best_id = id;
        }
    }

    local_values[tid] = best;
    local_ids[tid] = best_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float group_best = local_values[0];
        uint group_best_id = local_ids[0];
        for (uint i = 1; i < 256; ++i) {
            const float v = local_values[i];
            const uint id = local_ids[i];
            if (v > group_best || (v == group_best && id < group_best_id)) {
                group_best = v;
                group_best_id = id;
            }
        }
        top_id[0] = group_best_id;
        top_value[0] = group_best;
    }
}

kernel void qwen35_top2_reduce_tiles(
    device const float* tile_values        [[buffer(0)]],
    device const uint*  tile_ids           [[buffer(1)]],
    device const float* tile_second_values [[buffer(2)]],
    device const uint*  tile_second_ids    [[buffer(3)]],
    device       uint*  top_id             [[buffer(4)]],
    device       float* top_value          [[buffer(5)]],
    device       uint*  second_id          [[buffer(6)]],
    device       float* second_value       [[buffer(7)]],
    constant     uint&  tile_count         [[buffer(8)]],
    ushort tid [[thread_index_in_threadgroup]])
{
    threadgroup float local_best_values[256];
    threadgroup uint  local_best_ids[256];
    threadgroup float local_second_values[256];
    threadgroup uint  local_second_ids[256];

    float best = -INFINITY;
    uint best_id = 0;
    float second = -INFINITY;
    uint second_id_local = 0;
    for (uint i = tid; i < tile_count; i += 256) {
        qwen35_update_top2(tile_values[i], tile_ids[i], best, best_id, second, second_id_local);
        qwen35_update_top2(tile_second_values[i], tile_second_ids[i], best, best_id, second, second_id_local);
    }

    local_best_values[tid] = best;
    local_best_ids[tid] = best_id;
    local_second_values[tid] = second;
    local_second_ids[tid] = second_id_local;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float group_best = -INFINITY;
        uint group_best_id = 0;
        float group_second = -INFINITY;
        uint group_second_id = 0;
        for (uint i = 0; i < 256; ++i) {
            qwen35_update_top2(local_best_values[i], local_best_ids[i],
                               group_best, group_best_id, group_second, group_second_id);
            qwen35_update_top2(local_second_values[i], local_second_ids[i],
                               group_best, group_best_id, group_second, group_second_id);
        }
        top_id[0] = group_best_id;
        top_value[0] = group_best;
        second_id[0] = group_second_id;
        second_value[0] = group_second;
    }
}

kernel void qwen35_top1_reduce_tiles_batch(
    device const float* tile_values [[buffer(0)]],
    device const uint*  tile_ids    [[buffer(1)]],
    device       uint*  top_id      [[buffer(2)]],
    device       float* top_value   [[buffer(3)]],
    constant     uint&  tile_count  [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]])
{
    threadgroup float local_values[256];
    threadgroup uint  local_ids[256];

    float best = -INFINITY;
    uint best_id = 0;
    const uint base = row * tile_count;
    for (uint i = tid; i < tile_count; i += 256) {
        const float v = tile_values[base + i];
        const uint id = tile_ids[base + i];
        if (v > best || (v == best && id < best_id)) {
            best = v;
            best_id = id;
        }
    }

    local_values[tid] = best;
    local_ids[tid] = best_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float group_best = local_values[0];
        uint group_best_id = local_ids[0];
        for (uint i = 1; i < 256; ++i) {
            const float v = local_values[i];
            const uint id = local_ids[i];
            if (v > group_best || (v == group_best && id < group_best_id)) {
                group_best = v;
                group_best_id = id;
            }
        }
        top_id[row] = group_best_id;
        top_value[row] = group_best;
    }
}

kernel void qwen35_top1_reduce_f16_rows(
    device const half* logits    [[buffer(0)]],
    device       uint* top_id    [[buffer(1)]],
    device       float* top_value [[buffer(2)]],
    constant     uint& out_dim   [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]])
{
    threadgroup float local_values[256];
    threadgroup uint  local_ids[256];

    float best = -INFINITY;
    uint best_id = 0;
    const uint base = row * out_dim;
    for (uint i = tid; i < out_dim; i += 256) {
        const float v = float(logits[base + i]);
        if (v > best || (v == best && i < best_id)) {
            best = v;
            best_id = i;
        }
    }

    local_values[tid] = best;
    local_ids[tid] = best_id;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float group_best = local_values[0];
        uint group_best_id = local_ids[0];
        for (uint i = 1; i < 256; ++i) {
            const float v = local_values[i];
            const uint id = local_ids[i];
            if (v > group_best || (v == group_best && id < group_best_id)) {
                group_best = v;
                group_best_id = id;
            }
        }
        top_id[row] = group_best_id;
        top_value[row] = group_best;
    }
}

kernel void qwen35_top2_reduce_f16_rows(
    device const half* logits        [[buffer(0)]],
    device       uint* top_id        [[buffer(1)]],
    device       float* top_value    [[buffer(2)]],
    device       uint* second_id     [[buffer(3)]],
    device       float* second_value [[buffer(4)]],
    constant     uint& out_dim       [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]])
{
    threadgroup float local_best_values[256];
    threadgroup uint  local_best_ids[256];
    threadgroup float local_second_values[256];
    threadgroup uint  local_second_ids[256];

    float best = -INFINITY;
    uint best_id = 0;
    float second = -INFINITY;
    uint second_id_local = 0;
    const uint base = row * out_dim;
    for (uint i = tid; i < out_dim; i += 256) {
        qwen35_update_top2(float(logits[base + i]), i, best, best_id, second, second_id_local);
    }

    local_best_values[tid] = best;
    local_best_ids[tid] = best_id;
    local_second_values[tid] = second;
    local_second_ids[tid] = second_id_local;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float group_best = -INFINITY;
        uint group_best_id = 0;
        float group_second = -INFINITY;
        uint group_second_id = 0;
        for (uint i = 0; i < 256; ++i) {
            qwen35_update_top2(local_best_values[i], local_best_ids[i],
                               group_best, group_best_id, group_second, group_second_id);
            qwen35_update_top2(local_second_values[i], local_second_ids[i],
                               group_best, group_best_id, group_second, group_second_id);
        }
        top_id[row] = group_best_id;
        top_value[row] = group_best;
        second_id[row] = group_second_id;
        second_value[row] = group_second;
    }
}

kernel void qwen35_store_top1_token_id(
    device const uint* top_id    [[buffer(0)]],
    device       uint* token_ids [[buffer(1)]],
    constant     uint& index     [[buffer(2)]])
{
    token_ids[index] = top_id[0];
}
