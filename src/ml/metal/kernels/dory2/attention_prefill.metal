#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// K and V are already half in the cache. Widen each contiguous 8x8
// tile in registers so both matrix products retain FP32 operands.
static inline simdgroup_float8x8 dory2_load_kv_tile(const threadgroup half *src) {
    simdgroup_half8x8 packed;
    simdgroup_load(packed, src, 8u);
    simdgroup_float8x8 result;
    result.thread_elements()[0] = float(packed.thread_elements()[0]);
    result.thread_elements()[1] = float(packed.thread_elements()[1]);
    return result;
}

// Each set of four SIMD groups owns 32 rows for one query head. The
// grouped variant shares a staged tile across all three heads of a KV head.
#ifdef DORY2_GQA_PREFILL
#define dory2_attention_prefill dory2_attention_prefill_gqa
constant uint dory2_prefill_heads = 3u;
#else
constant uint dory2_prefill_heads = 1u;
#endif

// Cache is the dory2_kv_append layout, with 512 half4s per position.
// Q is FP32 and packed with stride 11264; output is packed with stride 3072.
kernel void dory2_attention_prefill(device const float *q [[buffer(0)]],
                                   device const half4 *cache [[buffer(1)]],
                                   device float *out [[buffer(2)]],
                                   constant uint &pos [[buffer(3)]],
                                   constant uint &rows [[buffer(4)]],
                                   uint3 group [[threadgroup_position_in_grid]],
                                   uint3 grid [[threadgroups_per_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint q0 = group.y * 32u;
    const uint first_head = group.x * dory2_prefill_heads;
    // Uniform guard, before any threadgroup barriers.
    if (first_head >= 24u || q0 >= rows) return;
    const uint h = first_head + sg / 4u;
    const uint fm = ((lane / 4u) & 4u) + ((lane / 2u) % 4u);
    const uint fn = ((lane / 4u) & 2u) * 2u + (lane % 2u) * 2u;
    const uint row = q0 + (sg % 4u) * 8u + fm;
    // Replicate the last real query for tail SIMD elements; never write it.
    const uint safe_row = min(row, rows - 1u);
    const uint position = pos + safe_row;
    // Split a long prefix into 16 nonempty parts. The first 15 own
    // aligned, fully visible tiles. Only the last part needs a causal tail.
    const bool split = grid.z == 16u;
    const uint span = split ? ((pos + q0) / 256u) * 16u : 0u;
    const uint key_begin = group.z * span;
    const uint key_end = split && group.z < 15u ? key_begin + span : pos + min(q0 + 32u, rows);

    using Matrix = simdgroup_matrix<float, 8, 8>;
    Matrix query[16], output[16];
    float2 accumulated[16];
    #pragma clang loop unroll(full)
    for (uint db = 0; db < 16u; ++db) {
        const uint qi = safe_row * 11264u + h * 128u + db * 8u + fn;
        query[db].thread_elements()[0] = q[qi];
        query[db].thread_elements()[1] = q[qi + 1u];
        output[db] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        accumulated[db] = float2(0.0f);
    }
    threadgroup half key_stage[128u * 16u];
    threadgroup half value_stage[16u * 128u];
    float maximum = -INFINITY, denominator = 0.0f;
    float completed = 0.0f, completed_max = -INFINITY;
    const float scale = 0.08838834764831845f;
    for (uint key0 = key_begin; key0 < key_end; key0 += 16u) {
        // Each thread loads contiguous half4s. Transpose K for Q*K^T.
        for (uint item = tid; item < 16u * 32u; item += 128u * dory2_prefill_heads) {
            const uint k = key0 + item / 32u;
            const uint channel4 = item % 32u;
            half4 kh = half4(0.0h), vh = half4(0.0h);
            if (k < key_end) {
                const uint base = k * 512u + (first_head / 3u) * 32u + channel4;
                kh = cache[base];
                vh = cache[base + 256u];
            }
            const uint d = channel4 * 4u, col = item / 32u;
            // For Q*K^T, tile K as [dimension block, key block].
            // Tile V as [key block, dimension block] for softmax(Q*K^T)*V.
            const uint ki = (d / 8u * 2u + col / 8u) * 64u + d % 8u * 8u + col % 8u;
            key_stage[ki +  0u] = kh.x;
            key_stage[ki +  8u] = kh.y;
            key_stage[ki + 16u] = kh.z;
            key_stage[ki + 24u] = kh.w;
            const uint vi = (col / 8u * 16u + d / 8u) * 64u + col % 8u * 8u + d % 8u;
            value_stage[vi + 0u] = vh.x;
            value_stage[vi + 1u] = vh.y;
            value_stage[vi + 2u] = vh.z;
            value_stage[vi + 3u] = vh.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Matrix score[2];
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 2u; ++kb) {
            score[kb] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint db = 0; db < 16u; ++db) {
                Matrix key = dory2_load_kv_tile(key_stage + (db * 2u + kb) * 64u);
                simdgroup_multiply_accumulate(score[kb], query[db], key, score[kb]);
            }
        }
        float row_max = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 2u; ++kb) {
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2u; ++e) {
                const uint key = key0 + kb * 8u + fn + e;
                const float s = key <= position ? score[kb].thread_elements()[e] * scale : -INFINITY;
                score[kb].thread_elements()[e] = s;
                row_max = max(row_max, s);
            }
        }
        // The two lanes in each pair and their xor-8 partners own the same row.
        row_max = max(row_max, simd_shuffle_xor(row_max, 1u));
        row_max = max(row_max, simd_shuffle_xor(row_max, 8u));
        const float next = max(maximum, row_max);
        const float rescale = precise::exp(maximum - next);
        float tile_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint kb = 0; kb < 2u; ++kb) {
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2u; ++e) {
                const float prob = precise::exp(score[kb].thread_elements()[e] - next);
                score[kb].thread_elements()[e] = prob;
                tile_sum += prob;
            }
        }
        tile_sum += simd_shuffle_xor(tile_sum, 1u);
        tile_sum += simd_shuffle_xor(tile_sum, 8u);
        denominator = denominator * rescale + tile_sum;
        maximum = next;
        #pragma clang loop unroll(full)
        for (uint db = 0; db < 16u; ++db) {
            output[db].thread_elements()[0] *= rescale;
            output[db].thread_elements()[1] *= rescale;
            #pragma clang loop unroll(full)
            for (uint kb = 0; kb < 2u; ++kb) {
                Matrix value = dory2_load_kv_tile(value_stage + (kb * 16u + db) * 64u);
                simdgroup_multiply_accumulate(output[db], score[kb], value, output[db]);
            }
        }
        // Bound the rounding error in both the weighted values and their
        // mass. At 256K even a constant half V can drift over 16384 tiles.
        // Fold each 1024-key block in the current running max domain.
        if (position >= 4096u && (key0 & 1023u) == 1008u) {
            const float keep = precise::exp(completed_max - maximum);
            completed = completed * keep + denominator;
            completed_max = maximum;
            denominator = 0.0f;
            #pragma clang loop unroll(full)
            for (uint db = 0; db < 16u; ++db) {
                accumulated[db] = accumulated[db] * keep +
                    float2(output[db].thread_elements()[0], output[db].thread_elements()[1]);
                output[db] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }
        // Protect both stages from overwrite by the next key tile.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < rows) {
        const float keep = precise::exp(completed_max - maximum);
        denominator += completed * keep;
        // Long tiles share the scalar decoder's 33-float4 partial format.
        const uint base = split ? ((row * 24u + h) * 16u + group.z) * 132u
                                : row * 3072u + h * 128u;
        if (split && fn == 0u) {
            out[base + 128u] = maximum;
            out[base + 129u] = denominator;
            out[base + 130u] = out[base + 131u] = 0.0f;
        }
        #pragma clang loop unroll(full)
        for (uint db = 0; db < 16u; ++db) {
            const uint oi = base + db * 8u + fn;
            const float2 value = float2(output[db].thread_elements()[0], output[db].thread_elements()[1])
                               + accumulated[db] * keep;
            out[oi] = split ? value.x : value.x / denominator;
            out[oi + 1u] = split ? value.y : value.y / denominator;
        }
    }
}
