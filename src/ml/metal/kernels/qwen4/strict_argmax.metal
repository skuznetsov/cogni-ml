// Argmax over the ordinary FP32 vocabulary projection, retaining CPU tie and
// non-finite behavior: lowest token ID wins equal scores; any non-finite fails.
#include <metal_stdlib>
using namespace metal;

kernel void qwen4_strict_argmax_tiles(
    device const float *logits [[buffer(0)]],
    device float *partial_scores [[buffer(1)]],
    device uint *partial_ids [[buffer(2)]],
    device uint *partial_non_finite [[buffer(3)]],
    constant uint &vocab [[buffer(4)]],
    uint lane [[thread_index_in_threadgroup]],
    uint tile [[threadgroup_position_in_grid]]) {
    threadgroup float scores[256];
    threadgroup uint ids[256];
    threadgroup uint non_finite[256];

    uint index = tile * 256u + lane;
    float best_score = -INFINITY;
    uint best_id = 0xffffffffu;
    uint invalid = 0u;
    if (index < vocab) {
        float score = logits[index];
        if (!isfinite(score)) {
            invalid = 1u;
        } else {
            best_score = score;
            best_id = index;
        }
    }
    scores[lane] = best_score;
    ids[lane] = best_id;
    non_finite[lane] = invalid;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            uint other = lane + stride;
            non_finite[lane] |= non_finite[other];
            if (ids[other] != 0xffffffffu &&
                (ids[lane] == 0xffffffffu || scores[other] > scores[lane] ||
                 (scores[other] == scores[lane] && ids[other] < ids[lane]))) {
                scores[lane] = scores[other];
                ids[lane] = ids[other];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        partial_scores[tile] = scores[0];
        partial_ids[tile] = ids[0];
        partial_non_finite[tile] = non_finite[0];
    }
}

kernel void qwen4_strict_argmax_final(
    device const float *partial_scores [[buffer(0)]],
    device const uint *partial_ids [[buffer(1)]],
    device const uint *partial_non_finite [[buffer(2)]],
    device uint *result_id [[buffer(3)]],
    device uint *result_valid [[buffer(4)]],
    constant uint &tiles [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    if (index != 0u) return;

    float best_score = -INFINITY;
    uint best_id = 0xffffffffu;
    uint invalid = 0u;
    for (uint tile = 0u; tile < tiles; tile++) {
        invalid |= partial_non_finite[tile];
        uint candidate_id = partial_ids[tile];
        float candidate_score = partial_scores[tile];
        if (candidate_id != 0xffffffffu &&
            (best_id == 0xffffffffu || candidate_score > best_score ||
             (candidate_score == best_score && candidate_id < best_id))) {
            best_score = candidate_score;
            best_id = candidate_id;
        }
    }

    result_id[0] = best_id;
    result_valid[0] = invalid == 0u && best_id != 0xffffffffu ? 1u : 0u;
}
