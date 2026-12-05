#include <metal_stdlib>
using namespace metal;

static inline bool qwen4_moe_f32_is_nonfinite(float value) {
    // Check the exponent bits directly so fast-math finite assumptions cannot
    // turn NaN or infinity router inputs into expert IDs.
    return (as_type<uint>(value) & 0x7f800000u) == 0x7f800000u;
}

static inline float qwen4_moe_sigmoid(float value) {
    return 1.0f / (1.0f + exp(-value));
}

// The final active SIMD group computes the shared expert's gate logit.
kernel void qwen4_moe_router_f32_pair(
    device const float* routed_weights [[buffer(0)]],
    device const float* shared_weights [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* routed [[buffer(3)]],
    device float* shared [[buffer(4)]],
    constant uint& hidden [[buffer(5)]],
    constant uint& experts [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 4 + simd;
    if (row > experts) return;
    const bool shared_row = row == experts;
    device const float* weights = shared_row ? shared_weights : routed_weights + row * hidden;
    device const float* x = input + group.y * hidden;
    float sum = 0.0f;
    for (uint col = lane; col < hidden; col += 32) {
        sum += weights[col] * x[col];
    }
    const float total = simd_sum(sum);
    if (lane == 0) {
        if (shared_row) shared[group.y] = total;
        else routed[group.y * experts + row] = total;
    }
}

kernel void qwen4_moe_route(
    device const float* logits [[buffer(0)]],
    device uint* expert_ids [[buffer(1)]],
    device float* route_weights [[buffer(2)]],
    constant uint& expert_count [[buffer(3)]],
    constant uint& top_k [[buffer(4)]],
    uint token [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    // The host contract admits 1..256 experts and 1..min(8, expert_count)
    // routes. Reject malformed dimensions before forming any buffer address.
    if (expert_count == 0u || expert_count > 256u ||
        top_k == 0u || top_k > 8u || top_k > expert_count) {
        return;
    }

    float lane_logits[8];
    float lane_probs[8];
    uint lane_ids[8];
    uint has_nonfinite = 0u;
    float local_max = -INFINITY;

    // One 32-lane SIMD group owns one token. The fixed eight rounds cover the
    // maximum expert count; partial final rounds never load past the row.
    const ulong row_base = ulong(token) * ulong(expert_count);
    for (uint round = 0u; round < 8u; ++round) {
        const uint expert = lane + round * 32u;
        lane_ids[round] = expert;
        if (expert < expert_count) {
            const float value = logits[row_base + ulong(expert)];
            lane_logits[round] = value;
            has_nonfinite |= uint(qwen4_moe_f32_is_nonfinite(value));
            local_max = max(local_max, value);
        } else {
            lane_logits[round] = -INFINITY;
        }
    }

    const float invalid_input = simd_max(float(has_nonfinite));
    if (invalid_input != 0.0f) {
        if (lane == 0u) {
            const float nan = as_type<float>(0x7fc00000u);
            const ulong route_base = ulong(token) * ulong(top_k);
            for (uint rank = 0u; rank < top_k; ++rank) {
                expert_ids[route_base + ulong(rank)] = 0xffffffffu;
                route_weights[route_base + ulong(rank)] = nan;
            }
        }
        return;
    }

    // Match the full F32 softmax before top-k. Its denominator is common to
    // every candidate, but retaining the probabilities here also preserves
    // ties introduced by F32 rounding. Selected probabilities are normalized
    // again below, as the Qwen4 router does.
    const float max_logit = simd_max(local_max);
    float local_exp_sum = 0.0f;
    for (uint round = 0u; round < 8u; ++round) {
        if (lane_ids[round] < expert_count) {
            lane_probs[round] = exp(lane_logits[round] - max_logit);
            local_exp_sum += lane_probs[round];
        } else {
            lane_probs[round] = 0.0f;
        }
    }
    const float full_exp_sum = simd_sum(local_exp_sum);
    for (uint round = 0u; round < 8u; ++round) {
        lane_probs[round] /= full_exp_sum;
    }

    uint selected_ids[8];
    float selected_probs[8];
    float selected_sum = 0.0f;
    for (uint rank = 0u; rank < top_k; ++rank) {
        float local_best_prob = -INFINITY;
        uint local_best_id = 0xffffffffu;
        for (uint round = 0u; round < 8u; ++round) {
            const uint expert = lane_ids[round];
            if (expert >= expert_count) continue;

            bool already_selected = false;
            for (uint previous = 0u; previous < rank; ++previous) {
                already_selected = already_selected || (selected_ids[previous] == expert);
            }
            if (already_selected) continue;

            const float probability = lane_probs[round];
            if (probability > local_best_prob ||
                (probability == local_best_prob && expert < local_best_id)) {
                local_best_prob = probability;
                local_best_id = expert;
            }
        }

        const float best_probability = simd_max(local_best_prob);
        const uint tie_candidate = local_best_prob == best_probability
            ? local_best_id
            : 0xffffffffu;
        const uint best_id = simd_min(tie_candidate);
        selected_ids[rank] = best_id;
        selected_probs[rank] = best_probability;
        selected_sum += best_probability;
    }

    if (lane == 0u) {
        const ulong route_base = ulong(token) * ulong(top_k);
        for (uint rank = 0u; rank < top_k; ++rank) {
            expert_ids[route_base + ulong(rank)] = selected_ids[rank];
            route_weights[route_base + ulong(rank)] = selected_probs[rank] / selected_sum;
        }
    }
}

kernel void qwen4_moe_swiglu_inplace(
    device float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    const float value = gate[index];
    gate[index] = (value / (1.0f + exp(-value))) * up[index];
}

kernel void qwen4_moe_combine(
    device const float* expert_down [[buffer(0)]],
    device const float* route_weights [[buffer(1)]],
    device const float* shared_down [[buffer(2)]],
    device const float* shared_gate_logits [[buffer(3)]],
    device float* output [[buffer(4)]],
    constant uint& hidden [[buffer(5)]],
    constant uint& top_k [[buffer(6)]],
    constant uint& tokens [[buffer(7)]],
    uint index [[thread_position_in_grid]]) {
    const ulong total = ulong(tokens) * ulong(hidden);
    if (ulong(index) >= total) return;

    const uint token = index / hidden;
    const uint channel = index - token * hidden;
    const ulong route_base = ulong(token) * ulong(top_k);
    float value = 0.0f;
    for (uint rank = 0u; rank < top_k; ++rank) {
        const ulong route = route_base + ulong(rank);
        const ulong expert_offset = route * ulong(hidden) + ulong(channel);
        value += expert_down[expert_offset] * route_weights[route];
    }

    const float shared_gate = qwen4_moe_sigmoid(shared_gate_logits[token]);
    const ulong shared_offset = ulong(token) * ulong(hidden) + ulong(channel);
    output[index] = value + shared_gate * shared_down[shared_offset];
}
