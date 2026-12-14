// Compiled with text_gqa.metal so both routes use the same exact-exp guard.

struct GqaExpPatch {
    uint index;
    float value;
};

struct GqaExpPatches {
    atomic_uint count;
    GqaExpPatch values[GQA_EXP_PATCH_CAPACITY];
};

enum GqaRowStatus : uchar {
    GqaReady = 0,
    GqaReplayOnCpu = 1,
    GqaNeedsExpPatch = 2,
};

kernel void qwen3vl_text_gqa_pack_keys(
    device const float *keys [[buffer(0)]],
    device float *packed [[buffer(1)]],
    constant uint &rows [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lane [[thread_position_in_threadgroup]]) {
    constexpr uint width = 1024;
    constexpr uint tile_width = 16;
    threadgroup float tile[tile_width][tile_width + 1];
    const uint source_row = group.y * tile_width + lane.y;
    const uint source_channel = group.x * tile_width + lane.x;
    if (source_row < rows) {
        tile[lane.y][lane.x] = keys[source_row * width + source_channel];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = group.y * tile_width + lane.x;
    const uint channel = group.x * tile_width + lane.y;
    if (row < rows) {
        packed[channel * rows + row] = tile[lane.x][lane.y];
    }
}

static inline void ordered_gqa_output(
    device float *scores, device const float *v, device const uchar *mask,
    device float *output, threadgroup float &denominator, uint query, uint lane) {
    constexpr uint channels = 128;
    constexpr uint kv_width = 1024;
    if (lane == 0) {
        float sum = 0.0f;
        for (uint key = 0; key <= query; ++key) {
            if (mask[key]) sum += scores[key];
        }
        denominator = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint key = lane; key <= query; key += channels) {
        if (mask[key]) scores[key] = precise::divide(scores[key], denominator);
    }
    threadgroup_barrier(mem_flags::mem_device);
    float sum = 0.0f;
    for (uint key = 0; key <= query; ++key) {
        if (mask[key]) sum += scores[key] * v[key * kv_width + lane];
    }
    const uint bits = as_type<uint>(sum);
    output[lane] = as_type<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

// Each group owns a reusable slice of row scores. K reads for independent
// keys are coalesced. The per-dot channel order and both softmax and PV folds
// still match the CPU reference, including masks with gaps.
kernel void qwen3vl_text_gqa_long(
    device const float *q [[buffer(0)]],
    device const float *packed_k [[buffer(1)]],
    device const float *v [[buffer(2)]],
    device const uchar *mask [[buffer(3)]],
    device float *output [[buffer(4)]],
    constant float &scale [[buffer(5)]],
    device uchar *fallback [[buffer(6)]],
    device float *scratch [[buffer(7)]],
    constant uint &rows [[buffer(8)]],
    constant uint &query_base [[buffer(9)]],
    device GqaExpPatches &patches [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_index [[simdgroup_index_in_threadgroup]]) {
    constexpr uint channels = 128;
    constexpr uint heads = 32;
    constexpr uint kv_heads = 8;
    constexpr uint simdgroups = 4;
    threadgroup float query_values[channels];
    threadgroup float max_by_simd[simdgroups];
    threadgroup uchar status_by_simd[simdgroups];
    threadgroup float maximum;
    threadgroup float denominator;
    threadgroup uchar row_status;

    const uint head = group.y;
    const uint kv_head = head / (heads / kv_heads);
    device const float *keys = packed_k + kv_head * channels * rows;
    const uint scores_offset = (group.x * heads + head) * rows;
    device float *scores = scratch + scores_offset;
    const uint query = query_base + group.x;
    const uint query_head = query * heads + head;
    const uint q_offset = query_head * channels;
    query_values[lane] = q[q_offset + lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_max = -INFINITY;
    for (uint key = lane; key <= query; key += channels) {
        if (mask[key]) {
            float dot = 0.0f;
            #pragma unroll 4
            for (uint column = 0; column < channels; ++column) {
                dot += query_values[column] * keys[column * rows + key];
            }
            const float score = dot * scale;
            scores[key] = score;
            local_max = max(local_max, score);
        }
    }
    const float group_max = simd_max(local_max);
    if (simd_lane == 0) max_by_simd[simd_index] = group_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        maximum = max(max(max_by_simd[0], max_by_simd[1]),
                      max(max_by_simd[2], max_by_simd[3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool patch_exp = false;
    bool replay_row = false;
    for (uint key = lane; key <= query; key += channels) {
        if (mask[key]) {
            const float shifted = scores[key] - maximum;
            bool uncertain = false;
            scores[key] = rounded_exp(shifted, uncertain);
            if (uncertain) {
                if (shifted < -32.0f || !isfinite(shifted)) {
                    replay_row = true;
                    continue;
                }
                const uint slot = atomic_fetch_add_explicit(&patches.count, 1u, memory_order_relaxed);
                if (slot < GQA_EXP_PATCH_CAPACITY) {
                    patches.values[slot].index = scores_offset + key;
                    patches.values[slot].value = shifted;
                    patch_exp = true;
                } else {
                    replay_row = true;
                }
            }
        }
    }
    const bool group_replay = simd_any(replay_row);
    const bool group_patch = simd_any(patch_exp);
    if (simd_lane == 0) {
        status_by_simd[simd_index] = group_replay ? GqaReplayOnCpu :
            (group_patch ? GqaNeedsExpPatch : GqaReady);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (lane == 0) {
        const uchar statuses = status_by_simd[0] | status_by_simd[1] | status_by_simd[2] | status_by_simd[3];
        row_status = (statuses & GqaReplayOnCpu) ? GqaReplayOnCpu : statuses;
        fallback[query_head] = row_status;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row_status == GqaReady) {
        ordered_gqa_output(scores, v + kv_head * channels, mask, output + q_offset, denominator, query, lane);
    }
}

kernel void qwen3vl_text_gqa_finish(
    device const float *v [[buffer(2)]],
    device const uchar *mask [[buffer(3)]],
    device float *output [[buffer(4)]],
    device uchar *fallback [[buffer(6)]],
    device float *scratch [[buffer(7)]],
    constant uint &rows [[buffer(8)]],
    constant uint &query_base [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    constexpr uint channels = 128;
    constexpr uint heads = 32;
    constexpr uint kv_heads = 8;
    threadgroup float denominator;
    threadgroup bool needs_patch;
    const uint query = query_base + group.x;
    const uint query_head = query * heads + group.y;
    if (lane == 0) needs_patch = fallback[query_head] == GqaNeedsExpPatch;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (needs_patch) {
        device float *scores = scratch + (group.x * heads + group.y) * rows;
        const uint kv_head = group.y / (heads / kv_heads);
        ordered_gqa_output(scores, v + kv_head * channels, mask, output + query_head * channels,
                           denominator, query, lane);
        if (lane == 0) fallback[query_head] = GqaReady;
    }
}
