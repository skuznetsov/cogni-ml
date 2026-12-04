// Progressive cold P4 selector and exact split-attention path.
// The cache stores converted 16-row bitplane tiles in place; selector pages
// are complete 64-row ranges, while a final partial range is evaluated whole.
constant uint p4_page_rows = 64;
constant uint p4_kv_heads = 8;
constant uint p4_head_dim = 128;
constant uint p4_partial_width = 130;
constant uint p4_shortlist = 128;
constant uint p4_budget = 64;
constant uint p4_max_pages = 2048;
constant uint p4_lut_size = 513;
constant uint p4_sign_plane = 3;
constant uint p4_refine_plane = 2;

struct P4PageStats {
    float4 maximum;
    float4 denominator;
};

kernel void p4_make_lut(
    device const float* q [[buffer(0)]],
    constant float* calibration [[buffer(1)]],
    device const float* sink [[buffer(2)]],
    device float4* query_lut [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 grid [[threadgroup_position_in_grid]])
{
    const uint kv = grid.z;
    const uint head = 3u * kv;
    device const float* query = q + head * p4_head_dim;
    device float4* lut = query_lut + kv * p4_lut_size;
    const float2 scale = float2(calibration[2u * kv], calibration[2u * kv + 1u]) * rsqrt(128.f);
    for (uint entry = tid; entry < 512u; entry += 128u) {
        const uint channel = 4u * (entry >> 4u);
        const uint pattern = entry & 15u;
        float3 sum = 0.f;
        for (uint component = 0; component < 4u; ++component) {
            const uint c = channel + component;
            const float sign = (pattern & (1u << component)) ? -1.f : 1.f;
            sum += sign * float3(query[c], query[128u + c], query[256u + c]);
        }
        lut[entry] = float4(scale.y * sum, 0.f);
    }
    if (tid == 0) {
        float3 sum = 0.f;
        for (uint c = 0; c < p4_head_dim; ++c) {
            sum += float3(query[c], query[128u + c], query[256u + c]);
        }
        const float3 head_sink = float3(sink[head], sink[head + 1u], sink[head + 2u]);
        lut[512] = float4(scale.x * sum - head_sink, 0.f);
    }
}

static inline float3 p4_lut_dot(uint4 words, threadgroup const float4* lut)
{
    float3 sum = 0.f;
    #pragma clang loop unroll(full)
    for (uint word = 0; word < 4u; ++word) {
        float3 local = 0.f;
        const uint bits = words[word];
        #pragma clang loop unroll(full)
        for (uint nibble = 0; nibble < 8u; ++nibble) {
            const uint entry = (word * 8u + nibble) * 16u + ((bits >> (4u * nibble)) & 15u);
            local += lut[entry].xyz;
        }
        sum += local;
    }
    return sum;
}

static inline void p4_copy_lut(
    device const float4* source, threadgroup float4* lut, uint tid)
{
    for (uint index = tid; index < 512u; index += 128u) lut[index] = source[index];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline float3 p4_simd_max(float3 value)
{
    return float3(simd_max(value.x), simd_max(value.y), simd_max(value.z));
}

static inline float3 p4_simd_sum(float3 value)
{
    return float3(simd_sum(value.x), simd_sum(value.y), simd_sum(value.z));
}

static inline P4PageStats p4_page_stats(float3 row0, float3 row1)
{
    const float3 maximum = p4_simd_max(max(row0, row1));
    const float3 denominator = p4_simd_sum(exp(row0 - maximum) + exp(row1 - maximum));
    return {float4(maximum, 0.f), float4(denominator, 0.f)};
}

kernel void p4_coarse_stats(
    device const uint* keys [[buffer(0)]],
    device const float4* query_lut [[buffer(1)]],
    device P4PageStats* coarse [[buffer(2)]],
    constant uint& cold_rows [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    uint3 grid [[threadgroup_position_in_grid]])
{
    const uint pages = cold_rows / p4_page_rows;
    const uint page = grid.x * 4u + simd;
    const uint kv = grid.z;
    device const float4* source_lut = query_lut + kv * p4_lut_size;
    threadgroup float4 lut[512];
    p4_copy_lut(source_lut, lut, tid);
    if (page >= pages) return;
    const uint row = page * p4_page_rows + lane;
    const float3 base = source_lut[512].xyz;
    const float mean = 0.7978845834732056f;
    const float3 score0 = fma(p4_lut_dot(inkling2_p4_plane(keys, row, kv, p4_sign_plane), lut), mean, base);
    const float3 score1 = fma(p4_lut_dot(inkling2_p4_plane(keys, row + 32u, kv, p4_sign_plane), lut), mean, base);
    const P4PageStats stats = p4_page_stats(score0, score1);
    if (lane == 0u) coarse[(size_t)kv * pages + page] = stats;
}

static inline float3 p4_refined_score(
    device const uint* keys, uint row, uint kv_head, float3 base, threadgroup const float4* lut)
{
    const float inner = 0.3270500898361206f;
    const float outer = 1.2751836776733398f;
    const float3 sign_dot = p4_lut_dot(inkling2_p4_plane(keys, row, kv_head, p4_sign_plane), lut);
    const float3 second_dot = p4_lut_dot(inkling2_p4_plane(keys, row, kv_head, p4_refine_plane), lut);
    return fma(sign_dot, (outer + inner) * 0.5f, fma(second_dot, (inner - outer) * 0.5f, base));
}

kernel void p4_refine_stats(
    device const uint* keys [[buffer(0)]],
    device const float4* query_lut [[buffer(1)]],
    device const uint* shortlist [[buffer(2)]],
    device P4PageStats* refined [[buffer(3)]],
    constant uint& cold_rows [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    uint3 grid [[threadgroup_position_in_grid]])
{
    const uint slot = grid.x * 4u + simd;
    const uint kv = grid.z;
    const uint page = shortlist[kv * p4_shortlist + slot];
    device const float4* source_lut = query_lut + kv * p4_lut_size;
    threadgroup float4 lut[512];
    p4_copy_lut(source_lut, lut, tid);
    const uint row = page * p4_page_rows + lane;
    const float3 base = source_lut[512].xyz;
    const float3 score0 = p4_refined_score(keys, row, kv, base, lut);
    const float3 score1 = p4_refined_score(keys, row + 32u, kv, base, lut);
    const P4PageStats stats = p4_page_stats(score0, score1);
    if (lane == 0u) refined[(size_t)kv * p4_shortlist + slot] = stats;
}

static inline P4PageStats p4_hot_stats(device const float* partials, uint kv, uint partitions)
{
    const size_t next = (size_t)partitions * p4_partial_width;
    const size_t first = (size_t)kv * 3u * next + (partitions - 1u) * p4_partial_width;
    return {
        float4(partials[first], partials[first + next], partials[first + 2u * next], 0.f),
        float4(partials[first + 1u], partials[first + next + 1u], partials[first + 2u * next + 1u], 0.f)
    };
}

static inline float3 p4_rebase(P4PageStats stats, float3 maximum)
{
    return stats.denominator.xyz * exp(stats.maximum.xyz - maximum);
}

// A mask entry is the shortlist slot when refined and UINT_MAX otherwise.
static inline P4PageStats p4_selected_stats(
    device const P4PageStats* coarse, device const P4PageStats* refined,
    device const uint* mask, uint page)
{
    if (mask && mask[page] != 0xffffffffu) return refined[mask[page]];
    return coarse[page];
}

static inline float3 p4_block_reduce(
    float3 local, bool is_max, threadgroup float3* reductions, ushort lane, ushort simd)
{
    const float3 subgroup = is_max ? p4_simd_max(local) : p4_simd_sum(local);
    if (lane == 0) reductions[simd] = subgroup;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float3 identity = is_max ? float3(-INFINITY) : float3(0.f);
        const float3 value = lane < 8u ? reductions[lane] : identity;
        const float3 combined = is_max ? p4_simd_max(value) : p4_simd_sum(value);
        if (lane == 0) reductions[0] = combined;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float3 result = reductions[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

static inline void p4_normalization(
    device const P4PageStats* coarse, device const P4PageStats* refined,
    device const uint* mask, uint pages, P4PageStats hot,
    threadgroup float3* reductions, uint tid, ushort lane, ushort simd,
    thread float3& maximum, thread float3& denominator)
{
    float3 local_max = max(float3(0.f), hot.maximum.xyz);
    for (uint page = tid; page < pages; page += 256u) {
        local_max = max(local_max, p4_selected_stats(coarse, refined, mask, page).maximum.xyz);
    }
    maximum = p4_block_reduce(local_max, true, reductions, lane, simd);
    float3 local_mass = 0.f;
    for (uint page = tid; page < pages; page += 256u) {
        local_mass += p4_rebase(p4_selected_stats(coarse, refined, mask, page), maximum);
    }
    denominator = p4_block_reduce(local_mass, false, reductions, lane, simd) +
                  p4_rebase(hot, maximum) + exp(-maximum);
}

static inline void p4_sort_pages(
    threadgroup float* scores, threadgroup ushort* ids, uint count, uint tid)
{
    for (uint width = 2u; width <= count; width *= 2u) {
        for (uint gap = width / 2u; gap > 0u; gap /= 2u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pair = tid; pair < count / 2u; pair += 256u) {
                const uint left = 2u * (pair & ~(gap - 1u)) + (pair & (gap - 1u));
                const uint right = left + gap;
                const float a = scores[left];
                const float b = scores[right];
                const ushort a_id = ids[left];
                const ushort b_id = ids[right];
                const bool left_first = a > b || (a == b && a_id < b_id);
                if (left_first != ((left & width) == 0u)) {
                    scores[left] = b;
                    scores[right] = a;
                    ids[left] = b_id;
                    ids[right] = a_id;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void p4_coarse_select(
    device const P4PageStats* coarse [[buffer(0)]],
    device const float* partials [[buffer(1)]],
    device uint* shortlist [[buffer(2)]],
    device uint* masks [[buffer(3)]],
    constant uint& pages [[buffer(4)]],
    constant uint& partitions [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    uint3 grid [[threadgroup_position_in_grid]])
{
    const uint kv = grid.z;
    device const P4PageStats* current = coarse + (size_t)kv * pages;
    threadgroup float3 reductions[8];
    float3 maximum;
    float3 denominator;
    p4_normalization(current, nullptr, nullptr, pages, p4_hot_stats(partials, kv, partitions),
                     reductions, tid, lane, simd, maximum, denominator);
    threadgroup float scores[p4_max_pages];
    threadgroup ushort ids[p4_max_pages];
    const float3 reciprocal = 1.f / denominator;
    for (uint page = tid; page < p4_max_pages; page += 256u) {
        scores[page] = page < pages ? dot(p4_rebase(current[page], maximum), reciprocal) : -INFINITY;
        ids[page] = ushort(page);
    }
    p4_sort_pages(scores, ids, p4_max_pages, tid);
    for (uint rank = tid; rank < pages; rank += 256u) {
        const uint page = ids[rank];
        masks[(size_t)kv * pages + page] = rank < p4_shortlist ? rank : 0xffffffffu;
        if (rank < p4_shortlist) shortlist[kv * p4_shortlist + rank] = page;
    }
}

kernel void p4_refine_select(
    device const P4PageStats* coarse [[buffer(0)]],
    device const float* partials [[buffer(1)]],
    device const uint* shortlist [[buffer(2)]],
    device const P4PageStats* refined [[buffer(3)]],
    device const uint* masks [[buffer(4)]],
    device uint* selected [[buffer(5)]],
    constant uint& pages [[buffer(6)]],
    constant uint& partitions [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    uint3 grid [[threadgroup_position_in_grid]])
{
    const uint kv = grid.z;
    device const P4PageStats* current = coarse + (size_t)kv * pages;
    device const P4PageStats* detail = refined + (size_t)kv * p4_shortlist;
    device const uint* chosen = shortlist + kv * p4_shortlist;
    threadgroup float3 reductions[8];
    float3 maximum;
    float3 denominator;
    p4_normalization(current, detail, masks + (size_t)kv * pages, pages, p4_hot_stats(partials, kv, partitions),
                     reductions, tid, lane, simd, maximum, denominator);
    threadgroup float scores[p4_shortlist];
    threadgroup ushort ids[p4_shortlist];
    if (tid < p4_shortlist) {
        scores[tid] = dot(p4_rebase(detail[tid], maximum), 1.f / denominator);
        ids[tid] = ushort(chosen[tid]);
    }
    p4_sort_pages(scores, ids, p4_shortlist, tid);
    if (tid < p4_budget) selected[kv * p4_budget + tid] = ids[tid];
}

// Exact P4 evaluation on the selected pages and the complete hot tail.
// The original hot tuple also supplies the per-head selector normalization.
// Selected pages precede the optional partial page and the hot suffix so the
// generic combine kernel preserves the approved ascending accumulation order.
kernel void p4_selected_split(
    device const float* q               [[buffer(0)]],
    device const half* k_tile            [[buffer(1)]],
    device const half* v_tile            [[buffer(2)]],
    device const float* q_relative      [[buffer(3)]],
    device const float* gate            [[buffer(4)]],
    device const float* sink            [[buffer(5)]],
    device const float* relative_bias   [[buffer(6)]],
    device const uint* k_cache            [[buffer(7)]],
    device const half* v_cache           [[buffer(8)]],
    device       float* partials        [[buffer(9)]],
    constant uint& start                [[buffer(10)]],
    constant uint& rows                 [[buffer(11)]],
    constant uint& capacity             [[buffer(12)]],
    constant uint& kv_width             [[buffer(13)]],
    constant uint& n_head               [[buffer(14)]],
    constant uint& n_head_kv            [[buffer(15)]],
    constant uint& head_dim             [[buffer(16)]],
    constant uint& relative_dim         [[buffer(17)]],
    constant uint& relative_extent      [[buffer(18)]],
    constant uint& sliding_window       [[buffer(19)]],
    constant uint& sliding              [[buffer(20)]],
    constant uint& partitions           [[buffer(21)]],
    constant uint& query_row_offset     [[buffer(22)]],
    constant uint& phase                [[buffer(23)]],
    device const uint* selected         [[buffer(24)]],
    threadgroup float* cached_scores    [[threadgroup(0)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort group [[simdgroup_index_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]])
{
    const bool hot = phase == 0;
    const uint phase_index = tgpig.x;
    const uint row = tgpig.y;
    const uint kv_head = tgpig.z;
    const uint cold_rows = capacity;
    const uint full_pages = cold_rows / p4_page_rows;
    const uint tail_rows = cold_rows % p4_page_rows;
    const bool tail = !hot && tail_rows != 0u && phase_index == p4_budget;
    const uint expected_partitions = p4_budget + 1u + (tail_rows != 0u ? 1u : 0u);
    if (phase > 1u || partitions != expected_partitions || row >= rows || kv_head >= n_head_kv || n_head != 3 * n_head_kv ||
        sliding != 0 || head_dim != 128 || relative_dim != 16) return;
    if (!hot && phase_index >= p4_budget + (tail_rows != 0u ? 1u : 0u)) return;
    const uint partition = hot ? partitions - 1u : phase_index;
    if (partition >= partitions) return;

    const uint groups = 8;
    const uint channels = 128;
    const uint position = start + query_row_offset + row;
    const uint key_count = position + 1u;
    uint key_begin;
    uint count;
    if (hot) {
        key_begin = cold_rows;
        count = key_count > key_begin ? key_count - key_begin : 0u;
    } else if (tail) {
        key_begin = full_pages * p4_page_rows;
        count = tail_rows;
    } else {
        const uint page = selected[(size_t)kv_head * p4_budget + phase_index];
        if (page >= full_pages) return;
        key_begin = page * p4_page_rows;
        count = p4_page_rows;
    }
    if (count == 0u || key_begin >= key_count) return;
    const size_t query_head = (size_t)row * n_head + 3 * kv_head;
    device const float* query = q + query_head * channels + lane;
    const float4 q0 = {query[0], query[32], query[64], query[96]};
    query += channels;
    const float4 q1 = {query[0], query[32], query[64], query[96]};
    query += channels;
    const float4 q2 = {query[0], query[32], query[64], query[96]};
    const float3 q_sum = {
        simd_sum((q0[0] + q0[1]) + (q0[2] + q0[3])),
        simd_sum((q1[0] + q1[1]) + (q1[2] + q1[3])),
        simd_sum((q2[0] + q2[1]) + (q2[2] + q2[3])),
    };
    device const float* relative = q_relative + query_head * 16;
    const float3 relative_lane = lane < 16 ? float3(relative[lane], relative[16 + lane], relative[32 + lane]) : float3(0.f);
    const float3 head_sink = {sink[query_head], sink[query_head + 1], sink[query_head + 2]};
    const uint cache_end = min(count, start - min(start, key_begin));
    const uint cold_end = min(cache_end, capacity - min(capacity, key_begin));
    const uint first_tile_row = max(start, key_begin) - start;
    const size_t packed_stride = (size_t)n_head_kv * inkling2_cold_p4_words;
    const size_t packed_head = (size_t)kv_head * inkling2_cold_p4_words;
    const size_t hot_offset = (size_t)cold_rows * packed_stride * sizeof(uint) / sizeof(half);
    device const half* hot_k_cache = reinterpret_cast<device const half*>(k_cache) + hot_offset;
    const size_t head_offset = (size_t)kv_head * channels;
    const size_t key_stride = (size_t)kv_width * groups;

    threadgroup float3 group_maxima[groups];
    float3 local_max = float3(-INFINITY);
    for (uint i = group; i < count;) {
        const auto span = inkling2_split_cold_p4_span(i, count, cache_end, cold_end, key_begin, first_tile_row, capacity);
        if (span.packed) {
            uint key_row = span.row;
            #pragma clang loop unroll_count(2)
            for (; i < span.end; i += groups, key_row += groups) {
                float2 affine;
                const float4 centroids = inkling2_p4_bitplane_key(
                    k_cache, key_row, kv_head, cold_rows, lane, affine);
                const float3 dot = {
                    simd_sum(inkling2_split_qk_partial(q0, centroids)),
                    simd_sum(inkling2_split_qk_partial(q1, centroids)),
                    simd_sum(inkling2_split_qk_partial(q2, centroids)),
                };
                const float3 qk = fma(affine.y, dot, affine.x * q_sum);
                inkling2_store_gqa3_split_score(qk, relative_lane, relative_bias,
                    position - (key_begin + i), relative_extent, head_sink, i, count,
                    lane, cached_scores, local_max);
            }
            continue;
        }
        device const half* key = (span.from_tile ? k_tile : hot_k_cache) +
            (size_t)span.row * kv_width + head_offset + lane;
        #pragma clang loop unroll_count(2)
        for (; i < span.end; i += groups, key += key_stride) {
            const float4 key_lane = {float(key[0]), float(key[32]), float(key[64]), float(key[96])};
            const float3 qk = {
                simd_sum(inkling2_split_qk_partial(q0, key_lane)),
                simd_sum(inkling2_split_qk_partial(q1, key_lane)),
                simd_sum(inkling2_split_qk_partial(q2, key_lane)),
            };
            inkling2_store_gqa3_split_score(qk, relative_lane, relative_bias,
                position - (key_begin + i), relative_extent, head_sink, i, count,
                lane, cached_scores, local_max);
        }
    }
    if (lane == 0) group_maxima[group] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float3 low_max = max(max(group_maxima[0], group_maxima[1]),
                               max(group_maxima[2], group_maxima[3]));
    const float3 high_max = max(max(group_maxima[4], group_maxima[5]),
                                max(group_maxima[6], group_maxima[7]));
    const float3 score_max = max(low_max, high_max);
    const uint channel = group * 32 + lane;
    for (uint i = channel; i < count; i += groups * 32) {
        cached_scores[i] = exp(cached_scores[i] - score_max[0]);
        cached_scores[count + i] = exp(cached_scores[count + i] - score_max[1]);
        cached_scores[2 * count + i] = exp(cached_scores[2 * count + i] - score_max[2]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (channel >= channels) return;

    float3 context = float3(0.f);
    float3 denominator = float3(0.f);
    float3 mean_context = float3(0.f);
    for (uint i = 0; i < count;) {
        const auto span = inkling2_split_cold_p4_span(i, count, cache_end, cold_end, key_begin, first_tile_row, capacity);
        if (span.packed) {
            device const uint* value = reinterpret_cast<device const uint*>(v_cache) +
                (size_t)span.row * packed_stride + packed_head;
            #pragma clang loop unroll_count(4)
            for (; i < span.end; ++i, value += packed_stride) {
                const float3 weight = {cached_scores[i], cached_scores[count + i], cached_scores[2 * count + i]};
                if (group == 0) denominator += weight;
                mean_context = fma(weight, as_type<float>(value[0]), mean_context);
                const float3 weighted_sigma = weight * as_type<float>(value[1]);
                const float centroid = inkling2_cold_p4_centroid(value, channel);
                context = fma(weighted_sigma, centroid, context);
            }
            continue;
        }
        device const half* value = (span.from_tile ? v_tile : v_cache + hot_offset) +
            (size_t)span.row * kv_width + head_offset + channel;
        #pragma clang loop unroll_count(8)
        for (; i < span.end; ++i, value += kv_width) {
            const float3 weight = {cached_scores[i], cached_scores[count + i], cached_scores[2 * count + i]};
            if (group == 0) denominator += weight;
            context += weight * float(*value);
        }
    }
    context += mean_context;
    for (uint head = 0; head < 3; ++head) {
        const size_t partial_base = ((query_head + head) * partitions + partition) * (channels + 2);
        if (channel == 0) {
            partials[partial_base] = score_max[head];
            partials[partial_base + 1] = denominator[head];
        }
        partials[partial_base + 2 + channel] = context[head];
    }
}
