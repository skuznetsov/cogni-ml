// Resident Inkling 2 attention and causal convolution kernels. Inputs are
// row-major Float32 tiles; each query row attends only to its causal prefix.

#include <metal_stdlib>
using namespace metal;

inline float inkling2_resident_convolve_channel(
    device const float* input,
    device const float* weights,
    device const float* dynamic_taps,
    device const float* history,
    uint channels,
    uint taps,
    uint start,
    uint dynamic_heads,
    uint history_slots,
    uint row,
    uint channel)
{
    const uint position = start + row;
    float static_sum = 0.0f;

    for (uint tap = 0; tap < taps; ++tap) {
        const int sample_position = (int)position - (int)(taps - 1 - tap);
        float sample = 0.0f;
        if (sample_position >= 0) {
            if ((uint)sample_position >= start) {
                sample = input[((uint)sample_position - start) * channels + channel];
            } else if (history_slots > 0) {
                sample = history[((uint)sample_position % history_slots) * channels + channel];
            }
        }
        static_sum += sample * weights[channel * taps + tap];
    }

    float dynamic_sum = 0.0f;
    if (dynamic_heads > 0) {
        const uint channels_per_head = channels / dynamic_heads;
        const uint head = channel / channels_per_head;
        const size_t dynamic_base = (size_t)row * (size_t)dynamic_heads * (size_t)taps +
                                    (size_t)head * (size_t)taps;
        for (uint lag = 0; lag < taps; ++lag) {
            const int sample_position = (int)position - (int)lag;
            float sample = 0.0f;
            if (sample_position >= 0) {
                if ((uint)sample_position >= start) {
                    sample = input[((uint)sample_position - start) * channels + channel];
                } else if (history_slots > 0) {
                    sample = history[((uint)sample_position % history_slots) * channels + channel];
                }
            }
            dynamic_sum += sample * dynamic_taps[dynamic_base + lag];
        }
    }

    const float scale_terms = (dynamic_heads > 0 ? 2.0f : 1.0f) * (float)taps + 1.0f;
    const float sum = input[row * channels + channel] + static_sum + dynamic_sum;
    return sum / sqrt(scale_terms);
}

kernel void inkling2_resident_convolution(
    device const float* input          [[buffer(0)]],
    device const float* weights        [[buffer(1)]],
    device const float* dynamic_taps   [[buffer(2)]],
    device const float* history        [[buffer(3)]],
    device       float* output         [[buffer(4)]],
    constant     uint&  channels       [[buffer(5)]],
    constant     uint&  taps           [[buffer(6)]],
    constant     uint&  rows           [[buffer(7)]],
    constant     uint&  start          [[buffer(8)]],
    constant     uint&  dynamic_heads  [[buffer(9)]],
    constant     uint&  history_slots  [[buffer(10)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= rows * channels) return;
    const uint row = tid / channels;
    const uint channel = tid - row * channels;
    output[tid] = inkling2_resident_convolve_channel(input, weights, dynamic_taps, history,
        channels, taps, start, dynamic_heads, history_slots, row, channel);
}

struct Inkling2ScalarConvolutionResidualParams {
    uint channels;
    uint taps;
    uint start;
    uint history_slots;
    uint add_residual;
};

kernel void inkling2_resident_scalar_convolution_residual(
    device const float* input       [[buffer(0)]],
    device const float* weights     [[buffer(1)]],
    device       float* history     [[buffer(2)]],
    device const float* residual    [[buffer(3)]],
    device       float* output      [[buffer(4)]],
    constant Inkling2ScalarConvolutionResidualParams& params [[buffer(5)]],
    uint channel [[thread_position_in_grid]])
{
    if (channel >= params.channels) return;

    const float raw = input[channel];
    const float convolved = inkling2_resident_convolve_channel(input, weights, input, history,
        params.channels, params.taps, params.start, 0, params.history_slots, 0, channel);
    // With no rollback reserve, this write replaces the oldest tap just read.
    if (params.history_slots > 0) {
        history[(params.start % params.history_slots) * params.channels + channel] = raw;
    }
    output[channel] = params.add_residual ? residual[channel] + convolved : convolved;
}

kernel void inkling2_resident_pair_convolution_residual(
    device const float* input       [[buffer(0)]],
    device const float* weights     [[buffer(1)]],
    device       float* history     [[buffer(2)]],
    device const float* residual    [[buffer(3)]],
    device       float* output      [[buffer(4)]],
    constant Inkling2ScalarConvolutionResidualParams& params [[buffer(5)]],
    uint channel [[thread_position_in_grid]])
{
    if (channel >= params.channels) return;

    const uint second = params.channels + channel;
    const float first = inkling2_resident_convolve_channel(input, weights, input, history,
        params.channels, params.taps, params.start, 0, params.history_slots, 0, channel);
    // Both rows consume the old prefix before either history slot changes.
    const float next = inkling2_resident_convolve_channel(input, weights, input, history,
        params.channels, params.taps, params.start, 0, params.history_slots, 1, channel);
    if (params.history_slots > 0) {
        history[(params.start % params.history_slots) * params.channels + channel] = input[channel];
        history[((params.start + 1) % params.history_slots) * params.channels + channel] = input[second];
    }
    output[channel] = params.add_residual ? residual[channel] + first : first;
    output[second] = params.add_residual ? residual[second] + next : next;
}

struct Inkling2ScalarConvolutionPairParams {
    uint channels;
    uint taps;
    uint start;
    uint history_slots;
    uint key_dynamic_heads;
    uint value_dynamic_heads;
};

kernel void inkling2_resident_scalar_kv_convolution(
    device const float* key_input           [[buffer(0)]],
    device const float* key_weights         [[buffer(1)]],
    device const float* key_dynamic_taps    [[buffer(2)]],
    device       float* key_history         [[buffer(3)]],
    device       float* key_output          [[buffer(4)]],
    device const float* value_input         [[buffer(5)]],
    device const float* value_weights       [[buffer(6)]],
    device const float* value_dynamic_taps  [[buffer(7)]],
    device       float* value_history       [[buffer(8)]],
    device       float* value_output        [[buffer(9)]],
    constant Inkling2ScalarConvolutionPairParams& params [[buffer(10)]],
    uint2 tid [[thread_position_in_grid]])
{
    const uint channel = tid.x;
    if (channel >= params.channels) return;

    const bool is_key = tid.y == 0;
    device const float* input = is_key ? key_input : value_input;
    device const float* weights = is_key ? key_weights : value_weights;
    device const float* dynamic_taps = is_key ? key_dynamic_taps : value_dynamic_taps;
    device float* history = is_key ? key_history : value_history;
    device float* output = is_key ? key_output : value_output;
    const uint heads = is_key ? params.key_dynamic_heads : params.value_dynamic_heads;

    output[channel] = inkling2_resident_convolve_channel(input, weights, dynamic_taps, history,
        params.channels, params.taps, params.start, heads, params.history_slots, 0, channel);
    // With no rollback reserve this slot aliases the oldest tap we just read.
    history[(params.start % params.history_slots) * params.channels + channel] = input[channel];
}

kernel void inkling2_resident_paired_kv_convolution(
    device const float* key_input           [[buffer(0)]],
    device const float* key_weights         [[buffer(1)]],
    device const float* key_dynamic_taps    [[buffer(2)]],
    device       float* key_history         [[buffer(3)]],
    device       float* key_output          [[buffer(4)]],
    device const float* value_input         [[buffer(5)]],
    device const float* value_weights       [[buffer(6)]],
    device const float* value_dynamic_taps  [[buffer(7)]],
    device       float* value_history       [[buffer(8)]],
    device       float* value_output        [[buffer(9)]],
    constant Inkling2ScalarConvolutionPairParams& params [[buffer(10)]],
    uint2 tid [[thread_position_in_grid]])
{
    const uint channel = tid.x;
    if (channel >= params.channels) return;

    const bool is_key = tid.y == 0;
    device const float* input = is_key ? key_input : value_input;
    device const float* weights = is_key ? key_weights : value_weights;
    device const float* dynamic_taps = is_key ? key_dynamic_taps : value_dynamic_taps;
    device float* history = is_key ? key_history : value_history;
    device float* output = is_key ? key_output : value_output;
    const uint heads = is_key ? params.key_dynamic_heads : params.value_dynamic_heads;

    const uint second = params.channels + channel;
    output[channel] = inkling2_resident_convolve_channel(input, weights, dynamic_taps, history,
        params.channels, params.taps, params.start, heads, params.history_slots, 0, channel);
    output[second] = inkling2_resident_convolve_channel(input, weights, dynamic_taps, history,
        params.channels, params.taps, params.start, heads, params.history_slots, 1, channel);
    history[(params.start % params.history_slots) * params.channels + channel] = input[channel];
    history[((params.start + 1) % params.history_slots) * params.channels + channel] = input[second];
}

// Commit only the newest input for each history slot. This remains correct
// when a batch is larger than the history ring and avoids write races.
kernel void inkling2_resident_convolution_commit(
    device const float* input       [[buffer(0)]],
    device       float* history     [[buffer(1)]],
    constant     uint&  channels    [[buffer(2)]],
    constant     uint&  rows        [[buffer(3)]],
    constant     uint&  start       [[buffer(4)]],
    constant     uint&  history_slots [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    const uint count = channels * history_slots;
    if (tid >= count || history_slots == 0) return;

    const uint slot = tid / channels;
    const uint channel = tid - slot * channels;
    const uint end_position = start + rows - 1;
    const uint distance = (end_position % history_slots + history_slots - slot) % history_slots;
    if (distance <= end_position - start) {
        const uint candidate = end_position - distance;
        const uint row = candidate - start;
        history[tid] = input[row * channels + channel];
    }
}

struct Inkling2PrepareQKVRParams {
    uint n_head;
    uint n_head_kv;
    uint head_dim;
    uint relative_dim;
    uint start;
    uint sliding;
    uint log_scale_floor;
    float qk_clip;
    float rel_clip;
    float rms_eps;
    float log_scale_alpha;
};

// In-place query clipping and full-attention tau scaling.
inline void inkling2_resident_clip_query_head(
    device float* values,
    device const float* channel_scale,
    constant Inkling2PrepareQKVRParams& params,
    uint row,
    uint head,
    uint width,
    float threshold,
    ushort lane)
{
    const size_t base = ((size_t)row * params.n_head + head) * width;
    const uint chunks = (width + 31) / 32;
    float local_values[8];
    float norm_partial = 0.0f;
    for (uint chunk = 0; chunk < chunks; ++chunk) {
        const uint channel = (uint)lane + chunk * 32;
        float value = 0.0f;
        if (channel < width) {
            value = values[base + channel] * channel_scale[(size_t)head * width + channel];
            norm_partial += value * value;
        }
        local_values[chunk] = value;
    }

    const float norm = sqrt(simd_sum(norm_partial)) + 1.0e-6f;
    const float clip = min(1.0f, threshold / norm);
    float tau = 1.0f;
    if (params.sliding == 0) {
        const float ratio = ((float)(params.start + row) + 1.0f) / (float)params.log_scale_floor;
        tau = 1.0f + params.log_scale_alpha * log(max(1.0f, ratio));
    }

    for (uint chunk = 0; chunk < chunks; ++chunk) {
        const uint channel = (uint)lane + chunk * 32;
        if (channel < width) {
            values[base + channel] = local_values[chunk] * clip * tau;
        }
    }
}

template <typename KV, bool RoundedOracle>
inline KV inkling2_resident_prepared_value(float value)
{
    if (RoundedOracle) return KV(float(half(value)));
    return KV(value);
}

// Each SIMD group prepares one Q, relative-Q, or paired K/V head. The host
// bounds both widths to 256 and dispatches only active rows and heads. K/V
// inputs remain FP32; only the prepared output type varies.
template <typename KV, bool RoundedOracle>
kernel void inkling2_resident_prepare_qkvr(
    device float* queries                 [[buffer(0)]],
    device const float* keys              [[buffer(1)]],
    device const float* values            [[buffer(2)]],
    device float* relative_queries        [[buffer(3)]],
    device const float* query_scale       [[buffer(4)]],
    device const float* relative_scale    [[buffer(5)]],
    constant Inkling2PrepareQKVRParams& params [[buffer(6)]],
    device KV* prepared_keys              [[buffer(7)]],
    device KV* prepared_values            [[buffer(8)]],
    ushort lane [[thread_index_in_simdgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]])
{
    const uint row = tgpig.y;
    const uint head_slot = tgpig.z;
    const uint head_dim = params.head_dim;
    if (head_slot < params.n_head) {
        inkling2_resident_clip_query_head(queries, query_scale, params, row, head_slot,
            head_dim, params.qk_clip, lane);
        return;
    }

    const uint remaining = head_slot - params.n_head;
    if (remaining < params.n_head) {
        inkling2_resident_clip_query_head(relative_queries, relative_scale, params, row, remaining,
            params.relative_dim, params.rel_clip, lane);
        return;
    }

    const uint kv_head = remaining - params.n_head;
    const size_t base = ((size_t)row * params.n_head_kv + kv_head) * head_dim;
    const uint chunks = (head_dim + 31) / 32;
    float key_values[8];
    float value_values[8];
    float key_partial = 0.0f;
    float value_partial = 0.0f;
    for (uint chunk = 0; chunk < chunks; ++chunk) {
        const uint channel = (uint)lane + chunk * 32;
        float key = 0.0f;
        float value = 0.0f;
        if (channel < head_dim) {
            key = keys[base + channel];
            value = values[base + channel];
            key_partial += key * key;
            value_partial += value * value;
        }
        key_values[chunk] = key;
        value_values[chunk] = value;
    }

    const float key_norm = sqrt(simd_sum(key_partial)) + 1.0e-6f;
    const float key_clip = min(1.0f, params.qk_clip / key_norm);
    const float value_mean_square = simd_sum(value_partial) / (float)head_dim;
    const float value_scale = rsqrt(value_mean_square + params.rms_eps);
    for (uint chunk = 0; chunk < chunks; ++chunk) {
        const uint channel = (uint)lane + chunk * 32;
        if (channel < head_dim) {
            const float prepared_key = key_values[chunk] * key_clip;
            const float prepared_value = value_values[chunk] * value_scale;
            prepared_keys[base + channel] = inkling2_resident_prepared_value<KV, RoundedOracle>(prepared_key);
            prepared_values[base + channel] = inkling2_resident_prepared_value<KV, RoundedOracle>(prepared_value);
        }
    }
}

typedef decltype(inkling2_resident_prepare_qkvr<float, false>) inkling2_resident_prepare_qkvr_f32_t;
template [[host_name("inkling2_resident_prepare_qkvr")]] kernel inkling2_resident_prepare_qkvr_f32_t inkling2_resident_prepare_qkvr<float, false>;
typedef decltype(inkling2_resident_prepare_qkvr<float, true>) inkling2_resident_prepare_qkvr_rounded_f32_t;
template [[host_name("inkling2_resident_prepare_qkvr_rounded_f32")]] kernel inkling2_resident_prepare_qkvr_rounded_f32_t inkling2_resident_prepare_qkvr<float, true>;
typedef decltype(inkling2_resident_prepare_qkvr<half, false>) inkling2_resident_prepare_qkvr_f16_t;
template [[host_name("inkling2_resident_prepare_qkvr_f16")]] kernel inkling2_resident_prepare_qkvr_f16_t inkling2_resident_prepare_qkvr<half, false>;

template <typename KV>
inline float inkling2_resident_score(
    device const float* query,
    device const KV* key,
    device const float* query_relative,
    device const float* relative_bias,
    float sink,
    uint head_dim,
    uint relative_dim,
    uint distance,
    uint relative_extent,
    ushort lane)
{
    float qk_partial = 0.0f;
    for (uint dim = (uint)lane; dim < head_dim; dim += 32) {
        qk_partial += query[dim] * float(key[dim]);
    }
    float score = simd_sum(qk_partial) * rsqrt((float)head_dim);
    if (distance < relative_extent) {
        float relative_partial = 0.0f;
        const size_t bias_base = (size_t)distance * (size_t)relative_dim;
        for (uint dim = (uint)lane; dim < relative_dim; dim += 32) {
            relative_partial += query_relative[dim] * relative_bias[bias_base + dim];
        }
        score += simd_sum(relative_partial);
    }
    return score - sink;
}

// Score one query against a key already loaded by the calling SIMD group.
// The four additions per lane retain inkling2_resident_score's FP32 order
// while allowing the shared-K prefill kernel to reuse one K tuple for GQA.
inline float inkling2_resident_score_with_key(
    device const float* query,
    thread const float* key_values,
    device const float* query_relative,
    device const float* relative_bias,
    float sink,
    uint head_dim,
    uint relative_dim,
    uint distance,
    uint relative_extent,
    ushort lane)
{
    float qk_partial = 0.0f;
    for (uint chunk = 0; chunk < 4; ++chunk) {
        const uint dim = (uint)lane + chunk * 32;
        qk_partial += query[dim] * key_values[chunk];
    }
    float score = simd_sum(qk_partial) * rsqrt((float)head_dim);
    if (distance < relative_extent) {
        float relative_partial = 0.0f;
        const size_t bias_base = (size_t)distance * (size_t)relative_dim;
        for (uint dim = (uint)lane; dim < relative_dim; dim += 32) {
            relative_partial += query_relative[dim] * relative_bias[bias_base + dim];
        }
        score += simd_sum(relative_partial);
    }
    return score - sink;
}

// One SIMD group handles one query row and one query head. Scores are streamed
// twice (max, then denominator/context), avoiding a context-length scratch tile.
template <typename KV>
kernel void inkling2_resident_attention(
    device const float* q               [[buffer(0)]],
    device const KV* k_tile             [[buffer(1)]],
    device const KV* v_tile             [[buffer(2)]],
    device const float* q_relative      [[buffer(3)]],
    device const float* gate            [[buffer(4)]],
    device const float* sink            [[buffer(5)]],
    device const float* relative_bias   [[buffer(6)]],
    device const KV* k_cache            [[buffer(7)]],
    device const KV* v_cache            [[buffer(8)]],
    device       float* output          [[buffer(9)]],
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
    constant uint& query_row_offset     [[buffer(21)]],
    ushort lane [[thread_index_in_simdgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]])
{
    const uint row = tgpig.y;
    const uint head = tgpig.z;
    if (row >= rows || head >= n_head || head_dim > 256) return;

    const uint position = start + query_row_offset + row;
    const uint kv_head = head / (n_head / n_head_kv);
    const size_t q_base = (size_t)row * (size_t)n_head * (size_t)head_dim + (size_t)head * (size_t)head_dim;
    const size_t relative_base = (size_t)row * (size_t)n_head * (size_t)relative_dim + (size_t)head * (size_t)relative_dim;
    const size_t gate_base = q_base;
    const size_t output_base = q_base;
    uint first_key = 0;
    if (sliding != 0 && position + 1 > sliding_window) {
        first_key = position + 1 - sliding_window;
    }

    float max_score = 0.0f; // Learned sink is a zero logit in the denominator.
    for (uint key_position = first_key; key_position <= position; ++key_position) {
        const bool in_tile = key_position >= start;
        const uint slot = sliding != 0 ? key_position % capacity : key_position;
        const size_t cache_base = (size_t)slot * (size_t)kv_width + (size_t)kv_head * (size_t)head_dim;
        device const KV* key = k_cache + cache_base;
        if (in_tile) {
            const size_t tile_base = (size_t)(key_position - start) * (size_t)kv_width + (size_t)kv_head * (size_t)head_dim;
            key = k_tile + tile_base;
        }
        const uint distance = position - key_position;
        const float score = inkling2_resident_score(
            q + q_base, key, q_relative + relative_base, relative_bias,
            sink[(size_t)row * (size_t)n_head + head], head_dim, relative_dim,
            distance, relative_extent, lane);
        max_score = max(max_score, score);
    }

    float denominator = exp(-max_score);
    const uint chunks = (head_dim + 31) / 32;
    float context[8];
    for (uint chunk = 0; chunk < chunks; ++chunk) context[chunk] = 0.0f;
    for (uint key_position = first_key; key_position <= position; ++key_position) {
        const bool in_tile = key_position >= start;
        const uint slot = sliding != 0 ? key_position % capacity : key_position;
        const size_t cache_base = (size_t)slot * (size_t)kv_width + (size_t)kv_head * (size_t)head_dim;
        device const KV* key = k_cache + cache_base;
        device const KV* value = v_cache + cache_base;
        if (in_tile) {
            const size_t tile_base = (size_t)(key_position - start) * (size_t)kv_width + (size_t)kv_head * (size_t)head_dim;
            key = k_tile + tile_base;
            value = v_tile + tile_base;
        }
        const uint distance = position - key_position;
        const float score = inkling2_resident_score(
            q + q_base, key, q_relative + relative_base, relative_bias,
            sink[(size_t)row * (size_t)n_head + head], head_dim, relative_dim,
            distance, relative_extent, lane);
        const float weight = exp(score - max_score);
        denominator += weight;
        for (uint chunk = 0; chunk < chunks; ++chunk) {
            const uint channel = (uint)lane + chunk * 32;
            if (channel < head_dim) {
                context[chunk] += weight * float(value[channel]);
            }
        }
    }

    for (uint chunk = 0; chunk < chunks; ++chunk) {
        const uint channel = (uint)lane + chunk * 32;
        if (channel < head_dim) {
            const float gate_value = gate[gate_base + channel];
            const float sigmoid = 1.0f / (1.0f + exp(-gate_value));
            output[output_base + channel] = (context[chunk] / denominator) * sigmoid;
        }
    }
}

typedef decltype(inkling2_resident_attention<float>) inkling2_resident_attention_f32_t;
template [[host_name("inkling2_resident_attention")]] kernel inkling2_resident_attention_f32_t inkling2_resident_attention<float>;
typedef decltype(inkling2_resident_attention<half>) inkling2_resident_attention_f16_t;
template [[host_name("inkling2_resident_attention_f16")]] kernel inkling2_resident_attention_f16_t inkling2_resident_attention<half>;

// Prefill specialization for one row and query head. Four SIMD groups compute
// four key scores at a time; the cached scores then feed max, softmax, and
// context without recomputing QK or relative-position terms.
template <typename KV>
kernel void inkling2_resident_attention_prefill_scores(
    device const float* q               [[buffer(0)]],
    device const KV* k_tile             [[buffer(1)]],
    device const KV* v_tile             [[buffer(2)]],
    device const float* q_relative      [[buffer(3)]],
    device const float* gate            [[buffer(4)]],
    device const float* sink            [[buffer(5)]],
    device const float* relative_bias   [[buffer(6)]],
    device const KV* k_cache            [[buffer(7)]],
    device const KV* v_cache            [[buffer(8)]],
    device       float* output          [[buffer(9)]],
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
    constant uint& query_row_offset     [[buffer(21)]],
    constant uint& score_slots          [[buffer(22)]],
    threadgroup float* cached_scores    [[threadgroup(0)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort group [[simdgroup_index_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]])
{
    const uint row = tgpig.y;
    const uint head = tgpig.z;
    if (row >= rows || head >= n_head || head_dim != 128 || relative_dim != 16) return;

    const uint position = start + query_row_offset + row;
    const uint kv_head = head / (n_head / n_head_kv);
    const size_t q_base = (size_t)row * (size_t)n_head * (size_t)head_dim + (size_t)head * (size_t)head_dim;
    const size_t relative_base = (size_t)row * (size_t)n_head * (size_t)relative_dim + (size_t)head * (size_t)relative_dim;
    uint first_key = 0;
    if (sliding != 0 && position + 1 > sliding_window) {
        first_key = position + 1 - sliding_window;
    }
    const uint key_count = position - first_key + 1;
    if (key_count > score_slots) return;

    for (uint key_index = (uint)group; key_index < key_count; key_index += 4) {
        const uint key_position = first_key + key_index;
        const bool in_tile = key_position >= start;
        const uint slot = sliding != 0 ? key_position % capacity : key_position;
        const size_t cache_base = (size_t)slot * (size_t)kv_width + (size_t)kv_head * (size_t)head_dim;
        device const KV* key = k_cache + cache_base;
        if (in_tile) {
            const size_t tile_base = (size_t)(key_position - start) * (size_t)kv_width + (size_t)kv_head * (size_t)head_dim;
            key = k_tile + tile_base;
        }
        const uint distance = position - key_position;
        const float score = inkling2_resident_score(
            q + q_base, key, q_relative + relative_base, relative_bias,
            sink[(size_t)row * (size_t)n_head + head], head_dim, relative_dim,
            distance, relative_extent, lane);
        if (lane == 0) cached_scores[key_index] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (group == 0 && lane == 0) {
        float max_score = 0.0f; // The learned sink is a zero logit.
        for (uint key_index = 0; key_index < key_count; ++key_index) {
            max_score = max(max_score, cached_scores[key_index]);
        }
        cached_scores[score_slots] = max_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thread_index = (uint)group * 32 + (uint)lane;
    const float max_score = cached_scores[score_slots];
    for (uint key_index = thread_index; key_index < key_count; key_index += 128) {
        cached_scores[key_index] = exp(cached_scores[key_index] - max_score);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint channel = thread_index;
    const size_t output_base = q_base;
    float context = 0.0f;
    float denominator = exp(-max_score);
    for (uint key_index = 0; key_index < key_count; ++key_index) {
        const uint key_position = first_key + key_index;
        const float weight = cached_scores[key_index];
        denominator += weight;

        const bool in_tile = key_position >= start;
        const uint slot = sliding != 0 ? key_position % capacity : key_position;
        const uint kv_row = in_tile ? key_position - start : slot;
        const size_t value_base = (size_t)kv_row * (size_t)kv_width + (size_t)kv_head * (size_t)head_dim;
        device const KV* value = (in_tile ? v_tile : v_cache) + value_base;
        context += weight * float(value[channel]);
    }

    const float gate_value = gate[output_base + channel];
    const float sigmoid = 1.0f / (1.0f + exp(-gate_value));
    output[output_base + channel] = (context / denominator) * sigmoid;
}

typedef decltype(inkling2_resident_attention_prefill_scores<float>) inkling2_resident_attention_prefill_scores_f32_t;
template [[host_name("inkling2_resident_attention_prefill_scores")]] kernel inkling2_resident_attention_prefill_scores_f32_t inkling2_resident_attention_prefill_scores<float>;
typedef decltype(inkling2_resident_attention_prefill_scores<half>) inkling2_resident_attention_prefill_scores_f16_t;
template [[host_name("inkling2_resident_attention_prefill_scores_f16")]] kernel inkling2_resident_attention_prefill_scores_f16_t inkling2_resident_attention_prefill_scores<half>;

// GQA prefill specialization for two adjacent rows and one KV head. One SIMD
// group loads each K tuple once and forms all visible scores for its six query
// heads. The value pass likewise loads each V channel once and updates all six
// contexts in ascending absolute-key order.
template <typename KV>
kernel void inkling2_resident_attention_prefill_shared_kv(
    device const float* q               [[buffer(0)]],
    device const KV* k_tile             [[buffer(1)]],
    device const KV* v_tile             [[buffer(2)]],
    device const float* q_relative      [[buffer(3)]],
    device const float* gate            [[buffer(4)]],
    device const float* sink            [[buffer(5)]],
    device const float* relative_bias   [[buffer(6)]],
    device const KV* k_cache            [[buffer(7)]],
    device const KV* v_cache            [[buffer(8)]],
    device       float* output          [[buffer(9)]],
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
    constant uint& query_row_offset     [[buffer(21)]],
    constant uint& score_slots          [[buffer(22)]],
    threadgroup float* cached_scores    [[threadgroup(0)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort group [[simdgroup_index_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]])
{
    const uint first_row = tgpig.y * 2;
    const uint kv_head = tgpig.z;
    if (first_row >= rows || kv_head >= n_head_kv ||
        head_dim != 128 || relative_dim != 16 || n_head != n_head_kv * 3) return;

    const uint second_row = first_row + 1;
    const bool has_second_row = second_row < rows;
    const uint position0 = start + query_row_offset + first_row;
    const uint position1 = start + query_row_offset + second_row;
    uint first_key0 = 0;
    uint first_key1 = 0;
    if (sliding != 0 && position0 + 1 > sliding_window) {
        first_key0 = position0 + 1 - sliding_window;
    }
    if (has_second_row && sliding != 0 && position1 + 1 > sliding_window) {
        first_key1 = position1 + 1 - sliding_window;
    }
    const uint union_first = has_second_row ? min(first_key0, first_key1) : first_key0;
    const uint union_last = has_second_row ? position1 : position0;
    const uint union_count = union_last - union_first + 1;
    const uint score_stride = score_slots + 1;
    if (union_count > score_slots + 1) return;

    // Each group owns every fourth absolute key. Its lanes load that key's
    // four FP32 channel chunks once, then reuse them for up to six scores.
    for (uint key_index = (uint)group; key_index < union_count; key_index += 4) {
        const uint key_position = union_first + key_index;
        const bool in_tile = key_position >= start;
        const uint slot = sliding != 0 ? key_position % capacity : key_position;
        const size_t cache_base = (size_t)slot * (size_t)kv_width + (size_t)kv_head * 128;
        device const KV* key = k_cache + cache_base;
        if (in_tile) {
            const size_t tile_base = (size_t)(key_position - start) * (size_t)kv_width + (size_t)kv_head * 128;
            key = k_tile + tile_base;
        }
        float key_values[4];
        for (uint chunk = 0; chunk < 4; ++chunk) {
            key_values[chunk] = float(key[(uint)lane + chunk * 32]);
        }

        for (uint output_index = 0; output_index < 6; ++output_index) {
            const uint row_slot = output_index / 3;
            if (row_slot == 1 && !has_second_row) continue;
            const uint query_row = row_slot == 0 ? first_row : second_row;
            const uint position = row_slot == 0 ? position0 : position1;
            const uint first_key = row_slot == 0 ? first_key0 : first_key1;
            if (key_position < first_key || key_position > position) continue;

            const uint head = kv_head * 3 + (output_index % 3);
            const size_t query_base = (size_t)query_row * (size_t)n_head * 128 + (size_t)head * 128;
            const size_t relative_base = (size_t)query_row * (size_t)n_head * 16 + (size_t)head * 16;
            const uint distance = position - key_position;
            const float score = inkling2_resident_score_with_key(
                q + query_base, key_values, q_relative + relative_base, relative_bias,
                sink[(size_t)query_row * (size_t)n_head + head], 128, 16,
                distance, relative_extent, lane);
            if (lane == 0) {
                const size_t score_base = (size_t)output_index * (size_t)score_stride;
                cached_scores[score_base + key_position - first_key] = score;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint output_index = 0; output_index < 6; ++output_index) {
        const uint row_slot = output_index / 3;
        if (row_slot == 1 && !has_second_row) continue;
        const uint position = row_slot == 0 ? position0 : position1;
        const uint first_key = row_slot == 0 ? first_key0 : first_key1;
        const uint key_count = position - first_key + 1;
        const size_t score_base = (size_t)output_index * (size_t)score_stride;
        if (group == 0 && lane == 0) {
            float max_score = 0.0f; // The learned sink is a zero logit.
            for (uint key_index = 0; key_index < key_count; ++key_index) {
                max_score = max(max_score, cached_scores[score_base + key_index]);
            }
            cached_scores[score_base + score_slots] = max_score;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thread_index = (uint)group * 32 + (uint)lane;
    for (uint output_index = 0; output_index < 6; ++output_index) {
        const uint row_slot = output_index / 3;
        if (row_slot == 1 && !has_second_row) continue;
        const uint position = row_slot == 0 ? position0 : position1;
        const uint first_key = row_slot == 0 ? first_key0 : first_key1;
        const uint key_count = position - first_key + 1;
        const size_t score_base = (size_t)output_index * (size_t)score_stride;
        const float max_score = cached_scores[score_base + score_slots];
        for (uint key_index = thread_index; key_index < key_count; key_index += 128) {
            cached_scores[score_base + key_index] = exp(cached_scores[score_base + key_index] - max_score);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float contexts[6];
    float denominators[6];
    for (uint output_index = 0; output_index < 6; ++output_index) {
        contexts[output_index] = 0.0f;
        const uint row_slot = output_index / 3;
        if (row_slot == 1 && !has_second_row) {
            denominators[output_index] = 1.0f;
        } else {
            const size_t score_base = (size_t)output_index * (size_t)score_stride;
            denominators[output_index] = exp(-cached_scores[score_base + score_slots]);
        }
    }

    const uint channel = thread_index;
    for (uint key_index = 0; key_index < union_count; ++key_index) {
        const uint key_position = union_first + key_index;
        const bool in_tile = key_position >= start;
        const uint slot = sliding != 0 ? key_position % capacity : key_position;
        const uint kv_row = in_tile ? key_position - start : slot;
        const size_t value_base = (size_t)kv_row * (size_t)kv_width + (size_t)kv_head * 128;
        device const KV* value = (in_tile ? v_tile : v_cache) + value_base;
        const float value_channel = float(value[channel]);

        for (uint output_index = 0; output_index < 6; ++output_index) {
            const uint row_slot = output_index / 3;
            if (row_slot == 1 && !has_second_row) continue;
            const uint position = row_slot == 0 ? position0 : position1;
            const uint first_key = row_slot == 0 ? first_key0 : first_key1;
            if (key_position < first_key || key_position > position) continue;
            const size_t score_base = (size_t)output_index * (size_t)score_stride;
            const float weight = cached_scores[score_base + key_position - first_key];
            denominators[output_index] += weight;
            contexts[output_index] += weight * value_channel;
        }
    }

    for (uint output_index = 0; output_index < 6; ++output_index) {
        const uint row_slot = output_index / 3;
        if (row_slot == 1 && !has_second_row) continue;
        const uint query_row = row_slot == 0 ? first_row : second_row;
        const uint head = kv_head * 3 + (output_index % 3);
        const size_t output_base = (size_t)query_row * (size_t)n_head * 128 + (size_t)head * 128;
        const float gate_value = gate[output_base + channel];
        const float sigmoid = 1.0f / (1.0f + exp(-gate_value));
        output[output_base + channel] = (contexts[output_index] / denominators[output_index]) * sigmoid;
    }
}

typedef decltype(inkling2_resident_attention_prefill_shared_kv<float>) inkling2_resident_attention_prefill_shared_kv_f32_t;
template [[host_name("inkling2_resident_attention_prefill_shared_kv")]] kernel inkling2_resident_attention_prefill_shared_kv_f32_t inkling2_resident_attention_prefill_shared_kv<float>;
typedef decltype(inkling2_resident_attention_prefill_shared_kv<half>) inkling2_resident_attention_prefill_shared_kv_f16_t;
template [[host_name("inkling2_resident_attention_prefill_shared_kv_f16")]] kernel inkling2_resident_attention_prefill_shared_kv_f16_t inkling2_resident_attention_prefill_shared_kv<half>;

// Decode-only split-K attention. Each SIMD group owns a contiguous key range
// and writes one local softmax tuple (max, denominator, weighted V sum).
// A following kernel combines those tuples and contributes the learned sink
// exactly once as a zero logit.
template <typename KV>
kernel void inkling2_resident_attention_split(
    device const float* q               [[buffer(0)]],
    device const KV* k_tile             [[buffer(1)]],
    device const KV* v_tile             [[buffer(2)]],
    device const float* q_relative      [[buffer(3)]],
    device const float* gate            [[buffer(4)]],
    device const float* sink            [[buffer(5)]],
    device const float* relative_bias   [[buffer(6)]],
    device const KV* k_cache            [[buffer(7)]],
    device const KV* v_cache            [[buffer(8)]],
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
    constant uint& score_slots         [[buffer(23)]],
    threadgroup float* cached_scores   [[threadgroup(0)]],
    ushort lane [[thread_index_in_simdgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]])
{
    const uint partition = tgpig.x;
    const uint row = tgpig.y;
    const uint head = tgpig.z;
    if (partition >= partitions || row >= rows || head >= n_head || head_dim > 256) return;

    const uint position = start + query_row_offset + row;
    const uint kv_head = head / (n_head / n_head_kv);
    const size_t q_base = (size_t)row * (size_t)n_head * (size_t)head_dim + (size_t)head * (size_t)head_dim;
    const size_t relative_base = (size_t)row * (size_t)n_head * (size_t)relative_dim + (size_t)head * (size_t)relative_dim;
    uint first_key = 0;
    if (sliding != 0 && position + 1 > sliding_window) {
        first_key = position + 1 - sliding_window;
    }
    const uint key_count = position - first_key + 1;
    const uint partition_base = key_count / partitions;
    const uint partition_extra = key_count % partitions;
    const uint partition_begin = partition_base * partition + min(partition, partition_extra);
    const uint partition_end = partition_base * (partition + 1) + min(partition + 1, partition_extra);
    const size_t partial_base = (((size_t)row * (size_t)n_head + (size_t)head) * (size_t)partitions + (size_t)partition) * ((size_t)head_dim + 2);

    // One SIMD group owns the partition. Keep its scores for the second
    // pass; a larger partition recomputes them to bound scratch memory.
    const bool save_scores = partition_end - partition_begin <= score_slots;
    float max_score = -INFINITY;
    for (uint key_index = partition_begin; key_index < partition_end; ++key_index) {
        const uint key_position = first_key + key_index;
        const bool in_tile = key_position >= start;
        const uint slot = sliding != 0 ? key_position % capacity : key_position;
        const size_t cache_base = (size_t)slot * (size_t)kv_width + (size_t)kv_head * (size_t)head_dim;
        device const KV* key = k_cache + cache_base;
        if (in_tile) {
            const size_t tile_base = (size_t)(key_position - start) * (size_t)kv_width + (size_t)kv_head * (size_t)head_dim;
            key = k_tile + tile_base;
        }
        const uint distance = position - key_position;
        const float score = inkling2_resident_score(
            q + q_base, key, q_relative + relative_base, relative_bias,
            sink[(size_t)row * (size_t)n_head + head], head_dim, relative_dim,
            distance, relative_extent, lane);
        max_score = max(max_score, score);
        if (save_scores && lane == 0) cached_scores[key_index - partition_begin] = score;
    }
    if (save_scores) simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunks = (head_dim + 31) / 32;
    float context[8];
    for (uint chunk = 0; chunk < chunks; ++chunk) context[chunk] = 0.0f;
    float denominator = 0.0f;
    for (uint key_index = partition_begin; key_index < partition_end; ++key_index) {
        const uint key_position = first_key + key_index;
        const bool in_tile = key_position >= start;
        const uint slot = sliding != 0 ? key_position % capacity : key_position;
        const uint kv_row = in_tile ? key_position - start : slot;
        const size_t kv_base = (size_t)kv_row * kv_width + (size_t)kv_head * head_dim;
        device const KV* value = (in_tile ? v_tile : v_cache) + kv_base;
        float score;
        if (save_scores) {
            score = cached_scores[key_index - partition_begin];
        } else {
            device const KV* key = (in_tile ? k_tile : k_cache) + kv_base;
            const uint distance = position - key_position;
            score = inkling2_resident_score(
                q + q_base, key, q_relative + relative_base, relative_bias,
                sink[(size_t)row * (size_t)n_head + head], head_dim, relative_dim,
                distance, relative_extent, lane);
        }
        const float weight = exp(score - max_score);
        denominator += weight;
        for (uint chunk = 0; chunk < chunks; ++chunk) {
            const uint channel = (uint)lane + chunk * 32;
            if (channel < head_dim) {
                context[chunk] += weight * float(value[channel]);
            }
        }
    }

    if (lane == 0) {
        partials[partial_base] = max_score;
        partials[partial_base + 1] = denominator;
    }
    for (uint chunk = 0; chunk < chunks; ++chunk) {
        const uint channel = (uint)lane + chunk * 32;
        if (channel < head_dim) {
            partials[partial_base + 2 + channel] = context[chunk];
        }
    }
}

typedef decltype(inkling2_resident_attention_split<float>) inkling2_resident_attention_split_f32_t;
template [[host_name("inkling2_resident_attention_split")]] kernel inkling2_resident_attention_split_f32_t inkling2_resident_attention_split<float>;
typedef decltype(inkling2_resident_attention_split<half>) inkling2_resident_attention_split_f16_t;
template [[host_name("inkling2_resident_attention_split_f16")]] kernel inkling2_resident_attention_split_f16_t inkling2_resident_attention_split<half>;

struct Inkling2SplitKVSpan {
    uint end;
    uint row;
    bool from_tile;
    bool packed;
};

static inline Inkling2SplitKVSpan inkling2_split_kv_span(
    uint i, uint count, uint cache_end, uint first_end, uint first_slot, uint first_tile_row)
{
    if (i >= cache_end) return {count, first_tile_row + i - cache_end, true, false};
    if (i >= first_end) return {cache_end, i - first_end, false, false};
    return {first_end, first_slot + i, false, false};
}

static inline Inkling2SplitKVSpan inkling2_split_cold_p4_span(
    uint i, uint count, uint cache_end, uint cold_end, uint key_begin, uint first_tile_row, uint cold_rows)
{
    if (i >= cache_end) return {count, first_tile_row + i - cache_end, true, false};
    if (i >= cold_end) return {cache_end, key_begin + i - cold_rows, false, false};
    return {cold_end, key_begin + i, false, true};
}

// Mean and sigma occupy two words, followed by sixteen low-nibble-first words.
constant uint inkling2_cold_p4_words = 18;
constant uint inkling2_cold_p4_centroids[8] = {
    0x3da18fb8u, 0x3e747262u, 0x3ecf6ceau, 0x3f158a3au,
    0x3f491a06u, 0x3f8408fbu, 0x3fb45dcfu, 0x4007469au,
};

static inline float inkling2_cold_p4_component(
    device const uint* row, uint channel, float mean, float sigma)
{
    #pragma clang fp contract(off)
    const uint code = (row[2 + channel / 8] >> (4 * (channel % 8))) & 15u;
    const uint magnitude = inkling2_cold_p4_centroids[code < 8 ? code : 15 - code];
    const float centroid = as_type<float>(magnitude | (code >= 8 ? 0x80000000u : 0u));
    const uint bits = as_type<uint>(mean + sigma * centroid);
    const uint exponent = (bits >> 23) & 255u;
    // Match Float16Bits.truncate_f32 followed by an exact half-to-float load.
    if (exponent <= 112) return as_type<float>(bits & 0x80000000u);
    if (exponent >= 143) return as_type<float>((bits & 0x80000000u) | 0x7f800000u);
    return as_type<float>(bits & 0xffffe000u);
}

enum class Inkling2ColdKV {
    None,
    PackedHalf,
    PackedAffine,
    ReconstructedF32,
};

constant uint inkling2_cold_p4_signed_centroids[16] = {
    0x3da18fb8u, 0x3e747262u, 0x3ecf6ceau, 0x3f158a3au,
    0x3f491a06u, 0x3f8408fbu, 0x3fb45dcfu, 0x4007469au,
    0xc007469au, 0xbfb45dcfu, 0xbf8408fbu, 0xbf491a06u,
    0xbf158a3au, 0xbecf6ceau, 0xbe747262u, 0xbda18fb8u,
};

static inline float inkling2_cold_p4_centroid(device const uint* row, uint channel)
{
    const uint code = (row[2 + channel / 8] >> (4 * (channel % 8))) & 15u;
    return as_type<float>(inkling2_cold_p4_signed_centroids[code]);
}

// A converted tile occupies the same 2304 words as sixteen v1 rows. The
// uint4 components are the four 32-channel groups for one plane.
static inline uint4 inkling2_p4_plane(
    device const uint* keys, uint row, uint kv_head, uint plane)
{
    const uint tile_base = (row / 16u) * 2304u;
    const uint row_in_tile = row % 16u;
    const uint offset = tile_base + plane * 512u + kv_head * 64u + row_in_tile * 4u;
    return *reinterpret_cast<device const uint4*>(keys + offset);
}

// Return the signed QBit centroid lanes for a key row. Complete 16-row tiles
// use the in-place bitplanes; the final 0..15 rows keep the original v1 nibble
// encoding. `affine` is always {mean, sigma}, in the same raw Float32 bits.
static inline float4 inkling2_p4_bitplane_key(
    device const uint* keys,
    uint row,
    uint kv_head,
    uint cold_rows,
    uint lane,
    thread float2& affine)
{
    if (row >= cold_rows) {
        affine = float2(0.0f);
        return float4(0.0f);
    }

    const uint complete_rows = (cold_rows / 16u) * 16u;
    if (row >= complete_rows) {
        const device uint* packed = keys + (size_t)row * 8u * inkling2_cold_p4_words +
                                    (size_t)kv_head * inkling2_cold_p4_words;
        affine = float2(as_type<float>(packed[0]), as_type<float>(packed[1]));
        return float4(
            inkling2_cold_p4_centroid(packed, lane),
            inkling2_cold_p4_centroid(packed, lane + 32u),
            inkling2_cold_p4_centroid(packed, lane + 64u),
            inkling2_cold_p4_centroid(packed, lane + 96u));
    }

    const uint tile_base = (row / 16u) * 2304u;
    const uint row_in_tile = row % 16u;
    const uint affine_offset = tile_base + 2048u + (kv_head * 16u + row_in_tile) * 2u;
    affine = float2(as_type<float>(keys[affine_offset]), as_type<float>(keys[affine_offset + 1u]));

    const uint4 plane0 = inkling2_p4_plane(keys, row, kv_head, 0u);
    const uint4 plane1 = inkling2_p4_plane(keys, row, kv_head, 1u);
    const uint4 plane2 = inkling2_p4_plane(keys, row, kv_head, 2u);
    const uint4 plane3 = inkling2_p4_plane(keys, row, kv_head, 3u);
    const uint4 codes = ((plane0 >> lane) & 1u) |
                        (((plane1 >> lane) & 1u) << 1u) |
                        (((plane2 >> lane) & 1u) << 2u) |
                        (((plane3 >> lane) & 1u) << 3u);
    return float4(
        as_type<float>(inkling2_cold_p4_signed_centroids[codes.x]),
        as_type<float>(inkling2_cold_p4_signed_centroids[codes.y]),
        as_type<float>(inkling2_cold_p4_signed_centroids[codes.z]),
        as_type<float>(inkling2_cold_p4_signed_centroids[codes.w]));
}

static inline float inkling2_split_qk_partial(float4 query, float4 key)
{
    // Keep inkling2_resident_score's lane order.
    float qk_partial = 0.f;
    qk_partial += query[0] * key[0];
    qk_partial += query[1] * key[1];
    qk_partial += query[2] * key[2];
    qk_partial += query[3] * key[3];
    return qk_partial;
}

static inline void inkling2_store_split_score(
    float qk, float relative_query, device const float* relative_bias, uint distance,
    uint relative_extent, float sink, uint index, ushort lane,
    threadgroup float* cached_scores, thread float& local_max)
{
    const uint relative_channels = 16;
    float score = qk * rsqrt(128.f);
    if (distance < relative_extent) {
        float relative_partial = 0.f;
        if (lane < relative_channels) {
            relative_partial += relative_query * relative_bias[(size_t)distance * relative_channels + lane];
        }
        score += simd_sum(relative_partial);
    }
    if (lane == 0) {
        const float stored_score = score - sink;
        cached_scores[index] = stored_score;
        local_max = max(local_max, stored_score);
    }
}

// Split-K specialization for 128 value channels and 16 relative channels.
// The host guarantees all scores fit in threadgroup memory. The partition
// boundaries and FP32 reductions of the ordinary layouts match the
// single-SIMD split path.
template <typename KV, uint ScoreGroups, Inkling2ColdKV Cold = Inkling2ColdKV::None>
kernel void inkling2_resident_attention_split_parallel(
    device const float* q               [[buffer(0)]],
    device const KV* k_tile             [[buffer(1)]],
    device const KV* v_tile             [[buffer(2)]],
    device const float* q_relative      [[buffer(3)]],
    device const float* gate            [[buffer(4)]],
    device const float* sink            [[buffer(5)]],
    device const float* relative_bias   [[buffer(6)]],
    device const KV* k_cache            [[buffer(7)]],
    device const KV* v_cache            [[buffer(8)]],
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
    threadgroup float* cached_scores   [[threadgroup(0)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort group [[simdgroup_index_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]])
{
    const uint partition = tgpig.x;
    const uint row = tgpig.y;
    const uint head = tgpig.z;
    if (partition >= partitions || row >= rows || head >= n_head) return;

    const uint groups = ScoreGroups;
    const uint channels = 128;
    const uint rel_channels = 16;
    const bool has_cold = Cold != Inkling2ColdKV::None;
    const uint position = start + query_row_offset + row;
    const uint kv_head = head / (n_head / n_head_kv);
    const size_t query_head = (size_t)row * n_head + head;
    const uint first_key = sliding != 0 && position + 1 > sliding_window
        ? position + 1 - sliding_window : 0;
    const uint key_count = position - first_key + 1;
    const uint partition_base = key_count / partitions;
    const uint partition_extra = key_count % partitions;
    const uint partition_begin = partition_base * partition + min(partition, partition_extra);
    const uint partition_end = partition_base * (partition + 1) + min(partition + 1, partition_extra);
    const uint key_begin = first_key + partition_begin;
    const uint count = partition_end - partition_begin;
    device const float* query = q + query_head * channels;
    device const float* query_relative = q_relative + query_head * rel_channels;
    const float head_sink = sink[query_head];
    // Reuse the query components across this SIMD group's keys.
    const float4 query_lane = {query[lane], query[lane + 32], query[lane + 64], query[lane + 96]};
    const float query_sum = Cold == Inkling2ColdKV::PackedAffine
        ? simd_sum((query_lane[0] + query_lane[1]) + (query_lane[2] + query_lane[3])) : 0.f;
    const float relative_lane = lane < rel_channels ? query_relative[lane] : 0.f;
    const size_t head_offset = (size_t)kv_head * channels;
    const size_t key_stride = (size_t)kv_width * groups;

    // Each live sliding window fits in the physical ring, so the cached
    // prefix has at most two spans. The uncommitted tile follows both.
    const uint cache_end = min(count, start - min(start, key_begin));
    const uint first_slot = sliding != 0 && key_begin >= capacity ? key_begin % capacity : key_begin;
    const uint first_end = sliding != 0 ? min(cache_end, capacity - first_slot) : cache_end;
    const uint first_tile_row = max(start, key_begin) - start;
    // Cold variants bind the cold row count in the capacity slot.
    const uint cold_end = has_cold ? min(cache_end, capacity - min(capacity, key_begin)) : 0;
    const size_t packed_stride = (size_t)n_head_kv * inkling2_cold_p4_words;
    const size_t cold_row_bytes = Cold == Inkling2ColdKV::ReconstructedF32
        ? (size_t)kv_width * sizeof(float) : packed_stride * sizeof(uint);
    const size_t hot_offset = has_cold ? capacity * cold_row_bytes / sizeof(KV) : 0;

    threadgroup float group_maxima[groups];
    float local_max = -INFINITY;
    // Keep the group's original stride across span boundaries.
    for (uint i = group; i < count;) {
        const auto span = has_cold
            ? inkling2_split_cold_p4_span(i, count, cache_end, cold_end, key_begin, first_tile_row, capacity)
            : inkling2_split_kv_span(i, count, cache_end, first_end, first_slot, first_tile_row);
        if (Cold == Inkling2ColdKV::PackedAffine && span.packed) {
            const size_t packed_head_offset = (size_t)kv_head * inkling2_cold_p4_words;
            device const uint* key = reinterpret_cast<device const uint*>(k_cache) +
                span.row * packed_stride + packed_head_offset;
            #pragma clang loop unroll_count(2)
            for (; i < span.end; i += groups, key += packed_stride * groups) {
                const float4 centroids = {
                    inkling2_cold_p4_centroid(key, lane),
                    inkling2_cold_p4_centroid(key, lane + 32),
                    inkling2_cold_p4_centroid(key, lane + 64),
                    inkling2_cold_p4_centroid(key, lane + 96),
                };
                const float dot = simd_sum(inkling2_split_qk_partial(query_lane, centroids));
                const float qk = fma(as_type<float>(key[1]), dot, as_type<float>(key[0]) * query_sum);
                inkling2_store_split_score(qk, relative_lane, relative_bias,
                    position - (key_begin + i), relative_extent, head_sink, i, lane, cached_scores, local_max);
            }
            continue;
        }
        if (Cold == Inkling2ColdKV::ReconstructedF32 && span.packed) {
            device const float* key = reinterpret_cast<device const float*>(k_cache) +
                (size_t)span.row * kv_width + head_offset + lane;
            #pragma clang loop unroll_count(2)
            for (; i < span.end; i += groups, key += key_stride) {
                const float4 key_lane = {key[0], key[32], key[64], key[96]};
                const float qk = simd_sum(inkling2_split_qk_partial(query_lane, key_lane));
                inkling2_store_split_score(qk, relative_lane, relative_bias,
                    position - (key_begin + i), relative_extent, head_sink, i, lane, cached_scores, local_max);
            }
            continue;
        }
        const bool packed = Cold == Inkling2ColdKV::PackedHalf && span.packed;
        device const KV* keys = span.from_tile ? k_tile : k_cache + hot_offset;
        size_t offset = packed ? span.row * packed_stride + kv_head * inkling2_cold_p4_words
                               : (size_t)span.row * kv_width + head_offset;
        const size_t stride = packed ? packed_stride * groups : key_stride;
        #pragma clang loop unroll_count(2)
        for (; i < span.end; i += groups, offset += stride) {
            float4 key_lane;
            if (packed) {
                device const uint* key = reinterpret_cast<device const uint*>(k_cache) + offset;
                const float mean = as_type<float>(key[0]);
                const float sigma = as_type<float>(key[1]);
                key_lane = {
                    inkling2_cold_p4_component(key, lane, mean, sigma),
                    inkling2_cold_p4_component(key, lane + 32, mean, sigma),
                    inkling2_cold_p4_component(key, lane + 64, mean, sigma),
                    inkling2_cold_p4_component(key, lane + 96, mean, sigma),
                };
            } else {
                device const KV* key = keys + offset + lane;
                key_lane = {float(key[0]), float(key[32]), float(key[64]), float(key[96])};
            }
            const float qk = simd_sum(inkling2_split_qk_partial(query_lane, key_lane));
            inkling2_store_split_score(qk, relative_lane, relative_bias,
                position - (key_begin + i), relative_extent, head_sink, i, lane, cached_scores, local_max);
        }
    }

    // Each SIMD group publishes its maximum alongside its cached scores.
    if (lane == 0) group_maxima[group] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float max_score = max(max(group_maxima[0], group_maxima[1]),
                          max(group_maxima[2], group_maxima[3]));
    if (ScoreGroups == 8) {
        const float high_max = max(max(group_maxima[4], group_maxima[5]),
                                   max(group_maxima[6], group_maxima[7]));
        max_score = max(max_score, high_max);
    }
    const uint channel = group * 32 + lane;
    for (uint i = channel; i < count; i += groups * 32) {
        cached_scores[i] = exp(cached_scores[i] - max_score);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (channel >= channels) return;

    // One lane per output channel, still accumulating in ascending key order.
    float context = 0.0f;
    float denominator = 0.0f;
    float mean_context = 0.0f;
    for (uint i = 0; i < count;) {
        const auto span = has_cold
            ? inkling2_split_cold_p4_span(i, count, cache_end, cold_end, key_begin, first_tile_row, capacity)
            : inkling2_split_kv_span(i, count, cache_end, first_end, first_slot, first_tile_row);
        if (Cold == Inkling2ColdKV::PackedAffine && span.packed) {
            device const uint* value = reinterpret_cast<device const uint*>(v_cache) +
                span.row * packed_stride + (size_t)kv_head * inkling2_cold_p4_words;
            #pragma clang loop unroll_count(4)
            for (; i < span.end; ++i, value += packed_stride) {
                const float weight = cached_scores[i];
                if (group == 0) denominator += weight;
                mean_context = fma(weight, as_type<float>(value[0]), mean_context);
                const float weighted_sigma = weight * as_type<float>(value[1]);
                context = fma(weighted_sigma, inkling2_cold_p4_centroid(value, channel), context);
            }
            continue;
        }
        if (Cold == Inkling2ColdKV::ReconstructedF32 && span.packed) {
            device const float* value = reinterpret_cast<device const float*>(v_cache) +
                (size_t)span.row * kv_width + head_offset + channel;
            #pragma clang loop unroll_count(8)
            for (; i < span.end; ++i, value += kv_width) {
                const float weight = cached_scores[i];
                if (group == 0) denominator += weight;
                context += weight * *value;
            }
            continue;
        }
        const bool packed = Cold == Inkling2ColdKV::PackedHalf && span.packed;
        device const KV* values = span.from_tile ? v_tile : v_cache + hot_offset;
        size_t offset = packed ? span.row * packed_stride + kv_head * inkling2_cold_p4_words
                               : (size_t)span.row * kv_width + head_offset + channel;
        const size_t stride = packed ? packed_stride : kv_width;
        #pragma clang loop unroll_count(8)
        for (; i < span.end; ++i, offset += stride) {
            const float weight = cached_scores[i];
            if (group == 0) denominator += weight;
            float value;
            if (packed) {
                device const uint* packed_value = reinterpret_cast<device const uint*>(v_cache) + offset;
                value = inkling2_cold_p4_component(packed_value, channel,
                    as_type<float>(packed_value[0]), as_type<float>(packed_value[1]));
            } else {
                value = float(values[offset]);
            }
            context += weight * value;
        }
    }
    const size_t partial_base = (query_head * partitions + partition) * (channels + 2);
    if (channel == 0) {
        partials[partial_base] = max_score;
        partials[partial_base + 1] = denominator;
    }
    if (Cold == Inkling2ColdKV::PackedAffine) context += mean_context;
    partials[partial_base + 2 + channel] = context;
}

typedef decltype(inkling2_resident_attention_split_parallel<float, 4>) inkling2_attention_split_parallel_f32_qk4_t;
template [[host_name("inkling2_resident_attention_split_parallel")]] kernel inkling2_attention_split_parallel_f32_qk4_t inkling2_resident_attention_split_parallel<float, 4>;
typedef decltype(inkling2_resident_attention_split_parallel<float, 8>) inkling2_attention_split_parallel_f32_qk8_t;
template [[host_name("inkling2_resident_attention_split_qk8")]] kernel inkling2_attention_split_parallel_f32_qk8_t inkling2_resident_attention_split_parallel<float, 8>;
typedef decltype(inkling2_resident_attention_split_parallel<half, 4>) inkling2_attention_split_parallel_f16_qk4_t;
template [[host_name("inkling2_resident_attention_split_parallel_f16")]] kernel inkling2_attention_split_parallel_f16_qk4_t inkling2_resident_attention_split_parallel<half, 4>;
typedef decltype(inkling2_resident_attention_split_parallel<half, 8>) inkling2_attention_split_parallel_f16_qk8_t;
template [[host_name("inkling2_resident_attention_split_qk8_f16")]] kernel inkling2_attention_split_parallel_f16_qk8_t inkling2_resident_attention_split_parallel<half, 8>;
typedef decltype(inkling2_resident_attention_split_parallel<half, 4, Inkling2ColdKV::PackedHalf>) inkling2_attention_split_parallel_cold_p4_qk4_t;
template [[host_name("inkling2_resident_attention_split_parallel_cold_p4")]] kernel inkling2_attention_split_parallel_cold_p4_qk4_t inkling2_resident_attention_split_parallel<half, 4, Inkling2ColdKV::PackedHalf>;
typedef decltype(inkling2_resident_attention_split_parallel<half, 8, Inkling2ColdKV::PackedHalf>) inkling2_attention_split_parallel_cold_p4_qk8_t;
template [[host_name("inkling2_resident_attention_split_qk8_cold_p4")]] kernel inkling2_attention_split_parallel_cold_p4_qk8_t inkling2_resident_attention_split_parallel<half, 8, Inkling2ColdKV::PackedHalf>;
typedef decltype(inkling2_resident_attention_split_parallel<half, 4, Inkling2ColdKV::PackedAffine>) inkling2_attention_split_parallel_cold_p4_affine_qk4_t;
template [[host_name("inkling2_resident_attention_split_parallel_cold_p4_affine")]] kernel inkling2_attention_split_parallel_cold_p4_affine_qk4_t inkling2_resident_attention_split_parallel<half, 4, Inkling2ColdKV::PackedAffine>;
typedef decltype(inkling2_resident_attention_split_parallel<half, 8, Inkling2ColdKV::PackedAffine>) inkling2_attention_split_parallel_cold_p4_affine_qk8_t;
template [[host_name("inkling2_resident_attention_split_qk8_cold_p4_affine")]] kernel inkling2_attention_split_parallel_cold_p4_affine_qk8_t inkling2_resident_attention_split_parallel<half, 8, Inkling2ColdKV::PackedAffine>;
typedef decltype(inkling2_resident_attention_split_parallel<half, 4, Inkling2ColdKV::ReconstructedF32>) inkling2_attention_split_parallel_cold_f32_qk4_t;
template [[host_name("inkling2_resident_attention_split_parallel_cold_f32")]] kernel inkling2_attention_split_parallel_cold_f32_qk4_t inkling2_resident_attention_split_parallel<half, 4, Inkling2ColdKV::ReconstructedF32>;
typedef decltype(inkling2_resident_attention_split_parallel<half, 8, Inkling2ColdKV::ReconstructedF32>) inkling2_attention_split_parallel_cold_f32_qk8_t;
template [[host_name("inkling2_resident_attention_split_qk8_cold_f32")]] kernel inkling2_attention_split_parallel_cold_f32_qk8_t inkling2_resident_attention_split_parallel<half, 8, Inkling2ColdKV::ReconstructedF32>;

// Merge local softmax tuples. The sink contributes one zero logit globally,
// then the resulting context is gated exactly as in the regular kernel.
kernel void inkling2_resident_attention_combine(
    device const float* partials        [[buffer(0)]],
    device const float* gate            [[buffer(1)]],
    device       float* output          [[buffer(2)]],
    constant uint& rows                 [[buffer(3)]],
    constant uint& n_head               [[buffer(4)]],
    constant uint& head_dim             [[buffer(5)]],
    constant uint& partitions           [[buffer(6)]],
    ushort lane [[thread_index_in_simdgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]])
{
    const uint row = tgpig.y;
    const uint head = tgpig.z;
    if (row >= rows || head >= n_head || head_dim > 256) return;

    const size_t head_base = (size_t)row * (size_t)n_head * (size_t)head_dim + (size_t)head * (size_t)head_dim;
    const size_t partial_head_base = ((size_t)row * (size_t)n_head + (size_t)head) * (size_t)partitions * ((size_t)head_dim + 2);
    float max_score = 0.0f; // The global zero-logit sink is the initial max.
    for (uint partition = 0; partition < partitions; ++partition) {
        const size_t base = partial_head_base + (size_t)partition * ((size_t)head_dim + 2);
        max_score = max(max_score, partials[base]);
    }

    float denominator = exp(-max_score);
    for (uint partition = 0; partition < partitions; ++partition) {
        const size_t base = partial_head_base + (size_t)partition * ((size_t)head_dim + 2);
        denominator += partials[base + 1] * exp(partials[base] - max_score);
    }

    for (uint dim = (uint)lane; dim < head_dim; dim += 32) {
        float context = 0.0f;
        for (uint partition = 0; partition < partitions; ++partition) {
            const size_t base = partial_head_base + (size_t)partition * ((size_t)head_dim + 2);
            context += partials[base + 2 + dim] * exp(partials[base] - max_score);
        }
        const float gate_value = gate[head_base + dim];
        const float sigmoid = 1.0f / (1.0f + exp(-gate_value));
        output[head_base + dim] = (context / denominator) * sigmoid;
    }
}

// Persist the post-convolution K/V tile after all queries have consumed its
// transient rows. For oversized sliding batches, only the last ring's rows are
// copied, so each destination slot has one writer.
template <typename KV>
kernel void inkling2_resident_cache_commit(
    device const KV* k_tile          [[buffer(0)]],
    device const KV* v_tile          [[buffer(1)]],
    device KV* k_cache               [[buffer(2)]],
    device KV* v_cache               [[buffer(3)]],
    constant uint& start             [[buffer(4)]],
    constant uint& rows              [[buffer(5)]],
    constant uint& capacity          [[buffer(6)]],
    constant uint& kv_width          [[buffer(7)]],
    constant uint& sliding           [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    const uint end_position = start + rows - 1;
    const uint write_rows = sliding != 0 ? min(rows, capacity) : rows;
    const uint write_start = sliding != 0 ? end_position + 1 - write_rows : start;
    const uint count = write_rows * kv_width;
    if (tid >= count) return;

    const uint row = tid / kv_width;
    const uint channel = tid - row * kv_width;
    const uint position = write_start + row;
    const uint slot = sliding != 0 ? position % capacity : position;
    const size_t source = (size_t)(position - start) * (size_t)kv_width + channel;
    const size_t destination = (size_t)slot * (size_t)kv_width + channel;
    k_cache[destination] = k_tile[source];
    v_cache[destination] = v_tile[source];
}

typedef decltype(inkling2_resident_cache_commit<float>) inkling2_resident_cache_commit_f32_t;
template [[host_name("inkling2_resident_cache_commit")]] kernel inkling2_resident_cache_commit_f32_t inkling2_resident_cache_commit<float>;
typedef decltype(inkling2_resident_cache_commit<half>) inkling2_resident_cache_commit_f16_t;
template [[host_name("inkling2_resident_cache_commit_f16")]] kernel inkling2_resident_cache_commit_f16_t inkling2_resident_cache_commit<half>;

template <typename KV>
kernel void inkling2_resident_cache_copy(
    device const KV* old_k          [[buffer(0)]],
    device const KV* old_v          [[buffer(1)]],
    device KV* new_k                [[buffer(2)]],
    device KV* new_v                [[buffer(3)]],
    constant uint& first_element   [[buffer(4)]],
    constant uint& element_count   [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= element_count) return;
    const uint element = first_element + tid;
    new_k[element] = old_k[element];
    new_v[element] = old_v[element];
}

typedef decltype(inkling2_resident_cache_copy<float>) inkling2_resident_cache_copy_f32_t;
template [[host_name("inkling2_resident_cache_copy")]] kernel inkling2_resident_cache_copy_f32_t inkling2_resident_cache_copy<float>;
typedef decltype(inkling2_resident_cache_copy<half>) inkling2_resident_cache_copy_f16_t;
template [[host_name("inkling2_resident_cache_copy_f16")]] kernel inkling2_resident_cache_copy_f16_t inkling2_resident_cache_copy<half>;
static inline void inkling2_store_gqa3_split_score(
    float3 qk, float3 relative_query, device const float* relative_bias, uint distance,
    uint relative_extent, float3 sink, uint index, uint count, ushort lane,
    threadgroup float* cached_scores, thread float3& local_max)
{
    float3 score = qk * rsqrt(128.f);
    if (distance < relative_extent) {
        const float bias = lane < 16 ? relative_bias[(size_t)distance * 16 + lane] : 0.f;
        const float3 relative_partial = relative_query * bias;
        score += float3(simd_sum(relative_partial[0]), simd_sum(relative_partial[1]),
                        simd_sum(relative_partial[2]));
    }
    if (lane == 0) {
        score -= sink;
        cached_scores[index] = score[0];
        cached_scores[count + index] = score[1];
        cached_scores[2 * count + index] = score[2];
        local_max = max(local_max, score);
    }
}

// One threadgroup shares a KV head across three query heads. Each output
// channel consumes its entire PV span in ascending key order.
template <bool Bitplane>
kernel void inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit(
    device const float* q               [[buffer(0)]],
    device const half* k_tile            [[buffer(1)]],
    device const half* v_tile            [[buffer(2)]],
    device const float* q_relative      [[buffer(3)]],
    device const float* gate            [[buffer(4)]],
    device const float* sink            [[buffer(5)]],
    device const float* relative_bias   [[buffer(6)]],
    device const half* k_cache           [[buffer(7)]],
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
    threadgroup float* cached_scores    [[threadgroup(0)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort group [[simdgroup_index_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]])
{
    const uint partition = tgpig.x;
    const uint row = tgpig.y;
    const uint kv_head = tgpig.z;
    if (partition >= partitions || row >= rows || kv_head >= n_head_kv || n_head != 3 * n_head_kv ||
        sliding != 0 || head_dim != 128 || relative_dim != 16) return;

    const uint groups = 8;
    const uint channels = 128;
    const uint position = start + query_row_offset + row;
    const uint key_count = position + 1;
    const uint partition_base = key_count / partitions;
    const uint partition_extra = key_count % partitions;
    const uint key_begin = partition_base * partition + min(partition, partition_extra);
    const uint count = partition_base + (partition < partition_extra ? 1 : 0);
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
    const size_t hot_offset = (size_t)capacity * packed_stride * sizeof(uint) / sizeof(half);
    const size_t head_offset = (size_t)kv_head * channels;
    const size_t key_stride = (size_t)kv_width * groups;

    threadgroup float3 group_maxima[groups];
    float3 local_max = float3(-INFINITY);
    for (uint i = group; i < count;) {
        const auto span = inkling2_split_cold_p4_span(i, count, cache_end, cold_end, key_begin, first_tile_row, capacity);
        if (span.packed) {
            const uint span_begin = i;
            device const uint* key = reinterpret_cast<device const uint*>(k_cache) +
                (size_t)span.row * packed_stride + packed_head;
            #pragma clang loop unroll_count(2)
            for (; i < span.end; i += groups, key += packed_stride * groups) {
                float2 affine = float2(0.0f);
                float4 centroids;
                if (Bitplane) {
                    centroids = inkling2_p4_bitplane_key(
                        reinterpret_cast<device const uint*>(k_cache), span.row + (i - span_begin), kv_head,
                        capacity, lane, affine);
                } else {
                    affine = float2(as_type<float>(key[0]), as_type<float>(key[1]));
                    centroids = {
                        inkling2_cold_p4_centroid(key, lane),
                        inkling2_cold_p4_centroid(key, lane + 32),
                        inkling2_cold_p4_centroid(key, lane + 64),
                        inkling2_cold_p4_centroid(key, lane + 96),
                    };
                }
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
        device const half* key = (span.from_tile ? k_tile : k_cache + hot_offset) +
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

typedef decltype(inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit<false>)
    inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit_t;
template [[host_name("inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit")]]
    kernel inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit_t
    inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit<false>;

typedef decltype(inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit<true>)
    inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit_bitplane_t;
template [[host_name("inkling2_resident_attention_split_qk8_cold_p4_bitplane")]]
    kernel inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit_bitplane_t
    inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit<true>;

// The long, non-sliding scalar path has one uncommitted key following the
// cache. Keep the original split-K spans and share each K/V load across GQA.
kernel void inkling2_resident_attention_long_gqa3_scores(
    device const float* q [[buffer(0)]],
    device const half* k_tile [[buffer(1)]],
    device const float* q_relative [[buffer(3)]],
    device const float* sink [[buffer(5)]],
    device const float* relative_bias [[buffer(6)]],
    device const half* k_cache [[buffer(7)]],
    device packed_float3* scores [[buffer(9)]],
    constant uint& start [[buffer(10)]],
    constant uint& kv_width [[buffer(13)]],
    constant uint& relative_extent [[buffer(18)]],
    constant uint& partitions [[buffer(21)]],
    constant uint& score_stride [[buffer(23)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort group [[simdgroup_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]])
{
    const uint partition = tile.x;
    const uint kv_head = tile.y;
    const uint base = (start + 1) / partitions;
    const uint extra = (start + 1) % partitions;
    const uint key_begin = base * partition + min(partition, extra);
    const uint count = base + uint(partition < extra);
    const uint cache_count = min(count, start - min(start, key_begin));
    const uint query_head = 3 * kv_head;
    const uint head_offset = kv_head * 128;
    device packed_float3* weights = scores + (size_t(kv_head) * partitions + partition) * score_stride;
    device const float* query = q + query_head * 128 + lane;
    const float4 q0 = {query[0], query[32], query[64], query[96]};
    query += 128;
    const float4 q1 = {query[0], query[32], query[64], query[96]};
    query += 128;
    const float4 q2 = {query[0], query[32], query[64], query[96]};
    device const float* relative = q_relative + query_head * 16;
    const float3 relative_lane = lane < 16
        ? float3(relative[lane], relative[16 + lane], relative[32 + lane]) : float3(0.f);
    const float3 head_sink = {sink[query_head], sink[query_head + 1], sink[query_head + 2]};
    float3 local_max = float3(-INFINITY);
    const uint groups = 8;
    uint i = group;
    size_t key_offset = size_t(key_begin + i) * kv_width + head_offset + lane;
    #pragma clang loop unroll_count(2)
    for (; i < cache_count; i += groups, key_offset += size_t(groups) * kv_width) {
        device const half* key = k_cache + key_offset;
        const float4 k = {float(key[0]), float(key[32]), float(key[64]), float(key[96])};
        const float3 qk = {simd_sum(inkling2_split_qk_partial(q0, k)),
                          simd_sum(inkling2_split_qk_partial(q1, k)),
                          simd_sum(inkling2_split_qk_partial(q2, k))};
        const uint distance = start - key_begin - i;
        float3 score = qk * rsqrt(128.f);
        if (distance < relative_extent) {
            const float bias = lane < 16 ? relative_bias[size_t(distance) * 16 + lane] : 0.f;
            const float3 partial = relative_lane * bias;
            score += float3(simd_sum(partial[0]), simd_sum(partial[1]), simd_sum(partial[2]));
        }
        if (lane == 0) {
            score -= head_sink;
            weights[i] = packed_float3(score);
            local_max = max(local_max, score);
        }
    }
    if (i < count) {
        device const half* key = k_tile + head_offset + lane;
        const float4 k = {float(key[0]), float(key[32]), float(key[64]), float(key[96])};
        const float3 qk = {simd_sum(inkling2_split_qk_partial(q0, k)),
                          simd_sum(inkling2_split_qk_partial(q1, k)),
                          simd_sum(inkling2_split_qk_partial(q2, k))};
        float3 score = qk * rsqrt(128.f);
        if (relative_extent != 0) {
            const float bias = lane < 16 ? relative_bias[lane] : 0.f;
            const float3 partial = relative_lane * bias;
            score += float3(simd_sum(partial[0]), simd_sum(partial[1]), simd_sum(partial[2]));
        }
        if (lane == 0) {
            score -= head_sink;
            weights[i] = packed_float3(score);
            local_max = max(local_max, score);
        }
    }
    threadgroup float3 maxima[groups];
    if (lane == 0) maxima[group] = local_max;
    // All SIMD groups normalize from the same scores and maxima.
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    const float3 lo = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    const float3 hi = max(max(maxima[4], maxima[5]), max(maxima[6], maxima[7]));
    const float3 maximum = max(lo, hi);
    const uint index = group * 32 + lane;
    for (uint slot = index; slot < count; slot += groups * 32) {
        weights[slot] = packed_float3(exp(float3(weights[slot]) - maximum));
    }
    if (index == 0) weights[score_stride - 1] = packed_float3(maximum);
}

kernel void inkling2_resident_attention_long_gqa3_values(
    device const half* v_tile [[buffer(2)]],
    device const half* v_cache [[buffer(8)]],
    device float* partials [[buffer(9)]],
    constant uint& start [[buffer(10)]],
    constant uint& kv_width [[buffer(13)]],
    constant uint& partitions [[buffer(21)]],
    constant uint& score_stride [[buffer(23)]],
    device const packed_float3* scores [[buffer(24)]],
    ushort channel [[thread_index_in_threadgroup]],
    uint2 tile [[threadgroup_position_in_grid]])
{
    const uint partition = tile.x;
    const uint kv_head = tile.y;
    const uint base = (start + 1) / partitions;
    const uint extra = (start + 1) % partitions;
    const uint key_begin = base * partition + min(partition, extra);
    const uint count = base + uint(partition < extra);
    const uint cache_count = min(count, start - min(start, key_begin));
    const uint head_offset = kv_head * 128;
    device const packed_float3* weights = scores + (size_t(kv_head) * partitions + partition) * score_stride;
    device const half* value = v_cache + size_t(key_begin) * kv_width + head_offset + channel;
    float3 context = float3(0.f);
    float3 denominator = float3(0.f);
    #pragma clang loop unroll_count(8)
    for (uint i = 0; i < cache_count; ++i, value += kv_width) {
        const float3 weight = float3(weights[i]);
        if (channel < 32) denominator += weight;
        context += weight * float(*value);
    }
    if (cache_count < count) {
        const float3 weight = float3(weights[cache_count]);
        if (channel < 32) denominator += weight;
        context += weight * float(v_tile[head_offset + channel]);
    }
    const float3 maximum = float3(weights[score_stride - 1]);
    for (uint head = 0; head < 3; ++head) {
        const size_t partial_base = (size_t(3 * kv_head + head) * partitions + partition) * 130;
        if (channel == 0) {
            partials[partial_base] = maximum[head];
            partials[partial_base + 1] = denominator[head];
        }
        partials[partial_base + 2 + channel] = context[head];
    }
}
