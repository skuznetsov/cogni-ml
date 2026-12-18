#include <metal_stdlib>
using namespace metal;

constant uint QI21_MAX_SIMDGROUPS = 32;
constant uint QI21_ATTENTION_TILE_KEYS = 8;
constant uint QI21_ATTENTION_TILE_DIM = 128;

static inline float qi21_bf16_to_f32(ushort value) {
    return as_type<float>(((uint)value) << 16);
}

// Round finite F32 values to BF16 using round-to-nearest-even, then widen
// back to F32 for the existing F32-backed attention buffers. Preserve NaN
// and infinities so invalid staged distributions remain visibly non-finite.
static inline float qi21_round_f32_to_bf16(float value) {
    if (!isfinite(value)) return value;
    uint bits = as_type<uint>(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}

// One simdgroup owns one output channel and reuses each Q8_0 weight block
// across eight adjacent input rows. The output remains row-major [batch, out].
struct qi21_q8_0_block {
    half scale;
    char values[32];
};

kernel void qi21_q8_0_batch_matmul(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint output_row = group.x * 4 + simdgroup;
    const uint first_batch = group.y * 8;
    if (output_row >= out_dim || first_batch >= batch) return;

    const uint blocks_per_row = in_dim / 32;
    device const qi21_q8_0_block* weight_row =
        (device const qi21_q8_0_block*)(weights + output_row * blocks_per_row * 34);
    float sums[8] = {0.0f};
    for (uint block = 0; block < blocks_per_row; ++block) {
        const float scale = (float)weight_row[block].scale;
        const float quant = (float)weight_row[block].values[lane];
        const uint column = block * 32 + lane;
        for (uint row = 0; row < 8 && first_batch + row < batch; ++row) {
            const float value = input[(first_batch + row) * in_dim + column];
            sums[row] += scale * value * quant;
        }
    }
    for (uint row = 0; row < 8 && first_batch + row < batch; ++row) {
        const float total = simd_sum(sums[row]);
        if (lane == 0) output[(first_batch + row) * out_dim + output_row] = total;
    }
}

// One simdgroup computes two output channels and loads each
// input value once for both. Each output keeps the baseline block and lane
// reduction order; no threadgroup memory or barriers are used.
kernel void qi21_q8_0_register_reuse_matmul(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint first_output_row = group.x * 8 + uint(simdgroup) * 2;
    const uint first_batch = group.y * 8;
    if (first_output_row >= out_dim || first_batch >= batch) return;

    const uint blocks_per_row = in_dim / 32;
    const uint bytes_per_row = blocks_per_row * 34;
    device const qi21_q8_0_block* weight_row0 =
        (device const qi21_q8_0_block*)(weights + first_output_row * bytes_per_row);
    const bool has_second_output = first_output_row + 1 < out_dim;
    device const qi21_q8_0_block* weight_row1 =
        has_second_output ? weight_row0 + blocks_per_row : weight_row0;
    float sums0[8] = {0.0f};
    float sums1[8] = {0.0f};
    for (uint block = 0; block < blocks_per_row; ++block) {
        const float scale0 = (float)weight_row0[block].scale;
        const float quant0 = (float)weight_row0[block].values[lane];
        float scale1 = 0.0f;
        float quant1 = 0.0f;
        if (has_second_output) {
            scale1 = (float)weight_row1[block].scale;
            quant1 = (float)weight_row1[block].values[lane];
        }
        const uint column = block * 32 + lane;
        for (uint row = 0; row < 8 && first_batch + row < batch; ++row) {
            const float value = input[(first_batch + row) * in_dim + column];
            sums0[row] += scale0 * value * quant0;
            if (has_second_output) sums1[row] += scale1 * value * quant1;
        }
    }
    for (uint row = 0; row < 8 && first_batch + row < batch; ++row) {
        const float total0 = simd_sum(sums0[row]);
        const float total1 = simd_sum(sums1[row]);
        if (lane == 0) {
            output[(first_batch + row) * out_dim + first_output_row] = total0;
            if (has_second_output) {
                output[(first_batch + row) * out_dim + first_output_row + 1] = total1;
            }
        }
    }
}

// Correctness-first BF16 batch projection. Two simdgroups independently
// compute two output rows; each row belongs to one batch item and output
// channel. The weight matrix is row-major [out_dim, in_dim].
kernel void qi21_bf16_batch_matmul(
    device const ushort* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint output_index = group * 2 + simdgroup;
    if (output_index >= batch * out_dim) return;
    const uint batch_row = output_index / out_dim;
    const uint output_row = output_index - batch_row * out_dim;
    device const ushort* weight_row = weights + output_row * in_dim;
    device const float* input_row = input + batch_row * in_dim;
    float sum = 0.0f;
    for (uint column = lane; column < in_dim; column += 32) {
        sum += qi21_bf16_to_f32(weight_row[column]) * input_row[column];
    }
    const float total = simd_sum(sum);
    if (lane == 0) output[output_index] = total;
}

kernel void qi21_gelu_inplace(
    device float* values [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    const float value = values[index];
    // GELU is effectively the identity/zero outside this range. Besides
    // avoiding unnecessary transcendental work, the guard avoids NaNs from
    // tanh implementations on large positive finite inputs.
    if (value > 10.0f) {
        values[index] = value;
        return;
    }
    if (value < -10.0f) {
        values[index] = 0.0f;
        return;
    }
    values[index] = 0.5f * value *
        (1.0f + tanh(0.7978845608f * (value + 0.044715f * value * value * value)));
}

kernel void qi21_silu_inplace(
    device float* values [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= count) return;
    const float value = values[index];
    values[index] = value / (1.0f + exp(-value));
}

// Nonnegative source rows address projected encoder text; negative rows
// encode image-row indices as -(row + 1). Each joint output element is written
// exactly once, including mixed text/condition-image/target-image sequences.
kernel void qi21_assemble_joint(
    device const int* source_rows [[buffer(0)]],
    device const float* projected_text [[buffer(1)]],
    device const float* projected_images [[buffer(2)]],
    device float* joint [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= tokens * dim) return;
    const uint token = index / dim;
    const uint column = index - token * dim;
    const int row = source_rows[token];
    joint[index] = row >= 0
        ? projected_text[uint(row) * dim + column]
        : projected_images[uint(-row - 1) * dim + column];
}

kernel void qi21_select_time_rows(
    device const float* rows [[buffer(0)]],
    device const uchar* target_mask [[buffer(1)]],
    device float* selected [[buffer(2)]],
    constant uint& tokens [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant uint& row_count [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= tokens * width) return;
    const uint token = index / width;
    const uint column = index - token * width;
    const uint row = row_count == 2 && target_mask[token] == 0 ? 1 : 0;
    selected[index] = rows[row * width + column];
}

// Use a separate broadcast slot so the next reduction cannot overwrite
// the mean while a different SIMD group is still reading it.
inline float qi21_reduce_sum(float value,
                             threadgroup float* partials,
                             uint tid,
                             uint lane,
                             uint simdgroup,
                             uint simdgroups) {
    float sum = simd_sum(value);
    if (lane == 0) partials[simdgroup] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < simdgroups; ++i) total += partials[i];
        partials[simdgroups] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partials[simdgroups];
}

kernel void qi21_layernorm_modulate_gate(
    device const float* input [[buffer(0)]],
    device const float* modulation [[buffer(1)]],
    device float* normalized [[buffer(2)]],
    device float* gate [[buffer(3)]],
    constant uint& tokens [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    if (row >= tokens) return;
    threadgroup float partials[QI21_MAX_SIMDGROUPS + 1];
    const uint simdgroups = (threads + 31) / 32;
    const uint base = row * dim;
    const uint mod_base = row * 4 * dim;

    float local_sum = 0.0f;
    for (uint d = tid; d < dim; d += threads) local_sum += input[base + d];
    const float mean = qi21_reduce_sum(local_sum, partials, tid, lane, simdgroup, simdgroups) / float(dim);

    float local_var = 0.0f;
    for (uint d = tid; d < dim; d += threads) {
        const float delta = input[base + d] - mean;
        local_var += delta * delta;
    }
    const float variance = qi21_reduce_sum(local_var, partials, tid, lane, simdgroup, simdgroups) / float(dim);
    const float inv_std = rsqrt(variance + eps);

    for (uint d = tid; d < dim; d += threads) {
        normalized[base + d] = (input[base + d] - mean) * inv_std *
                               (1.0f + modulation[mod_base + d]);
        gate[base + d] = tanh(modulation[mod_base + dim + d]);
    }
}

kernel void qi21_qk_rms_rope(
    device float* q [[buffer(0)]],
    device float* k [[buffer(1)]],
    device const float* q_weight [[buffer(2)]],
    device const float* k_weight [[buffer(3)]],
    device const int* positions [[buffer(4)]],
    constant uint& tokens [[buffer(5)]],
    constant uint& heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant uint& axis0 [[buffer(8)]],
    constant uint& axis1 [[buffer(9)]],
    constant uint& axis2 [[buffer(10)]],
    constant float& eps [[buffer(11)]],
    constant float& rope_theta [[buffer(12)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    threadgroup float* scratch [[threadgroup(0)]]) {
    const uint token = group / heads;
    const uint head = group - token * heads;
    if (token >= tokens) return;
    threadgroup float partials_q[QI21_MAX_SIMDGROUPS];
    threadgroup float partials_k[QI21_MAX_SIMDGROUPS];
    threadgroup float inv_q;
    threadgroup float inv_k;
    const uint simdgroups = (threads + 31) / 32;
    const uint base = token * heads * head_dim + head * head_dim;

    const bool active = tid < head_dim;
    const float qv = active ? q[base + tid] : 0.0f;
    const float kv = active ? k[base + tid] : 0.0f;
    if (active) {
        scratch[tid] = qv;
        scratch[head_dim + tid] = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qsum = simd_sum(qv * qv);
    float ksum = simd_sum(kv * kv);
    if (lane == 0) {
        partials_q[simdgroup] = qsum;
        partials_k[simdgroup] = ksum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float qtotal = 0.0f;
        float ktotal = 0.0f;
        for (uint i = 0; i < simdgroups; ++i) {
            qtotal += partials_q[i];
            ktotal += partials_k[i];
        }
        inv_q = rsqrt(qtotal / float(head_dim) + eps);
        inv_k = rsqrt(ktotal / float(head_dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (active) {
        scratch[tid] = qv * inv_q * q_weight[tid];
        scratch[head_dim + tid] = kv * inv_k * k_weight[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;

    uint axis_offset;
    uint axis_dim;
    uint axis;
    if (tid < axis0) {
        axis_offset = 0;
        axis_dim = axis0;
        axis = 0;
    } else if (tid < axis0 + axis1) {
        axis_offset = axis0;
        axis_dim = axis1;
        axis = 1;
    } else {
        axis_offset = axis0 + axis1;
        axis_dim = axis2;
        axis = 2;
    }
    const uint local_d = tid - axis_offset;
    const uint pair_base = axis_offset + (local_d & ~1u);
    const uint pair = (pair_base - axis_offset) / 2;
    const float frequency = pow(rope_theta, -float(pair * 2) / float(axis_dim));
    const float angle = float(positions[token * 3 + axis]) * frequency;
    const float c = cos(angle);
    const float s = sin(angle);

    const float qr = scratch[pair_base];
    const float qi = scratch[pair_base + 1];
    const float kr = scratch[head_dim + pair_base];
    const float ki = scratch[head_dim + pair_base + 1];
    if ((local_d & 1u) == 0) {
        q[base + tid] = qr * c - qi * s;
        k[base + tid] = kr * c - ki * s;
    } else {
        q[base + tid] = qr * s + qi * c;
        k[base + tid] = kr * s + ki * c;
    }
}

kernel void qi21_block_causal_attention(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const int* image_ids [[buffer(3)]],
    device const uchar* key_valid [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint& total_tokens [[buffer(6)]],
    constant uint& query_tokens [[buffer(7)]],
    constant uint& query_offset [[buffer(8)]],
    constant uint& heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    const uint query_local = group / heads;
    const uint head = group - query_local * heads;
    if (query_local >= query_tokens) return;
    const uint query_token = query_offset + query_local;
    threadgroup float partials[QI21_MAX_SIMDGROUPS];
    threadgroup float probability;
    threadgroup float correction;
    threadgroup float inverse_sum;
    const uint simdgroups = (threads + 31) / 32;
    const uint qbase = (query_local * heads + head) * head_dim;
    const float qv = tid < head_dim ? q[qbase + tid] : 0.0f;
    float accumulator = 0.0f;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (uint key_token = 0; key_token < total_tokens; ++key_token) {
        const bool same_image = image_ids[query_token] >= 0 &&
                                image_ids[query_token] == image_ids[key_token];
        const bool allowed = key_valid[key_token] != 0 &&
                             (query_token >= key_token || same_image);
        const uint kbase = (key_token * heads + head) * head_dim;
        const float product = allowed && tid < head_dim ? qv * k[kbase + tid] : 0.0f;
        const float subgroup_sum = simd_sum(product);
        if (lane == 0) partials[simdgroup] = subgroup_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float dot = 0.0f;
            for (uint i = 0; i < simdgroups; ++i) dot += partials[i];
            const float score = allowed ? dot * scale : -INFINITY;
            const float next_max = max(running_max, score);
            correction = isinf(running_max) ? 0.0f : exp(running_max - next_max);
            probability = allowed ? exp(score - next_max) : 0.0f;
            running_sum = running_sum * correction + probability;
            running_max = next_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < head_dim) {
            accumulator = accumulator * correction + probability * v[kbase + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) inverse_sum = 1.0f / running_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < head_dim) output[qbase + tid] = accumulator * inverse_sum;
}

// Guarded experiment for the official 1,254-token, 128-wide Qwen-Image
// attention shape. Its donor scope is the captured finite official Q/K/V;
// this is not a general non-finite-input path. Scores and probabilities are
// rounded to BF16 around the F32 softmax and value accumulation. The host route
// validates every row has an allowed key; a non-finite score or empty
// distribution emits NaNs rather than silently becoming a finite result.
constant uint QI21_BF16_STAGED_ATTENTION_TOKENS = 1254;
kernel void qi21_block_causal_attention_bf16_staged(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const int* image_ids [[buffer(3)]],
    device const uchar* key_valid [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint& total_tokens [[buffer(6)]],
    constant uint& query_tokens [[buffer(7)]],
    constant uint& query_offset [[buffer(8)]],
    constant uint& heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    const uint query_local = group / heads;
    const uint head = group - query_local * heads;
    if (query_local >= query_tokens || total_tokens != QI21_BF16_STAGED_ATTENTION_TOKENS ||
        head_dim != 128 || threads != 128 || query_tokens == 0 ||
        query_tokens > total_tokens || query_offset > total_tokens - query_tokens) return;

    const uint query_token = query_offset + query_local;
    const uint qbase = (query_local * heads + head) * head_dim;
    const float qv = tid < head_dim ? q[qbase + tid] : 0.0f;
    threadgroup float partials[QI21_MAX_SIMDGROUPS];
    threadgroup float weights[QI21_BF16_STAGED_ATTENTION_TOKENS];
    threadgroup uint attention_stages_valid;
    if (tid == 0) attention_stages_valid = 1;

    for (uint key_token = 0; key_token < total_tokens; ++key_token) {
        const bool same_image = image_ids[query_token] >= 0 &&
                                image_ids[query_token] == image_ids[key_token];
        const bool allowed = key_valid[key_token] != 0 &&
                             (query_token >= key_token || same_image);
        const uint kbase = (key_token * heads + head) * head_dim;
        const float product = allowed && tid < head_dim ? qv * k[kbase + tid] : 0.0f;
        const float subgroup_sum = simd_sum(product);
        if (lane == 0) partials[simdgroup] = subgroup_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float dot = 0.0f;
            const uint simdgroups = (threads + 31) / 32;
            for (uint i = 0; i < simdgroups; ++i) dot += partials[i];
            const float score = allowed ? qi21_round_f32_to_bf16(dot * scale) : -INFINITY;
            if (allowed && !isfinite(score)) attention_stages_valid = 0;
            weights[key_token] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float maximum = -INFINITY;
        bool has_allowed_key = false;
        for (uint key_token = 0; key_token < total_tokens; ++key_token) {
            const bool same_image = image_ids[query_token] >= 0 &&
                                    image_ids[query_token] == image_ids[key_token];
            const bool allowed = key_valid[key_token] != 0 &&
                                 (query_token >= key_token || same_image);
            has_allowed_key = has_allowed_key || allowed;
            maximum = max(maximum, weights[key_token]);
        }
        float denominator = 0.0f;
        for (uint key_token = 0; key_token < total_tokens; ++key_token) {
            const float exponential = isinf(weights[key_token])
                ? 0.0f : exp(weights[key_token] - maximum);
            weights[key_token] = exponential;
            denominator += exponential;
        }
        const bool valid_distribution = attention_stages_valid != 0 && has_allowed_key &&
                                        isfinite(maximum) && isfinite(denominator) &&
                                        denominator > 0.0f;
        if (valid_distribution) {
            for (uint key_token = 0; key_token < total_tokens; ++key_token) {
                weights[key_token] = qi21_round_f32_to_bf16(weights[key_token] / denominator);
            }
        } else {
            const float invalid = as_type<float>(0x7fc00000u);
            for (uint key_token = 0; key_token < total_tokens; ++key_token) {
                weights[key_token] = invalid;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < head_dim) {
        float accumulator = 0.0f;
        for (uint key_token = 0; key_token < total_tokens; ++key_token) {
            const uint vbase = (key_token * heads + head) * head_dim;
            accumulator += weights[key_token] * v[vbase + tid];
        }
        output[qbase + tid] = qi21_round_f32_to_bf16(accumulator);
    }
}

// Experimental 128-wide path. Each SIMDgroup owns one query at one head.
// Each 8-key K/V tile is staged once for the whole threadgroup;
// each query SIMDgroup keeps the legacy four 32-lane dot partials and their
// ordered accumulation before applying the same online-softmax recurrence.
#if defined(QI21_ATTENTION_DENSE_SUFFIX)
#define QI21_TILED_ATTENTION_NAME qi21_block_causal_attention_tiled_vector_query8_dense_suffix
#define QI21_ATTENTION_QUERIES 8
#elif defined(QI21_ATTENTION_QUERY8)
#define QI21_TILED_ATTENTION_NAME qi21_block_causal_attention_tiled_vector_query8
#define QI21_ATTENTION_QUERIES 8
#elif defined(QI21_ATTENTION_VECTOR_LOAD)
#define QI21_TILED_ATTENTION_NAME qi21_block_causal_attention_tiled_vector
#else
#define QI21_TILED_ATTENTION_NAME qi21_block_causal_attention_tiled
#endif
#ifndef QI21_ATTENTION_QUERIES
#define QI21_ATTENTION_QUERIES 4
#endif
kernel void QI21_TILED_ATTENTION_NAME(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const int* image_ids [[buffer(3)]],
    device const uchar* key_valid [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint& total_tokens [[buffer(6)]],
    constant uint& query_tokens [[buffer(7)]],
    constant uint& query_offset [[buffer(8)]],
    constant uint& heads [[buffer(9)]],
    constant uint& head_dim [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    const uint query_group = group / heads;
    const uint head = group - query_group * heads;
    const uint query_local = query_group * QI21_ATTENTION_QUERIES + simdgroup;
    const bool query_active = query_local < query_tokens;
    const uint query_token = query_offset + query_local;
    const uint qbase = (query_local * heads + head) * head_dim;

#ifdef QI21_ATTENTION_VECTOR_LOAD
    alignas(16) threadgroup float staged_k[QI21_ATTENTION_TILE_KEYS * QI21_ATTENTION_TILE_DIM];
    alignas(16) threadgroup float staged_v[QI21_ATTENTION_TILE_KEYS * QI21_ATTENTION_TILE_DIM];
#else
    threadgroup float staged_k[QI21_ATTENTION_TILE_KEYS * QI21_ATTENTION_TILE_DIM];
    threadgroup float staged_v[QI21_ATTENTION_TILE_KEYS * QI21_ATTENTION_TILE_DIM];
#endif

    const uint d0 = lane;
    const uint d1 = lane + 32;
    const uint d2 = lane + 64;
    const uint d3 = lane + 96;
    float q0 = 0.0f;
    float q1 = 0.0f;
    float q2 = 0.0f;
    float q3 = 0.0f;
    if (query_active) {
        q0 = q[qbase + d0];
        q1 = q[qbase + d1];
        q2 = q[qbase + d2];
        q3 = q[qbase + d3];
    }

    float accum0 = 0.0f;
    float accum1 = 0.0f;
    float accum2 = 0.0f;
    float accum3 = 0.0f;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (uint tile_start = 0; tile_start < total_tokens; tile_start += QI21_ATTENTION_TILE_KEYS) {
#ifdef QI21_ATTENTION_VECTOR_LOAD
        // Each 128-wide head starts at a float4 boundary. Both paths
        // share the dot reductions and value updates below.
        for (uint index = tid * 4;
             index < QI21_ATTENTION_TILE_KEYS * QI21_ATTENTION_TILE_DIM;
             index += threads * 4) {
            const uint tile_token = tile_start + index / QI21_ATTENTION_TILE_DIM;
            const uint dimension = index % QI21_ATTENTION_TILE_DIM;
            float4 key = 0.0f;
            float4 value = 0.0f;
            if (tile_token < total_tokens) {
                const uint kvbase = (tile_token * heads + head) * head_dim + dimension;
                key = *(device const float4*)(k + kvbase);
                value = *(device const float4*)(v + kvbase);
            }
            *(threadgroup float4*)(staged_k + index) = key;
            *(threadgroup float4*)(staged_v + index) = value;
        }
#else
        for (uint index = tid;
             index < QI21_ATTENTION_TILE_KEYS * QI21_ATTENTION_TILE_DIM;
             index += threads) {
            const uint tile_token = tile_start + index / QI21_ATTENTION_TILE_DIM;
            const uint dimension = index - (index / QI21_ATTENTION_TILE_DIM) * QI21_ATTENTION_TILE_DIM;
            if (tile_token < total_tokens) {
                const uint kvbase = (tile_token * heads + head) * head_dim;
                staged_k[index] = k[kvbase + dimension];
                staged_v[index] = v[kvbase + dimension];
            } else {
                staged_k[index] = 0.0f;
                staged_v[index] = 0.0f;
            }
        }
#endif
        // Every SIMDgroup, including padded query groups, reaches this barrier.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint tile_key = 0; tile_key < QI21_ATTENTION_TILE_KEYS; ++tile_key) {
            const uint key_token = tile_start + tile_key;
            const bool key_in_range = key_token < total_tokens;
#ifdef QI21_ATTENTION_DENSE_SUFFIX
            // Host proves all real keys are visible to every query in the suffix.
            // Keep padded queries and keys on the existing masked recurrence.
            const bool allowed = query_active && key_in_range;
#else
            bool allowed = false;
            if (query_active && key_in_range) {
                const int query_image = image_ids[query_token];
                const int key_image = image_ids[key_token];
                const bool same_image = query_image >= 0 && query_image == key_image;
                allowed = key_valid[key_token] != 0 && (query_token >= key_token || same_image);
            }
#endif

            const uint tile_base = tile_key * QI21_ATTENTION_TILE_DIM;
            const float p0 = simd_sum(allowed ? q0 * staged_k[tile_base + d0] : 0.0f);
            const float p1 = simd_sum(allowed ? q1 * staged_k[tile_base + d1] : 0.0f);
            const float p2 = simd_sum(allowed ? q2 * staged_k[tile_base + d2] : 0.0f);
            const float p3 = simd_sum(allowed ? q3 * staged_k[tile_base + d3] : 0.0f);

            float probability = 0.0f;
            float correction = 0.0f;
            if (lane == 0) {
                float dot = 0.0f;
                dot += p0;
                dot += p1;
                dot += p2;
                dot += p3;
                const float score = allowed ? dot * scale : -INFINITY;
                const float next_max = max(running_max, score);
                correction = isinf(running_max) ? 0.0f : exp(running_max - next_max);
                probability = allowed ? exp(score - next_max) : 0.0f;
                running_sum = running_sum * correction + probability;
                running_max = next_max;
                // Only this SIMDgroup consumes the recurrence values, so
                // broadcast lane 0 locally instead of synchronizing the
                // threadgroup for every key.
            }
            probability = simd_broadcast_first(probability);
            correction = simd_broadcast_first(correction);
            accum0 = accum0 * correction + probability * staged_v[tile_base + d0];
            accum1 = accum1 * correction + probability * staged_v[tile_base + d1];
            accum2 = accum2 * correction + probability * staged_v[tile_base + d2];
            accum3 = accum3 * correction + probability * staged_v[tile_base + d3];
        }
        // All SIMDgroups must finish consuming this tile before any of them
        // overwrite its staged K/V values, including padded query groups.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inverse_sum = lane == 0 ? 1.0f / running_sum : 0.0f;
    inverse_sum = simd_broadcast_first(inverse_sum);
    if (query_active) {
        output[qbase + d0] = accum0 * inverse_sum;
        output[qbase + d1] = accum1 * inverse_sum;
        output[qbase + d2] = accum2 * inverse_sum;
        output[qbase + d3] = accum3 * inverse_sum;
    }
}
#undef QI21_TILED_ATTENTION_NAME
#undef QI21_ATTENTION_QUERIES

kernel void qi21_copy_f32(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    if (index < count) output[index] = input[index];
}

kernel void qi21_residual_layernorm_modulate_gate(
    device const float* hidden [[buffer(0)]],
    device const float* projected [[buffer(1)]],
    device const float* gate1 [[buffer(2)]],
    device const float* modulation [[buffer(3)]],
    device float* state [[buffer(4)]],
    device float* normalized [[buffer(5)]],
    device float* gate2 [[buffer(6)]],
    constant uint& tokens [[buffer(7)]],
    constant uint& dim [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    if (row >= tokens) return;
    threadgroup float partials[QI21_MAX_SIMDGROUPS + 1];
    const uint simdgroups = (threads + 31) / 32;
    const uint base = row * dim;
    const uint mod_base = row * 4 * dim;

    for (uint d = tid; d < dim; d += threads) {
        state[base + d] = hidden[base + d] + gate1[base + d] * projected[base + d];
    }
    threadgroup_barrier(mem_flags::mem_device);

    float local_sum = 0.0f;
    for (uint d = tid; d < dim; d += threads) local_sum += state[base + d];
    const float mean = qi21_reduce_sum(local_sum, partials, tid, lane, simdgroup, simdgroups) / float(dim);

    float local_var = 0.0f;
    for (uint d = tid; d < dim; d += threads) {
        const float delta = state[base + d] - mean;
        local_var += delta * delta;
    }
    const float variance = qi21_reduce_sum(local_var, partials, tid, lane, simdgroup, simdgroups) / float(dim);
    const float inv_std = rsqrt(variance + eps);

    for (uint d = tid; d < dim; d += threads) {
        normalized[base + d] = (state[base + d] - mean) * inv_std *
                               (1.0f + modulation[mod_base + 2 * dim + d]);
        gate2[base + d] = tanh(modulation[mod_base + 3 * dim + d]);
    }
}

kernel void qi21_swiglu(
    device const float* fused [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& tokens [[buffer(2)]],
    constant uint& intermediate_dim [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    const uint count = tokens * intermediate_dim;
    if (index >= count) return;
    const uint row = index / intermediate_dim;
    const uint column = index - row * intermediate_dim;
    const uint base = row * 2 * intermediate_dim;
    const float gate = fused[base + column];
    const float up = fused[base + intermediate_dim + column];
    output[index] = (gate / (1.0f + exp(-gate))) * up;
}

kernel void qi21_residual_gate_add(
    device const float* state [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const float* projected [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    if (index < count) output[index] = state[index] + gate[index] * projected[index];
}

kernel void qi21_final_layernorm_scale(
    device const float* hidden [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& tokens [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    if (row >= tokens) return;
    threadgroup float partials[QI21_MAX_SIMDGROUPS + 1];
    const uint simdgroups = (threads + 31) / 32;
    const uint base = row * dim;

    float local_sum = 0.0f;
    for (uint d = tid; d < dim; d += threads) local_sum += hidden[base + d];
    const float mean = qi21_reduce_sum(local_sum, partials, tid, lane, simdgroup, simdgroups) / float(dim);

    float local_var = 0.0f;
    for (uint d = tid; d < dim; d += threads) {
        const float delta = hidden[base + d] - mean;
        local_var += delta * delta;
    }
    const float variance = qi21_reduce_sum(local_var, partials, tid, lane, simdgroup, simdgroups) / float(dim);
    const float inv_std = rsqrt(variance + eps);

    for (uint d = tid; d < dim; d += threads) {
        output[base + d] = (hidden[base + d] - mean) * inv_std *
                           (1.0f + scales[base + d]);
    }
}

// Reuse each input across four output channels, preserving block and lane order.
#ifdef QI21_Q8_STATIC_SLOTS
template <uint Slots, uint TileRows = 4>
static inline void qi21_q8_0_register_reuse4_slots(
    device const uchar* weights, device const float* input, device float* output,
    uint in_dim, uint out_dim, uint3 group, ushort lane, ushort simdgroup) {
#else
kernel void qi21_q8_0_register_reuse4x4_matmul(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
#endif
    const uint first_output_row = group.x * 16 + uint(simdgroup) * 4;
#ifdef QI21_Q8_STATIC_SLOTS
    const uint first_batch = group.y * TileRows;
    constexpr uint SlotCount = Slots;
    const uint rows = Slots;
#else
    const uint first_batch = group.y * 4;
    if (first_output_row + 3 >= out_dim || first_batch >= batch) return;
    constexpr uint SlotCount = 4;
#endif

    const uint blocks_per_row = in_dim / 32;
#ifdef QI21_Q8_VEC4
    const uint base = (first_output_row / 4) * blocks_per_row;
    device const char4* quants = reinterpret_cast<device const char4*>(weights);
    device const half4* scales = reinterpret_cast<device const half4*>(weights + in_dim * out_dim);
#else
    const uint bytes_per_row = blocks_per_row * 34;
    device const qi21_q8_0_block* weight_row0 =
        (device const qi21_q8_0_block*)(weights + first_output_row * bytes_per_row);
    device const qi21_q8_0_block* weight_row1 = weight_row0 + blocks_per_row;
    device const qi21_q8_0_block* weight_row2 = weight_row1 + blocks_per_row;
    device const qi21_q8_0_block* weight_row3 = weight_row2 + blocks_per_row;
#endif
    float sums0[SlotCount] = {0.0f};
    float sums1[SlotCount] = {0.0f};
    float sums2[SlotCount] = {0.0f};
    float sums3[SlotCount] = {0.0f};

    for (uint block = 0; block < blocks_per_row; ++block) {
#ifdef QI21_Q8_VEC4
        const float4 scale = float4(scales[base + block]);
        const float4 quant = float4(quants[(base + block) * 32 + lane]);
        const float scale0 = scale.x, quant0 = quant.x;
        const float scale1 = scale.y, quant1 = quant.y;
        const float scale2 = scale.z, quant2 = quant.z;
        const float scale3 = scale.w, quant3 = quant.w;
#else
        const float scale0 = (float)weight_row0[block].scale;
        const float quant0 = (float)weight_row0[block].values[lane];
        const float scale1 = (float)weight_row1[block].scale;
        const float quant1 = (float)weight_row1[block].values[lane];
        const float scale2 = (float)weight_row2[block].scale;
        const float quant2 = (float)weight_row2[block].values[lane];
        const float scale3 = (float)weight_row3[block].scale;
        const float quant3 = (float)weight_row3[block].values[lane];
#endif
        const uint column = block * 32 + lane;
#ifdef QI21_Q8_STATIC_SLOTS
        #pragma unroll
        for (uint row = 0; row < rows; ++row) {
#else
        for (uint row = 0; row < 4 && first_batch + row < batch; ++row) {
#endif
            const float value = input[(first_batch + row) * in_dim + column];
            sums0[row] += scale0 * value * quant0;
            sums1[row] += scale1 * value * quant1;
            sums2[row] += scale2 * value * quant2;
            sums3[row] += scale3 * value * quant3;
        }
    }

#ifdef QI21_Q8_STATIC_SLOTS
    #pragma unroll
    for (uint row = 0; row < rows; ++row) {
#else
    for (uint row = 0; row < 4 && first_batch + row < batch; ++row) {
#endif
        const float total0 = simd_sum(sums0[row]);
        const float total1 = simd_sum(sums1[row]);
        const float total2 = simd_sum(sums2[row]);
        const float total3 = simd_sum(sums3[row]);
        if (lane == 0) {
            const uint output_index = (first_batch + row) * out_dim + first_output_row;
            output[output_index] = total0;
            output[output_index + 1] = total1;
            output[output_index + 2] = total2;
            output[output_index + 3] = total3;
        }
    }
}

#ifdef QI21_Q8_STATIC_SLOTS
// One specialization for each possible number of live rows in the tile.
// Each lane keeps the original sequence of Q8 blocks and the same reduction.
kernel void qi21_q8_0_register_reuse4x4_static_matmul(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint first_output_row = group.x * 16 + uint(simdgroup) * 4;
    const uint first_batch = group.y * 4;
    if (first_output_row + 3 >= out_dim || first_batch >= batch) return;
    switch (min(batch - first_batch, 4u)) {
        case 1: qi21_q8_0_register_reuse4_slots<1>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
        case 2: qi21_q8_0_register_reuse4_slots<2>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
        case 3: qi21_q8_0_register_reuse4_slots<3>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
        case 4: qi21_q8_0_register_reuse4_slots<4>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
    }
}

#ifdef QI21_Q8_STATIC_8_ROWS
// Reuse the same packed Q8 block across twice as many input rows.
kernel void qi21_q8_0_register_reuse4x8_static_matmul(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint first_output_row = group.x * 16 + uint(simdgroup) * 4;
    const uint first_batch = group.y * 8;
    if (first_output_row + 3 >= out_dim || first_batch >= batch) return;
    switch (min(batch - first_batch, 8u)) {
        case 1: qi21_q8_0_register_reuse4_slots<1, 8>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
        case 2: qi21_q8_0_register_reuse4_slots<2, 8>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
        case 3: qi21_q8_0_register_reuse4_slots<3, 8>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
        case 4: qi21_q8_0_register_reuse4_slots<4, 8>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
        case 5: qi21_q8_0_register_reuse4_slots<5, 8>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
        case 6: qi21_q8_0_register_reuse4_slots<6, 8>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
        case 7: qi21_q8_0_register_reuse4_slots<7, 8>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
        case 8: qi21_q8_0_register_reuse4_slots<8, 8>(weights, input, output, in_dim, out_dim, group, lane, simdgroup); break;
    }
}
#endif
#endif
