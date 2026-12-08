#include <metal_stdlib>
using namespace metal;

#ifdef QWEN4_KV_F16
using qwen4_kv_t = half;
#define qwen4_qsa_prepare qwen4_qsa_prepare_f16
#define qwen4_qsa_prepare_parallel qwen4_qsa_prepare_parallel_f16
#define qwen4_qsa_context qwen4_qsa_context_f16
#define qwen4_qsa_sparse_context_d256 qwen4_qsa_sparse_context_d256_f16
#else
using qwen4_kv_t = float;
#endif

static inline float qwen4_qsa_rms_value(device const float *x,
                                       device const float *weight,
                                       uint index,
                                       float inverse_rms) {
  return x[index] * inverse_rms * weight[index];
}

static inline float qwen4_qsa_rope_frequency(uint index, uint rope_dim, float base) {
  return pow(base, -2.0f * float(index) / float(rope_dim));
}

// Each lane owns a complete vector for Q/K normalization, or one element for
// the cache copies. The dimensions are checkpoint dimensions, not padded
// dispatch widths; every cache write therefore stays inside the real tensor.
kernel void qwen4_qsa_prepare(
    device const float *q_and_gate [[buffer(0)]],
    device const float *raw_key [[buffer(1)]],
    device const float *raw_value [[buffer(2)]],
    device const float *raw_index_query [[buffer(3)]],
    device const float *raw_index_key [[buffer(4)]],
    device const float *q_norm [[buffer(5)]],
    device const float *k_norm [[buffer(6)]],
    device const float *index_q_norm [[buffer(7)]],
    device float *query [[buffer(8)]],
    device float *gate [[buffer(9)]],
    device float *index_query [[buffer(10)]],
    device qwen4_kv_t *key_cache [[buffer(11)]],
    device qwen4_kv_t *value_cache [[buffer(12)]],
    device float *raw_index_tail [[buffer(13)]],
    constant uint &n_head [[buffer(14)]],
    constant uint &n_head_kv [[buffer(15)]],
    constant uint &index_n_head [[buffer(16)]],
    constant uint &head_dim [[buffer(17)]],
    constant uint &index_head_dim [[buffer(18)]],
    constant uint &rope_dim [[buffer(19)]],
    constant uint &first_position [[buffer(20)]],
    constant float &rope_base [[buffer(21)]],
    constant float &rms_epsilon [[buffer(22)]],
    constant uint &kv_width [[buffer(23)]],
    constant uint &first_slot [[buffer(24)]],
    constant uint &index_tail_slots [[buffer(25)]],
    constant uint &first_tail_row [[buffer(26)]],
    uint2 grid [[thread_position_in_grid]]) {
  uint id = grid.x;
  uint row = grid.y;
  uint q_width = n_head * head_dim;
  uint position = first_position + row;
  q_and_gate += row * 2 * q_width;
  raw_key += row * kv_width;
  raw_value += row * kv_width;
  raw_index_query += row * index_n_head * index_head_dim;
  raw_index_key += row * index_head_dim;
  query += row * q_width;
  gate += row * q_width;
  index_query += row * index_n_head * index_head_dim;
  key_cache += row * kv_width;
  value_cache += row * kv_width;

  uint head_vectors = n_head + n_head_kv + index_n_head;
  uint copy_vectors = kv_width + index_head_dim;
  if (id < n_head) {
    uint head = id;
    uint source = head * 2 * head_dim;
    uint target = head * head_dim;
    float sum_squares = 0.0f;
    for (uint dim = 0; dim < head_dim; ++dim) {
      float value = q_and_gate[source + dim];
      sum_squares += value * value;
      gate[target + dim] = q_and_gate[source + head_dim + dim];
    }
    float inverse_rms = rsqrt(sum_squares / float(head_dim) + rms_epsilon);
    uint rope_half = rope_dim / 2;
    for (uint dim = 0; dim < head_dim; ++dim) {
      if (dim < rope_half) {
        uint other = dim + rope_half;
        float x0 = qwen4_qsa_rms_value(q_and_gate + source, q_norm, dim, inverse_rms);
        float x1 = qwen4_qsa_rms_value(q_and_gate + source, q_norm, other, inverse_rms);
        float theta = float(position) * qwen4_qsa_rope_frequency(dim, rope_dim, rope_base);
        float cosine = cos(theta);
        float sine = sin(theta);
        query[target + dim] = x0 * cosine - x1 * sine;
        query[target + other] = x0 * sine + x1 * cosine;
      } else if (dim >= rope_dim) {
        query[target + dim] = qwen4_qsa_rms_value(q_and_gate + source, q_norm, dim, inverse_rms);
      }
    }
  } else if (id < n_head + n_head_kv) {
    uint head = id - n_head;
    uint source = head * head_dim;
    float sum_squares = 0.0f;
    for (uint dim = 0; dim < head_dim; ++dim) {
      float value = raw_key[source + dim];
      sum_squares += value * value;
    }
    float inverse_rms = rsqrt(sum_squares / float(head_dim) + rms_epsilon);
    uint rope_half = rope_dim / 2;
    for (uint dim = 0; dim < head_dim; ++dim) {
      if (dim < rope_half) {
        uint other = dim + rope_half;
        float x0 = qwen4_qsa_rms_value(raw_key + source, k_norm, dim, inverse_rms);
        float x1 = qwen4_qsa_rms_value(raw_key + source, k_norm, other, inverse_rms);
        float theta = float(position) * qwen4_qsa_rope_frequency(dim, rope_dim, rope_base);
        float cosine = cos(theta);
        float sine = sin(theta);
        key_cache[source + dim] = x0 * cosine - x1 * sine;
        key_cache[source + other] = x0 * sine + x1 * cosine;
      } else if (dim >= rope_dim) {
        key_cache[source + dim] = qwen4_qsa_rms_value(raw_key + source, k_norm, dim, inverse_rms);
      }
    }
  } else if (id < head_vectors) {
    uint head = id - n_head - n_head_kv;
    uint source = head * index_head_dim;
    float sum_squares = 0.0f;
    for (uint dim = 0; dim < index_head_dim; ++dim) {
      float value = raw_index_query[source + dim];
      sum_squares += value * value;
    }
    float inverse_rms = rsqrt(sum_squares / float(index_head_dim) + rms_epsilon);
    uint rope_half = rope_dim / 2;
    for (uint dim = 0; dim < index_head_dim; ++dim) {
      if (dim < rope_half) {
        uint other = dim + rope_half;
        float x0 = qwen4_qsa_rms_value(raw_index_query + source, index_q_norm, dim, inverse_rms);
        float x1 = qwen4_qsa_rms_value(raw_index_query + source, index_q_norm, other, inverse_rms);
        float theta = float(position) * qwen4_qsa_rope_frequency(dim, rope_dim, rope_base);
        float cosine = cos(theta);
        float sine = sin(theta);
        index_query[source + dim] = x0 * cosine - x1 * sine;
        index_query[source + other] = x0 * sine + x1 * cosine;
      } else if (dim >= rope_dim) {
        index_query[source + dim] = qwen4_qsa_rms_value(raw_index_query + source, index_q_norm, dim, inverse_rms);
      }
    }
  } else if (id < head_vectors + copy_vectors) {
    uint copy_id = id - head_vectors;
    if (copy_id < kv_width) {
      value_cache[copy_id] = raw_value[copy_id];
    } else if (row >= first_tail_row) {
      uint index = copy_id - kv_width;
      uint tail_row = (first_slot + row) % index_tail_slots;
      raw_index_tail[tail_row * index_head_dim + index] = raw_index_key[index];
    }
  }
}

// Give each head its own SIMD group to spread RoPE across lanes.
kernel void qwen4_qsa_prepare_parallel(
    device const float *q_and_gate [[buffer(0)]],
    device const float *raw_key [[buffer(1)]],
    device const float *raw_value [[buffer(2)]],
    device const float *raw_index_query [[buffer(3)]],
    device const float *raw_index_key [[buffer(4)]],
    device const float *q_norm [[buffer(5)]],
    device const float *k_norm [[buffer(6)]],
    device const float *index_q_norm [[buffer(7)]],
    device float *query [[buffer(8)]],
    device float *gate [[buffer(9)]],
    device float *index_query [[buffer(10)]],
    device qwen4_kv_t *key_cache [[buffer(11)]],
    device qwen4_kv_t *value_cache [[buffer(12)]],
    device float *raw_index_tail [[buffer(13)]],
    constant uint &n_head [[buffer(14)]],
    constant uint &n_head_kv [[buffer(15)]],
    constant uint &index_n_head [[buffer(16)]],
    constant uint &head_dim [[buffer(17)]],
    constant uint &index_head_dim [[buffer(18)]],
    constant uint &rope_dim [[buffer(19)]],
    constant uint &first_position [[buffer(20)]],
    constant float &rope_base [[buffer(21)]],
    constant float &rms_epsilon [[buffer(22)]],
    constant uint &kv_width [[buffer(23)]],
    constant uint &first_slot [[buffer(24)]],
    constant uint &index_tail_slots [[buffer(25)]],
    constant uint &first_tail_row [[buffer(26)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint id = group.x;
  const uint row = group.y;
  const uint q_width = n_head * head_dim;
  const uint head_vectors = n_head + n_head_kv + index_n_head;
  if (id >= head_vectors) {
    const uint copy_id = (id - head_vectors) * 32u + lane;
    if (copy_id < kv_width) {
      value_cache[row * kv_width + copy_id] = raw_value[row * kv_width + copy_id];
    } else if (copy_id < kv_width + index_head_dim && row >= first_tail_row) {
      const uint index = copy_id - kv_width;
      const uint tail_row = (first_slot + row) % index_tail_slots;
      raw_index_tail[tail_row * index_head_dim + index] = raw_index_key[row * index_head_dim + index];
    }
    return;
  }

  const bool is_query = id < n_head;
  const bool is_key = !is_query && id < n_head + n_head_kv;
  const uint dim_count = is_query || is_key ? head_dim : index_head_dim;
  const uint head = is_query ? id : (is_key ? id - n_head : id - n_head - n_head_kv);
  const device float *source = is_query ? q_and_gate + row * 2 * q_width + head * 2 * head_dim
                               : is_key ? raw_key + row * kv_width + head * head_dim
                                        : raw_index_query + (row * index_n_head + head) * index_head_dim;
  const device float *weights = is_query ? q_norm : (is_key ? k_norm : index_q_norm);
  device float *target = is_query ? query + row * q_width + head * head_dim
                         : is_key ? nullptr
                                  : index_query + (row * index_n_head + head) * index_head_dim;
  device qwen4_kv_t *target_key = is_key ? key_cache + row * kv_width + head * head_dim : nullptr;

  // Preserve the scalar FP32 sum order. Spread the elementwise work across the SIMD group.
  float inverse_rms = 0.0f;
  if (lane == 0u) {
    float sum_squares = 0.0f;
    for (uint dim = 0u; dim < dim_count; ++dim) {
      const float value = source[dim];
      sum_squares += value * value;
    }
    inverse_rms = rsqrt(sum_squares / float(dim_count) + rms_epsilon);
  }
  inverse_rms = simd_broadcast_first(inverse_rms);
  const uint rope_half = rope_dim / 2u;
  for (uint dim = lane; dim < dim_count; dim += 32u) {
    if (is_query) {
      gate[row * q_width + head * head_dim + dim] = source[head_dim + dim];
    }
    if (dim < rope_half) {
      const uint other = dim + rope_half;
      const float x0 = qwen4_qsa_rms_value(source, weights, dim, inverse_rms);
      const float x1 = qwen4_qsa_rms_value(source, weights, other, inverse_rms);
      const float theta = float(first_position + row) * qwen4_qsa_rope_frequency(dim, rope_dim, rope_base);
      const float cosine = cos(theta);
      const float sine = sin(theta);
      if (is_key) {
        target_key[dim] = x0 * cosine - x1 * sine;
        target_key[other] = x0 * sine + x1 * cosine;
      } else {
        target[dim] = x0 * cosine - x1 * sine;
        target[other] = x0 * sine + x1 * cosine;
      }
    } else if (dim >= rope_dim) {
      const float normalized = qwen4_qsa_rms_value(source, weights, dim, inverse_rms);
      if (is_key) target_key[dim] = normalized;
      else target[dim] = normalized;
    }
  }
}

kernel void qwen4_qsa_pool_mean(
    device const float *raw_index_tail [[buffer(0)]],
    device float *mean_key [[buffer(1)]],
    constant uint &first_slot [[buffer(2)]],
    constant uint &index_head_dim [[buffer(3)]],
    constant uint &compress_ratio [[buffer(4)]],
    constant uint &index_tail_slots [[buffer(5)]],
    uint dim [[thread_position_in_grid]]) {
  if (dim >= index_head_dim) return;
  float sum = 0.0f;
  for (uint member = 0; member < compress_ratio; ++member) {
    uint slot = (first_slot + member) % index_tail_slots;
    sum += raw_index_tail[slot * index_head_dim + dim];
  }
  mean_key[dim] = sum / float(compress_ratio);
}

kernel void qwen4_qsa_pool_norm_rope(
    device const float *mean_key [[buffer(0)]],
    device const float *index_k_norm [[buffer(1)]],
    device float *pooled_keys [[buffer(2)]],
    constant uint &index_head_dim [[buffer(3)]],
    constant uint &rope_dim [[buffer(4)]],
    constant uint &position [[buffer(5)]],
    constant float &rope_base [[buffer(6)]],
    constant float &rms_epsilon [[buffer(7)]],
    uint id [[thread_position_in_grid]]) {
  if (id != 0) return;
  float sum_squares = 0.0f;
  for (uint dim = 0; dim < index_head_dim; ++dim) {
    float value = mean_key[dim];
    sum_squares += value * value;
  }
  float inverse_rms = rsqrt(sum_squares / float(index_head_dim) + rms_epsilon);
  uint rope_half = rope_dim / 2;
  for (uint dim = 0; dim < index_head_dim; ++dim) {
    if (dim < rope_half) {
      uint other = dim + rope_half;
      float x0 = mean_key[dim] * inverse_rms * index_k_norm[dim];
      float x1 = mean_key[other] * inverse_rms * index_k_norm[other];
      float theta = float(position) * qwen4_qsa_rope_frequency(dim, rope_dim, rope_base);
      float cosine = cos(theta);
      float sine = sin(theta);
      pooled_keys[dim] = x0 * cosine - x1 * sine;
      pooled_keys[other] = x0 * sine + x1 * cosine;
    } else if (dim >= rope_dim) {
      pooled_keys[dim] = mean_key[dim] * inverse_rms * index_k_norm[dim];
    }
  }
}

// One threadgroup handles each newly completed pool. Mean components and
// output pairs are lane-parallel; lane zero keeps the RMS sum in the same
// serial float order as qwen4_qsa_pool_norm_rope.
kernel void qwen4_qsa_pool_batch(
    device const float *raw_index_tail [[buffer(0)]],
    device const float *index_k_norm [[buffer(1)]],
    device float *pooled_keys [[buffer(2)]],
    constant uint &first_slot [[buffer(3)]],
    constant uint &batch_start_slot [[buffer(4)]],
    constant uint &pool_count [[buffer(5)]],
    constant uint &index_head_dim [[buffer(6)]],
    constant uint &compress_ratio [[buffer(7)]],
    constant uint &rope_dim [[buffer(8)]],
    constant uint &first_position [[buffer(9)]],
    constant uint &batch_position [[buffer(10)]],
    constant float &rope_base [[buffer(11)]],
    constant float &rms_epsilon [[buffer(12)]],
    device const float *batch_keys [[buffer(13)]],
    constant uint &index_tail_slots [[buffer(14)]],
    threadgroup float *means [[threadgroup(0)]],
    uint lane [[thread_index_in_threadgroup]],
    uint pool_offset [[threadgroup_position_in_grid]]) {
  if (pool_offset >= pool_count) return;
  uint pool_first_slot = first_slot + pool_offset * compress_ratio;
  uint pool_position = pool_offset == 0
      ? first_position
      : batch_position + (pool_first_slot - batch_start_slot);
  for (uint dim = lane; dim < index_head_dim; dim += 128) {
    float sum = 0.0f;
    for (uint member = 0; member < compress_ratio; ++member) {
      uint slot = pool_first_slot + member;
      sum += slot < batch_start_slot
          ? raw_index_tail[(slot % index_tail_slots) * index_head_dim + dim]
          : batch_keys[(slot - batch_start_slot) * index_head_dim + dim];
    }
    means[dim] = sum / float(compress_ratio);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    float sum_squares = 0.0f;
    for (uint dim = 0; dim < index_head_dim; ++dim) {
      float value = means[dim];
      sum_squares += value * value;
    }
    means[index_head_dim] = rsqrt(sum_squares / float(index_head_dim) + rms_epsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float *output = pooled_keys + pool_offset * index_head_dim;
  float inverse_rms = means[index_head_dim];
  uint rope_half = rope_dim / 2;
  for (uint dim = lane; dim < rope_half; dim += 128) {
    uint other = dim + rope_half;
    float x0 = means[dim] * inverse_rms * index_k_norm[dim];
    float x1 = means[other] * inverse_rms * index_k_norm[other];
    float theta = float(pool_position) * qwen4_qsa_rope_frequency(dim, rope_dim, rope_base);
    float cosine = cos(theta);
    float sine = sin(theta);
    output[dim] = x0 * cosine - x1 * sine;
    output[other] = x0 * sine + x1 * cosine;
  }
  for (uint dim = rope_dim + lane; dim < index_head_dim; dim += 128) {
    output[dim] = means[dim] * inverse_rms * index_k_norm[dim];
  }
}

kernel void qwen4_qsa_score_pools(
    device const float *index_query [[buffer(0)]],
    device const float *pooled_keys [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant uint &pool_count [[buffer(3)]],
    constant uint &index_n_head [[buffer(4)]],
    constant uint &index_head_dim [[buffer(5)]],
    uint pool [[thread_position_in_grid]]) {
  if (pool >= pool_count) return;
  float score = 0.0f;
  const device float *key = pooled_keys + pool * index_head_dim;
  for (uint head = 0; head < index_n_head; ++head) {
    float dot = 0.0f;
    const device float *query = index_query + head * index_head_dim;
    for (uint dim = 0; dim < index_head_dim; ++dim) {
      dot += query[dim] * key[dim];
    }
    score += max(0.0f, dot);
  }
  scores[pool] = score / sqrt(float(index_head_dim));
}

// Compute each pool's deterministic rank independently. Equal scores rank by
// ascending original pool index, matching the CPU scorer without serial top-k
// scans. The compaction pass below emits selected tokens in sequence order.
kernel void qwen4_qsa_rank_pools(
    device const float *scores [[buffer(0)]],
    device uint *pool_ranks [[buffer(1)]],
    constant uint &pool_count [[buffer(2)]],
    uint pool [[thread_position_in_grid]]) {
  if (pool >= pool_count) return;
  uint rank = 0;
  float score = scores[pool];
  for (uint other = 0; other < pool_count; ++other) {
    float other_score = scores[other];
    if (other_score > score || (other_score == score && other < pool)) {
      ++rank;
    }
  }
  pool_ranks[pool] = rank;
}

// Emit selected tokens in sequence order. The incomplete tail is always
// appended and no scratch element is read before the rank kernel writes it.
kernel void qwen4_qsa_select_pools(
    device const uint *pool_ranks [[buffer(0)]],
    device uint *selected_tokens [[buffer(1)]],
    constant uint &pool_count [[buffer(2)]],
    constant uint &top_pool_count [[buffer(3)]],
    constant uint &compress_ratio [[buffer(4)]],
    constant uint &token_count [[buffer(5)]],
    uint id [[thread_position_in_grid]]) {
  if (id != 0) return;
  uint selected_count = 0;
  for (uint pool = 0; pool < pool_count; ++pool) {
    if (pool_ranks[pool] < top_pool_count) {
      uint first = pool * compress_ratio;
      for (uint member = 0; member < compress_ratio; ++member) {
        selected_tokens[selected_count++] = first + member;
      }
    }
  }
  uint tail_start = pool_count * compress_ratio;
  for (uint token = tail_start; token < token_count; ++token) {
    selected_tokens[selected_count++] = token;
  }
}

// One threadgroup handles one query head. Its lanes jointly reduce each QK
// dot and each lane accumulates one head dimension with online stable
// softmax, so the sparse selected-token list is consumed directly.
kernel void qwen4_qsa_context(
    device const float *query [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const qwen4_kv_t *key_cache [[buffer(2)]],
    device const qwen4_kv_t *value_cache [[buffer(3)]],
    device const uint *selected_tokens [[buffer(4)]],
    device float *context [[buffer(5)]],
    constant uint &selected_count [[buffer(6)]],
    constant uint &sparse [[buffer(7)]],
    constant uint &n_head [[buffer(8)]],
    constant uint &n_head_kv [[buffer(9)]],
    constant uint &head_dim [[buffer(10)]],
    constant uint &heads_per_kv [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  uint head = group.y;
  if (head >= n_head) return;
  threadgroup float partials[512];
  threadgroup float running_max;
  threadgroup float running_sum;
  threadgroup float rescale;
  threadgroup float weight;

  if (lane == 0) {
    running_max = -INFINITY;
    running_sum = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint kv_head = head / heads_per_kv;
  uint query_offset = head * head_dim;
  uint kv_offset = kv_head * head_dim;
  float weighted_value = 0.0f;
  for (uint selected = 0; selected < selected_count; ++selected) {
    uint token = sparse != 0 ? selected_tokens[selected] : selected;
    const device qwen4_kv_t *key = key_cache + token * (n_head_kv * head_dim) + kv_offset;
    float partial = 0.0f;
    for (uint dim = lane; dim < head_dim; dim += 512) {
      partial += query[query_offset + dim] * key[dim];
    }
    partials[lane] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 256; stride > 0; stride >>= 1) {
      if (lane < stride) partials[lane] += partials[lane + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
      float score = partials[0] / sqrt(float(head_dim));
      float next_max = max(running_max, score);
      rescale = isinf(running_max) ? 0.0f : exp(running_max - next_max);
      weight = exp(score - next_max);
      running_sum = running_sum * rescale + weight;
      running_max = next_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < head_dim) {
      uint value_index = token * (n_head_kv * head_dim) + kv_offset + lane;
      weighted_value = weighted_value * rescale + weight * value_cache[value_index];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane < head_dim) {
    float attended = weighted_value / running_sum;
    float gate_value = gate[query_offset + lane];
    float sigmoid = gate_value >= 0.0f ? 1.0f / (1.0f + exp(-gate_value)) : exp(gate_value) / (1.0f + exp(gate_value));
    context[query_offset + lane] = attended * sigmoid;
  }
}

// Each SIMD group scores one key, then all 256 threads update one output
// dimension each. The dot tree and online softmax match qwen4_qsa_context.
kernel void qwen4_qsa_sparse_context_d256(
    device const float *query [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const qwen4_kv_t *key_cache [[buffer(2)]],
    device const qwen4_kv_t *value_cache [[buffer(3)]],
    device const uint *selected_tokens [[buffer(4)]],
    device float *context [[buffer(5)]],
    constant uint &selected_count [[buffer(6)]],
    constant uint &n_head_kv [[buffer(7)]],
    constant uint &heads_per_kv [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  constexpr uint head_dim = 256;
  constexpr uint simd_width = 32;
  constexpr uint tile = head_dim / simd_width;
  const uint head = group.y;
  const uint query_base = head * head_dim;
  const uint kv_base = (head / heads_per_kv) * head_dim;
  const uint kv_width = n_head_kv * head_dim;
  threadgroup uint offsets[tile];
  threadgroup float scores[tile];
  threadgroup float scales[tile];
  threadgroup float weights[tile];
  threadgroup float denominator;
  float q[tile];
  for (uint i = 0; i < tile; ++i) {
    q[i] = query[query_base + lane + i * simd_width];
  }

  float running_max = -INFINITY;
  float running_sum = 0.0f;
  float weighted = 0.0f;
  for (uint start = 0; start < selected_count; start += tile) {
    const uint count = min(tile, selected_count - start);
    if (simd < count) {
      const uint offset = selected_tokens[start + simd] * kv_width + kv_base;
      // Retain the reference's initial zero and its padded stride-256 step.
      float dot[4];
      for (uint i = 0; i < 4; ++i) {
        const float lo = 0.0f + q[i] * key_cache[offset + lane + i * simd_width];
        const float hi = 0.0f + q[i + 4] * key_cache[offset + lane + (i + 4) * simd_width];
        dot[i] = (lo + 0.0f) + (hi + 0.0f);
      }
      float partial = (dot[0] + dot[2]) + (dot[1] + dot[3]);
      for (uint stride = 16; stride > 0; stride >>= 1) {
        partial += simd_shuffle_xor(partial, stride);
      }
      if (lane == 0) {
        offsets[simd] = offset;
        scores[simd] = partial / sqrt(float(head_dim));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
      for (uint i = 0; i < count; ++i) {
        const float score = scores[i];
        const float next_max = max(running_max, score);
        const float rescale = isinf(running_max) ? 0.0f : exp(running_max - next_max);
        const float weight = exp(score - next_max);
        running_sum = running_sum * rescale + weight;
        running_max = next_max;
        scales[i] = rescale;
        weights[i] = weight;
      }
      denominator = running_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0; i < count; ++i) {
      weighted = weighted * scales[i] + weights[i] * value_cache[offsets[i] + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint index = query_base + tid;
  const float attended = weighted / denominator;
  const float gate_value = gate[index];
  const float sigmoid = gate_value >= 0.0f ? 1.0f / (1.0f + exp(-gate_value)) : exp(gate_value) / (1.0f + exp(gate_value));
  context[index] = attended * sigmoid;
}
