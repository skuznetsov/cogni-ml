#include <metal_stdlib>
using namespace metal;

// Score each completed compression pool for each causal query row. The
// reduction order matches qwen4_qsa_score_pools: heads, then dimensions, with
// FP32 accumulation and the per-head ReLU applied before the final scale.
kernel void qwen4_qsa_score_sparse_batch(
    device const float *index_query [[buffer(0)]],
    device const float *pooled_keys [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant uint &first_count [[buffer(3)]],
    constant uint &max_pool_count [[buffer(4)]],
    constant uint &index_n_head [[buffer(5)]],
    constant uint &index_head_dim [[buffer(6)]],
    constant uint &compress_ratio [[buffer(7)]],
    uint2 position [[thread_position_in_grid]]) {
  const uint row = position.y;
  const uint pool = position.x;
  const uint token_count = first_count + row;
  const uint pool_count = min(max_pool_count, token_count / compress_ratio);
  if (pool >= pool_count) return;

  float score = 0.0f;
  const size_t row_query_base = size_t(row) * index_n_head * index_head_dim;
  const size_t pool_key_base = size_t(pool) * index_head_dim;
  for (uint head = 0; head < index_n_head; ++head) {
    float dot = 0.0f;
    const size_t query_base = row_query_base + size_t(head) * index_head_dim;
    for (uint dim = 0; dim < index_head_dim; ++dim) {
      dot += index_query[query_base + dim] * pooled_keys[pool_key_base + dim];
    }
    score += max(0.0f, dot);
  }

  scores[size_t(row) * max_pool_count + pool] = score / sqrt(float(index_head_dim));
}

// One group stages 16 keys for 16 query rows. The padded transpose makes
// the global load contiguous and the per-query reads bank-conflict free
// within each half SIMD group. Keep the scalar scorer's dimension and head
// accumulation orders so a changed rounding cannot move the radix cutoff.
kernel void qwen4_qsa_score_sparse_tiled_4x128(
    device const float *index_query [[buffer(0)]],
    device const float *pooled_keys [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant uint &first_count [[buffer(3)]],
    constant uint &max_pool_count [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &compress_ratio [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint dim = 128;
  constexpr uint pools = 16;
  constexpr uint threads = 256;
  constexpr uint rows_per_group = threads / pools;
  threadgroup float keys[dim][pools + 1];
  const uint pool_base = group.x * pools;
  for (uint i = tid; i < pools * dim; i += threads) {
    const uint slot = pool_base + i / dim;
    const uint d = i % dim;
    keys[d][i / dim] = slot < max_pool_count ? pooled_keys[size_t(slot) * dim + d] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint local_pool = tid % pools;
  const uint pool = pool_base + local_pool;
  const uint row = group.y * rows_per_group + tid / pools;
  if (row >= rows || pool >= min(max_pool_count, (first_count + row) / compress_ratio)) return;

  const size_t query_base = size_t(row) * 4 * dim;
  float4 dot(0.0f);
  for (uint d = 0; d < dim; ++d) {
    const float4 q(index_query[query_base + d], index_query[query_base + dim + d],
                   index_query[query_base + 2 * dim + d], index_query[query_base + 3 * dim + d]);
    dot += q * keys[d][local_pool];
  }
  float score = 0.0f;
  for (uint head = 0; head < 4; ++head) score += max(0.0f, dot[head]);
  scores[size_t(row) * max_pool_count + pool] = score / sqrt(float(dim));
}

// QSA scores are nonnegative, so their FP32 bit patterns sort in numeric
// order. Canonicalize both signed zero encodings to the same radix key.
static inline uint qwen4_qsa_sparse_score_key(float score) {
  const uint bits = as_type<uint>(score);
  return (bits & 0x7fffffffu) == 0u ? 0u : bits;
}

// Select the exact top-k score threshold with 16 parallel radix passes, then
// compact selected pools in ascending pool order. The host dispatches exactly
// one 128-thread group per row. Tile scans preserve sequence order without an
// O(pool_count^2) rank pass or a serial output walk.
kernel void qwen4_qsa_select_sparse_batch(
    device const float *scores [[buffer(0)]],
    device uint *selected_tokens [[buffer(1)]],
    constant uint &first_count [[buffer(2)]],
    constant uint &max_pool_count [[buffer(3)]],
    constant uint &top_pool_count [[buffer(4)]],
    constant uint &compress_ratio [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint thread_count = 128u;
  constexpr uint simd_width = 32u;
  constexpr uint simd_groups = thread_count / simd_width;
  threadgroup uint4 radix_counts[simd_groups];
  threadgroup uint prefix_bits;
  threadgroup uint prefix_mask;
  threadgroup uint remaining_rank;
  threadgroup uint cutoff_key;
  threadgroup uint cutoff_tie_count;
  threadgroup uint2 group_counts[simd_groups];

  const uint token_count = first_count + row;
  const uint pool_count = min(max_pool_count, token_count / compress_ratio);
  const bool sparse = pool_count > top_pool_count;
  const uint retained_pool_count = min(pool_count, top_pool_count);
  const size_t score_row_base = size_t(row) * max_pool_count;
  const size_t output_stride = size_t(top_pool_count) * compress_ratio + compress_ratio - 1u;
  const size_t output_row_base = size_t(row) * output_stride;

  if (tid == 0u) {
    prefix_bits = 0u;
    prefix_mask = 0u;
    remaining_rank = top_pool_count - 1u;
    cutoff_key = 0u;
    cutoff_tie_count = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sparse) {
    for (uint remaining_bits = 32u; remaining_bits > 0u; remaining_bits -= 2u) {
      const uint shift = remaining_bits - 2u;
      uint4 local_counts(0u);
      for (uint pool = tid; pool < pool_count; pool += thread_count) {
        const uint key = qwen4_qsa_sparse_score_key(scores[score_row_base + pool]);
        if ((key & prefix_mask) == prefix_bits) {
          const uint digit = (key >> shift) & 3u;
          local_counts += uint4(uint4(digit) == uint4(0u, 1u, 2u, 3u));
        }
      }
      const uint4 counts(simd_sum(local_counts.x), simd_sum(local_counts.y),
                         simd_sum(local_counts.z), simd_sum(local_counts.w));
      if (lane == 0u) radix_counts[sg] = counts;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (tid == 0u) {
        const uint4 counts = radix_counts[0] + radix_counts[1] + radix_counts[2] + radix_counts[3];
        uint digit = 3u;
        while (digit > 0u && remaining_rank >= counts[digit]) {
          remaining_rank -= counts[digit];
          --digit;
        }
        prefix_bits |= digit << shift;
        prefix_mask |= 3u << shift;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
      cutoff_key = prefix_bits;
      // This is the number of equal-score pools to keep after the radix pass;
      // pool IDs break the threshold tie in ascending order.
      cutoff_tie_count = remaining_rank + 1u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Carry counts above and equal to the cutoff across tiles in pool order.
  uint2 completed(0u);
  for (uint tile_base = 0u; tile_base < pool_count; tile_base += thread_count) {
    const uint pool = tile_base + tid;
    uint greater = 0u;
    uint equal = 0u;
    if (pool < pool_count) {
      if (sparse) {
        const uint key = qwen4_qsa_sparse_score_key(scores[score_row_base + pool]);
        greater = key > cutoff_key ? 1u : 0u;
        equal = key == cutoff_key ? 1u : 0u;
      } else {
        // When every completed pool fits, retain all of them in order.
        greater = 1u;
      }
    }
    const uint2 simd_prefix(simd_prefix_inclusive_sum(greater), simd_prefix_inclusive_sum(equal));
    if (lane == simd_width - 1u) group_counts[sg] = simd_prefix;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 prefix = completed + simd_prefix;
    uint2 tile_total(0u);
    for (uint group = 0u; group < simd_groups; ++group) {
      const uint2 count = group_counts[group];
      if (group < sg) prefix += count;
      tile_total += count;
    }
    if (pool < pool_count) {
      const uint ties_through_pool = prefix.y;
      const bool selected = greater != 0u ||
          (equal != 0u && ties_through_pool <= cutoff_tie_count);
      if (selected) {
        const uint selected_through_pool = prefix.x +
            min(ties_through_pool, cutoff_tie_count);
        const uint selected_pool_rank = selected_through_pool - 1u;
        const uint first_token = pool * compress_ratio;
        for (uint member = 0u; member < compress_ratio; ++member) {
          selected_tokens[output_row_base + size_t(selected_pool_rank) * compress_ratio + member] =
              first_token + member;
        }
      }
    }

    completed += tile_total;
    // All groups must finish reading the tile counts before reusing them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Incomplete groups are never scored or dropped; append them after the
  // retained complete groups, which is within the caller-provided row stride.
  const uint tail_start = pool_count * compress_ratio;
  const uint tail_count = token_count - tail_start;
  const size_t tail_output_start = size_t(retained_pool_count) * compress_ratio;
  for (uint tail_offset = tid; tail_offset < tail_count; tail_offset += thread_count) {
    selected_tokens[output_row_base + tail_output_start + tail_offset] = tail_start + tail_offset;
  }
}
