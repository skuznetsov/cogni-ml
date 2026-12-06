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

// QSA scores are nonnegative, so their FP32 bit patterns sort in numeric
// order. Canonicalize both signed zero encodings to the same radix key.
static inline uint qwen4_qsa_sparse_score_key(float score) {
  const uint bits = as_type<uint>(score);
  return (bits & 0x7fffffffu) == 0u ? 0u : bits;
}

// Select the exact top-k score threshold with 32 parallel radix passes, then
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
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint thread_count = 128u;
  threadgroup uint radix_counts[thread_count];
  threadgroup uint prefix_bits;
  threadgroup uint prefix_mask;
  threadgroup uint remaining_rank;
  threadgroup uint cutoff_key;
  threadgroup uint cutoff_tie_count;
  threadgroup uint greater_before_tile;
  threadgroup uint equal_before_tile;
  threadgroup uint2 scan_a[thread_count];
  threadgroup uint2 scan_b[thread_count];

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
    greater_before_tile = 0u;
    equal_before_tile = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sparse) {
    for (uint remaining_bits = 32u; remaining_bits > 0u; --remaining_bits) {
      const uint bit_mask = 1u << (remaining_bits - 1u);
      uint local_ones = 0u;
      for (uint pool = tid; pool < pool_count; pool += thread_count) {
        const uint key = qwen4_qsa_sparse_score_key(scores[score_row_base + pool]);
        if ((key & prefix_mask) == prefix_bits && (key & bit_mask) != 0u) {
          ++local_ones;
        }
      }
      radix_counts[tid] = local_ones;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint stride = thread_count / 2u; stride > 0u; stride >>= 1u) {
        if (tid < stride) radix_counts[tid] += radix_counts[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      if (tid == 0u) {
        if (remaining_rank < radix_counts[0]) {
          prefix_bits |= bit_mask;
        } else {
          remaining_rank -= radix_counts[0];
        }
        prefix_mask |= bit_mask;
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
    scan_a[tid] = uint2(greater, equal);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Inclusive pair scan: x counts scores above the cutoff and y counts
    // cutoff ties. Ping-pong storage keeps each of the seven stages to one
    // barrier while preserving deterministic per-tile prefixes.
    bool read_a = true;
    for (uint offset = 1u; offset < thread_count; offset <<= 1u) {
      const uint2 current = read_a ? scan_a[tid] : scan_b[tid];
      const uint2 previous = tid >= offset
          ? (read_a ? scan_a[tid - offset] : scan_b[tid - offset])
          : uint2(0u);
      if (read_a) {
        scan_b[tid] = current + previous;
      } else {
        scan_a[tid] = current + previous;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      read_a = !read_a;
    }

    const uint2 prefix = read_a ? scan_a[tid] : scan_b[tid];
    const uint2 tile_total = read_a ? scan_a[thread_count - 1u] : scan_b[thread_count - 1u];
    if (pool < pool_count) {
      const uint ties_through_pool = equal_before_tile + prefix.y;
      const bool selected = greater != 0u ||
          (equal != 0u && ties_through_pool <= cutoff_tie_count);
      if (selected) {
        const uint selected_through_pool = greater_before_tile + prefix.x +
            min(ties_through_pool, cutoff_tie_count);
        const uint selected_pool_rank = selected_through_pool - 1u;
        const uint first_token = pool * compress_ratio;
        for (uint member = 0u; member < compress_ratio; ++member) {
          selected_tokens[output_row_base + size_t(selected_pool_rank) * compress_ratio + member] =
              first_token + member;
        }
      }
    }

    // Ensure every lane has consumed the current tile bases before lane 0
    // advances them for the next tile.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      greater_before_tile += tile_total.x;
      equal_before_tile += tile_total.y;
    }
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
