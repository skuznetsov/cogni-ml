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

// Each thread owns two pools for one causal row. The independent float4
// accumulators visit dimensions in ascending order, matching the production
// tiled scorer's FP32 order for each dot. Incomplete row/pool cells are left
// untouched so the caller's invalid-score sentinel remains intact.
kernel void qwen4_qsa_score_sparse_tiled_2p_4x128(
    device const float *index_query [[buffer(0)]],
    device const float *pooled_keys [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant uint &first_count [[buffer(3)]],
    constant uint &max_pool_count [[buffer(4)]],
    constant uint &rows [[buffer(5)]],
    constant uint &compress_ratio [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint dim = 128u;
  constexpr uint pools = 16u;
  constexpr uint threads = 128u;
  constexpr uint pools_per_thread = 2u;
  constexpr uint thread_pool_span = pools / pools_per_thread;
  constexpr uint rows_per_group = threads / thread_pool_span;
  static_assert(dim * (pools + 1u) * sizeof(float) <= 16u * 1024u,
                "threadgroup footprint under shader validation");
  threadgroup float keys[dim][pools + 1u];

  const uint pool_base = group.x * pools;
  for (uint i = tid; i < pools * dim; i += threads) {
    const uint local_pool = i / dim;
    const uint d = i % dim;
    const uint slot = pool_base + local_pool;
    keys[d][local_pool] = slot < max_pool_count
        ? pooled_keys[size_t(slot) * dim + d]
        : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint row = group.y * rows_per_group + tid / thread_pool_span;
  if (row >= rows) return;

  const uint local_pool = tid % thread_pool_span;
  const uint pool0 = pool_base + local_pool;
  const uint pool1 = pool0 + thread_pool_span;
  const uint pool_count = min(max_pool_count, (first_count + row) / compress_ratio);
  const bool valid0 = pool0 < pool_count;
  const bool valid1 = pool1 < pool_count;
  if (!valid0 && !valid1) return;

  const size_t query_base = size_t(row) * 4u * dim;
  float4 dot0(0.0f);
  float4 dot1(0.0f);
  for (uint d = 0; d < dim; ++d) {
    const float4 q(index_query[query_base + d],
                   index_query[query_base + dim + d],
                   index_query[query_base + 2u * dim + d],
                   index_query[query_base + 3u * dim + d]);
    dot0 += q * keys[d][local_pool];
    dot1 += q * keys[d][local_pool + thread_pool_span];
  }

  if (valid0) {
    float score0 = 0.0f;
    for (uint head = 0; head < 4u; ++head) score0 += max(0.0f, dot0[head]);
    scores[size_t(row) * max_pool_count + pool0] = score0 / sqrt(float(dim));
  }
  if (valid1) {
    float score1 = 0.0f;
    for (uint head = 0; head < 4u; ++head) score1 += max(0.0f, dot1[head]);
    scores[size_t(row) * max_pool_count + pool1] = score1 / sqrt(float(dim));
  }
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

// Wide W1 selection: parallel per-tile histograms, then stable compaction.
constant constexpr uint qwen4_radix_width = 256u;
constant constexpr uint qwen4_radix_threads = 128u;
constant constexpr uint qwen4_radix_simds = 4u;
constant constexpr uint qwen4_radix_tile = 1024u;

kernel void qwen4_qsa_wide_histogram(
    device const float *scores [[buffer(0)]],
    device uint *histogram [[buffer(1)]],
    device const uint *state [[buffer(2)]],
    constant uint &pools [[buffer(3)]],
    constant uint &shift [[buffer(4)]],
    uint block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint counts[qwen4_radix_simds][qwen4_radix_width];
  for (uint bin = tid; bin < qwen4_radix_simds * qwen4_radix_width; bin += qwen4_radix_threads) {
    atomic_store_explicit(&counts[bin / qwen4_radix_width][bin % qwen4_radix_width], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint mask = shift == 24u ? 0u : 0xffffff00u << shift;
  const uint prefix = shift == 24u ? 0u : state[0];
  const uint start = block * qwen4_radix_tile;
  for (uint i = tid; i < qwen4_radix_tile; i += qwen4_radix_threads) {
    const uint pool = start + i;
    const uint key = pool < pools ? qwen4_qsa_sparse_score_key(scores[pool]) : 0u;
    const bool eligible = pool < pools && (key & mask) == prefix;
    const uint digit = eligible ? (key >> shift) & 255u : 256u;

    // Identical scores are common. Combine a uniform SIMD vote before
    // updating the histogram so an all-tied tile cannot serialize 32 atomics.
    if (simd_all(digit == simd_broadcast_first(digit))) {
      if (lane == 0u && eligible) {
        atomic_fetch_add_explicit(&counts[sg][digit], 32u, memory_order_relaxed);
      }
    } else if (eligible) {
      atomic_fetch_add_explicit(&counts[sg][digit], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint bin = tid; bin < qwen4_radix_width; bin += qwen4_radix_threads) {
    uint total = 0u;
    for (uint simd = 0u; simd < qwen4_radix_simds; ++simd) {
      total += atomic_load_explicit(&counts[simd][bin], memory_order_relaxed);
    }
    histogram[block * qwen4_radix_width + bin] = total;
  }
}

kernel void qwen4_qsa_wide_radix_cutoff(
    device const uint *histogram [[buffer(0)]],
    device uint *state [[buffer(1)]],
    constant uint &blocks [[buffer(2)]],
    constant uint &top [[buffer(3)]],
    constant uint &shift [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint totals[qwen4_radix_width];
  uint count = 0u;
  for (uint block = 0u; block < blocks; ++block) {
    count += histogram[block * qwen4_radix_width + tid];
  }
  totals[tid] = count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint rank = shift == 24u ? top - 1u : state[1];
    uint digit = 255u;
    while (digit > 0u && rank >= totals[digit]) {
      rank -= totals[digit];
      --digit;
    }
    const uint prefix = shift == 24u ? 0u : state[0];
    state[0] = prefix | (digit << shift);
    state[1] = rank;
  }
}

kernel void qwen4_qsa_wide_count(
    device const float *scores [[buffer(0)]],
    device packed_uint2 *counts [[buffer(1)]],
    device const uint *state [[buffer(2)]],
    constant uint &pools [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint2 totals[qwen4_radix_simds];
  const uint cutoff = state[0];
  const uint start = block * qwen4_radix_tile;
  uint2 local(0u);
  for (uint i = tid; i < qwen4_radix_tile && start + i < pools; i += qwen4_radix_threads) {
    const uint key = qwen4_qsa_sparse_score_key(scores[start + i]);
    local += uint2(key > cutoff, key == cutoff);
  }
  const uint2 sum(simd_sum(local.x), simd_sum(local.y));
  if (lane == 0u) totals[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) counts[block] = packed_uint2(totals[0] + totals[1] + totals[2] + totals[3]);
}

kernel void qwen4_qsa_wide_scatter(
    device const float *scores [[buffer(0)]],
    device const packed_uint2 *counts [[buffer(1)]],
    device const uint *state [[buffer(2)]],
    device uint *selected [[buffer(3)]],
    constant uint &pools [[buffer(4)]],
    constant uint &top [[buffer(5)]],
    constant uint &ratio [[buffer(6)]],
    constant uint &token_count [[buffer(7)]],
    uint block [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint2 preceding[qwen4_radix_simds];
  threadgroup uint2 tile[qwen4_radix_simds];
  uint2 local(0u);
  for (uint i = tid; i < block; i += qwen4_radix_threads) local += uint2(counts[i]);
  const uint2 sum(simd_sum(local.x), simd_sum(local.y));
  if (lane == 0u) preceding[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Counts from all earlier tiles make the write rank global and stable.
  uint2 completed = preceding[0] + preceding[1] + preceding[2] + preceding[3];

  const uint cutoff = state[0];
  const uint ties = state[1] + 1u;
  const uint start = block * qwen4_radix_tile;
  for (uint i = 0u; i < qwen4_radix_tile && start + i < pools; i += qwen4_radix_threads) {
    const uint pool = start + i + tid;
    const uint key = pool < pools ? qwen4_qsa_sparse_score_key(scores[pool]) : 0u;
    const uint greater = pool < pools && key > cutoff;
    const uint equal = pool < pools && key == cutoff;
    const uint2 simd_prefix(simd_prefix_inclusive_sum(greater), simd_prefix_inclusive_sum(equal));
    if (lane == 31u) tile[sg] = simd_prefix;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 prefix = completed + simd_prefix;
    for (uint group = 0u; group < qwen4_radix_simds; ++group) {
      const uint2 count = tile[group];
      if (group < sg) prefix += count;
      completed += count;
    }
    if (greater || (equal && prefix.y <= ties)) {
      const uint rank = prefix.x + min(prefix.y, ties) - 1u;
      for (uint member = 0u; member < ratio; ++member) {
        selected[rank * ratio + member] = pool * ratio + member;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (block == 0u) {
    for (uint member = tid; member < token_count - pools * ratio; member += qwen4_radix_threads) {
      selected[top * ratio + member] = pools * ratio + member;
    }
  }
}
