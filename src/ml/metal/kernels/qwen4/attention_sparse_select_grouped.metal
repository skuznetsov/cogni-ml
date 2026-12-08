#include <metal_stdlib>
using namespace metal;

constant constexpr uint qwen4_grouped_bins = 256u;
constant constexpr uint qwen4_grouped_tile = 1024u;
constant constexpr uint qwen4_grouped_threads = 128u;
constant constexpr uint qwen4_grouped_simds = 4u;

static inline uint qwen4_grouped_score_key(float score) {
  const uint bits = as_type<uint>(score);
  return (bits & 0x7fffffffu) == 0u ? 0u : bits;
}

// Each row/tile computes a private 8-bit histogram. Row is the causal query
// index; pool_count therefore differs across rows and is applied before reads.
kernel void qwen4_qsa_grouped_radix_histogram(
    device const float *scores [[buffer(0)]],
    device uint *histograms [[buffer(1)]],
    device const uint *state [[buffer(2)]],
    constant uint &first_count [[buffer(3)]],
    constant uint &max_pool_count [[buffer(4)]],
    constant uint &top_pool_count [[buffer(5)]],
    constant uint &rows [[buffer(6)]],
    constant uint &compress_ratio [[buffer(7)]],
    constant uint &blocks [[buffer(8)]],
    constant uint &shift [[buffer(9)]],
    uint2 block_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint block = block_row.x;
  const uint row = block_row.y;
  const uint pool_count = min(max_pool_count, (first_count + row) / compress_ratio);
  if (pool_count <= top_pool_count) return;

  threadgroup atomic_uint local_hist[qwen4_grouped_simds][qwen4_grouped_bins];
  for (uint i = tid; i < qwen4_grouped_simds * qwen4_grouped_bins; i += qwen4_grouped_threads) {
    atomic_store_explicit(&local_hist[i / qwen4_grouped_bins][i % qwen4_grouped_bins],
                          0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint mask = shift == 24u ? 0u : 0xffffffffu << (shift + 8u);
  const uint prefix = shift == 24u ? 0u : state[row * 2u];
  const uint start = block * qwen4_grouped_tile;
  for (uint i = tid; i < qwen4_grouped_tile; i += qwen4_grouped_threads) {
    const uint pool = start + i;
    const bool in_row = pool < pool_count;
    const uint key = in_row ? qwen4_grouped_score_key(scores[size_t(row) * max_pool_count + pool]) : 0u;
    const bool eligible = in_row && (key & mask) == prefix;
    const uint digit = eligible ? (key >> shift) & 255u : qwen4_grouped_bins;

    // Avoid serializing a SIMD group's identical keys on an all-tied row.
    if (simd_all(digit == simd_broadcast_first(digit))) {
      if (lane == 0u && eligible) {
        atomic_fetch_add_explicit(&local_hist[sg][digit], 32u, memory_order_relaxed);
      }
    } else if (eligible) {
      atomic_fetch_add_explicit(&local_hist[sg][digit], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t row_histogram_base = (size_t(row) * blocks + block) * qwen4_grouped_bins;
  for (uint bin = tid; bin < qwen4_grouped_bins; bin += qwen4_grouped_threads) {
    uint total = 0u;
    for (uint simd = 0u; simd < qwen4_grouped_simds; ++simd) {
      total += atomic_load_explicit(&local_hist[simd][bin], memory_order_relaxed);
    }
    histograms[row_histogram_base + bin] = total;
  }
}

// One 256-thread group chooses the next score byte for one causal row.
kernel void qwen4_qsa_grouped_radix_cutoff(
    device const uint *histograms [[buffer(0)]],
    device uint *state [[buffer(1)]],
    constant uint &first_count [[buffer(2)]],
    constant uint &max_pool_count [[buffer(3)]],
    constant uint &top_pool_count [[buffer(4)]],
    constant uint &compress_ratio [[buffer(5)]],
    constant uint &blocks [[buffer(6)]],
    constant uint &shift [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint pool_count = min(max_pool_count, (first_count + row) / compress_ratio);
  if (pool_count <= top_pool_count) return;

  threadgroup uint totals[qwen4_grouped_bins];
  uint count = 0u;
  for (uint block = 0u; block < blocks; ++block) {
    const size_t base = (size_t(row) * blocks + block) * qwen4_grouped_bins;
    count += histograms[base + tid];
  }
  totals[tid] = count;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint rank = shift == 24u ? top_pool_count - 1u : state[row * 2u + 1u];
    uint digit = 255u;
    while (digit > 0u && rank >= totals[digit]) {
      rank -= totals[digit];
      --digit;
    }
    const uint prefix = shift == 24u ? 0u : state[row * 2u];
    state[row * 2u] = prefix | (digit << shift);
    state[row * 2u + 1u] = rank;
  }
}

// Count scores above/equal to each row's cutoff in each 1024-pool tile.
kernel void qwen4_qsa_grouped_radix_count(
    device const float *scores [[buffer(0)]],
    device uint2 *counts [[buffer(1)]],
    device const uint *state [[buffer(2)]],
    constant uint &first_count [[buffer(3)]],
    constant uint &max_pool_count [[buffer(4)]],
    constant uint &top_pool_count [[buffer(5)]],
    constant uint &compress_ratio [[buffer(6)]],
    constant uint &blocks [[buffer(7)]],
    uint2 block_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint block = block_row.x;
  const uint row = block_row.y;
  const uint pool_count = min(max_pool_count, (first_count + row) / compress_ratio);
  const bool sparse = pool_count > top_pool_count;
  const uint cutoff = sparse ? state[row * 2u] : 0u;
  const uint start = block * qwen4_grouped_tile;
  uint2 local(0u);
  for (uint i = tid; i < qwen4_grouped_tile && start + i < pool_count; i += qwen4_grouped_threads) {
    const uint pool = start + i;
    if (sparse) {
      const uint key = qwen4_grouped_score_key(scores[size_t(row) * max_pool_count + pool]);
      local += uint2(key > cutoff, key == cutoff);
    } else {
      local += uint2(1u, 0u);
    }
  }

  threadgroup uint2 group_totals[qwen4_grouped_simds];
  const uint2 subtotal(simd_sum(local.x), simd_sum(local.y));
  if (lane == 0u) group_totals[sg] = subtotal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint2 total(0u);
    for (uint simd = 0u; simd < qwen4_grouped_simds; ++simd) total += group_totals[simd];
    counts[size_t(row) * blocks + block] = total;
  }
}

// Stable compaction runs independently for every row/tile. Prefixes are
// row-relative and pool-order-relative, so score ties keep ascending pool IDs.
kernel void qwen4_qsa_grouped_radix_scatter(
    device const float *scores [[buffer(0)]],
    device const uint2 *counts [[buffer(1)]],
    device const uint *state [[buffer(2)]],
    device uint *selected_tokens [[buffer(3)]],
    constant uint &first_count [[buffer(4)]],
    constant uint &max_pool_count [[buffer(5)]],
    constant uint &top_pool_count [[buffer(6)]],
    constant uint &compress_ratio [[buffer(7)]],
    constant uint &blocks [[buffer(8)]],
    uint2 block_row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint block = block_row.x;
  const uint row = block_row.y;
  const uint token_count = first_count + row;
  const uint pool_count = min(max_pool_count, token_count / compress_ratio);
  const bool sparse = pool_count > top_pool_count;
  const uint retained_pool_count = min(pool_count, top_pool_count);
  const uint cutoff = sparse ? state[row * 2u] : 0u;
  uint tie_limit = 0u;
  if (sparse) tie_limit = state[row * 2u + 1u] + 1u;
  const size_t score_row_base = size_t(row) * max_pool_count;
  const uint output_stride = top_pool_count * compress_ratio + compress_ratio - 1u;
  const size_t output_row_base = size_t(row) * output_stride;

  threadgroup uint2 preceding[qwen4_grouped_simds];
  threadgroup uint2 tile_prefixes[qwen4_grouped_simds];
  uint2 local_preceding(0u);
  for (uint previous = tid; previous < block; previous += qwen4_grouped_threads) {
    local_preceding += counts[size_t(row) * blocks + previous];
  }
  const uint2 prior_sum(simd_sum(local_preceding.x), simd_sum(local_preceding.y));
  if (lane == 0u) preceding[sg] = prior_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint2 completed = preceding[0] + preceding[1] + preceding[2] + preceding[3];

  const uint tile_start = block * qwen4_grouped_tile;
  const uint row_tile_end = min(tile_start + qwen4_grouped_tile, pool_count);
  for (uint tile_base = tile_start; tile_base < row_tile_end; tile_base += qwen4_grouped_threads) {
    const uint pool = tile_base + tid;
    uint greater = 0u;
    uint equal = 0u;
    if (pool < pool_count) {
      if (sparse) {
        const uint key = qwen4_grouped_score_key(scores[score_row_base + pool]);
        greater = key > cutoff ? 1u : 0u;
        equal = key == cutoff ? 1u : 0u;
      } else {
        greater = 1u;
      }
    }
    const uint2 within_simd(simd_prefix_inclusive_sum(greater), simd_prefix_inclusive_sum(equal));
    if (lane == 31u) tile_prefixes[sg] = within_simd;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 prefix = completed + within_simd;
    uint2 tile_total(0u);
    for (uint simd = 0u; simd < qwen4_grouped_simds; ++simd) {
      const uint2 count = tile_prefixes[simd];
      if (simd < sg) prefix += count;
      tile_total += count;
    }
    if (pool < pool_count) {
      const uint ties_through_pool = prefix.y;
      const bool selected = !sparse || greater != 0u ||
          (equal != 0u && ties_through_pool <= tie_limit);
      if (selected) {
        const uint selected_through_pool = prefix.x + (sparse ? min(ties_through_pool, tie_limit) : 0u);
        const uint selected_pool_rank = selected_through_pool - 1u;
        const uint first_token = pool * compress_ratio;
        for (uint member = 0u; member < compress_ratio; ++member) {
          selected_tokens[output_row_base + size_t(selected_pool_rank) * compress_ratio + member] =
              first_token + member;
        }
      }
    }

    completed += tile_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (block == 0u) {
    const uint tail_start = pool_count * compress_ratio;
    const uint tail_count = token_count - tail_start;
    const size_t tail_output_start = size_t(retained_pool_count) * compress_ratio;
    for (uint tail_offset = tid; tail_offset < tail_count; tail_offset += qwen4_grouped_threads) {
      selected_tokens[output_row_base + tail_output_start + tail_offset] = tail_start + tail_offset;
    }
  }
}
