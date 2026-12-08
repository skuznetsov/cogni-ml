#include <metal_stdlib>
using namespace metal;

constant constexpr uint ROUTE_THREADS = 128u;
constant constexpr uint ROUTE_SIMD_WIDTH = 32u;
constant constexpr uint ROUTE_SEGMENTS = ROUTE_THREADS / ROUTE_SIMD_WIDTH;
constant constexpr uint ROUTE_EXPERTS = 256u;
constant constexpr uint ROUTE_TILE_WIDTH = 32u;

static inline uint route_segment_size(uint routes) {
    return (routes + ROUTE_SEGMENTS - 1u) / ROUTE_SEGMENTS;
}

static inline uint route_tile_count(uint count) {
    return (count + ROUTE_TILE_WIDTH - 1u) / ROUTE_TILE_WIDTH;
}

// One group per expert; each SIMD group counts a contiguous part of the
// route list so that the next pass can preserve token-major order.
kernel void qwen4_moe_mma_count_routes(
    device const uint* ids [[buffer(0)]],
    device packed_uint4* counts [[buffer(1)]],
    constant uint2& params [[buffer(2)]],
    uint expert [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint routes = params.x;
    const uint tail_routes = params.y;
    if (tail_routes != 0u) {
        // Keep the original tiling for every expert used by the last token.
        bool keep = false;
        for (uint route = routes - tail_routes; route < routes; ++route) {
            keep |= ids[route] == expert;
        }
        if (!keep) {
            if (simd == 0u && lane == 0u) counts[expert] = packed_uint4(0u, 0u, 0u, 0u);
            return;
        }
    }
    threadgroup uint segment_counts[ROUTE_SEGMENTS];
    const uint segment_size = route_segment_size(routes);
    const uint begin = simd * segment_size;
    const uint end = min(begin + segment_size, routes);
    uint matches = 0u;
    for (uint route = begin + lane; route < end; route += ROUTE_SIMD_WIDTH) {
        matches += uint(ids[route] == expert);
    }
    const uint count = simd_sum(matches);
    if (lane == 0u) segment_counts[simd] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0u && lane == 0u) {
        counts[expert] = packed_uint4(segment_counts[0], segment_counts[1], segment_counts[2], segment_counts[3]);
    }
}

static inline uint route_count(uint4 counts) {
    return counts.x + counts.y + counts.z + counts.w;
}

kernel void qwen4_moe_mma_emit_route_tiles(
    device const uint* ids [[buffer(0)]],
    device uint* descriptors [[buffer(1)]],
    device uint* dispatches [[buffer(2)]],
    constant uint3& params [[buffer(3)]],
    device const packed_uint4* counts [[buffer(4)]],
    uint expert [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint tile_prefix[ROUTE_SEGMENTS];
    const uint4 expert_segments = uint4(counts[expert]);
    const uint expert_routes = route_count(expert_segments);
    if (expert != 0u && expert_routes == 0u) return;

    // Expert zero also writes the indirect grids. The other experts only
    // need their exclusive tile prefix.
    const uint limit = expert == 0u ? ROUTE_EXPERTS : expert;
    uint tiles = tid < limit ? route_tile_count(route_count(uint4(counts[tid]))) : 0u;
    if (tid + ROUTE_THREADS < limit) tiles += route_tile_count(route_count(uint4(counts[tid + ROUTE_THREADS])));
    const uint simd_tiles = simd_sum(tiles);
    if (lane == 0u) tile_prefix[simd] = simd_tiles;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint prefix = tile_prefix[0] + tile_prefix[1] + tile_prefix[2] + tile_prefix[3];
    if (expert == 0u && tid == 0u) {
        // Non-finite router logits may leave no valid routes.
        if (prefix == 0u) descriptors[0] = descriptors[1] = 0u;
        dispatches[0] = params.y;
        dispatches[1] = max(prefix, 1u);
        dispatches[2] = 1u;
        dispatches[3] = params.z;
        dispatches[4] = max(prefix, 1u);
        dispatches[5] = 1u;
    }
    if (expert_segments[simd] == 0u) return;

    const uint first_tile = expert == 0u ? 0u : prefix;
    uint rank_base = 0u;
    for (uint segment = 0u; segment < simd; ++segment) rank_base += expert_segments[segment];
    const uint segment_size = route_segment_size(params.x);
    const uint begin = simd * segment_size;
    const uint end = min(begin + segment_size, params.x);
    for (uint start = begin; start < end; start += ROUTE_SIMD_WIDTH) {
        const uint route = start + lane;
        const uint match = uint(route < end && ids[route] == expert);
        const uint rank = rank_base + simd_prefix_exclusive_sum(match);
        rank_base += simd_sum(match);
        if (match == 0u) continue;

        const uint tile_rank = rank / ROUTE_TILE_WIDTH;
        const uint slot = rank % ROUTE_TILE_WIDTH;
        device uint* tile = descriptors + (first_tile + tile_rank) * (ROUTE_TILE_WIDTH + 2u);
        tile[2u + slot] = route;
        if (slot == 0u) {
            const uint rows = min(ROUTE_TILE_WIDTH, expert_routes - rank);
            tile[0] = expert;
            tile[1] = rows;
            for (uint i = rows; i < ROUTE_TILE_WIDTH; ++i) tile[2u + i] = 0u;
        }
    }
}
