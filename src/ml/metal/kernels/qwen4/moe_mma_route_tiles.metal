#include <metal_stdlib>
using namespace metal;

// One lane scans one expert. The order within each tile is token-major and
// every selected route goes to exactly one tile. The indirect grids let both
// projections consume these descriptors without a round trip to the host.
kernel void qwen4_moe_mma_route_tiles(
    device const uint* ids [[buffer(0)]],
    device uint* descriptors [[buffer(1)]],
    device uint* dispatches [[buffer(2)]],
    constant uint3& params [[buffer(3)]],
    uint expert [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint tile_count;
    if (expert == 0u) atomic_store_explicit(&tile_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint routes = params.x;
    constexpr uint width = 32u;
    const uint stride = width + 2u;
    uint count = 0u;
    device uint* tile = descriptors;
    for (uint route = 0u; route < routes; ++route) {
        if (ids[route] != expert) continue;
        if (count == 0u) {
            const uint index = atomic_fetch_add_explicit(&tile_count, 1u, memory_order_relaxed);
            tile = descriptors + index * stride;
            tile[0] = expert;
        }
        tile[2u + count++] = route;
        if (count == width) {
            tile[1] = count;
            count = 0u;
        }
    }
    if (count != 0u) {
        tile[1] = count;
        for (uint row = count; row < width; ++row) tile[2u + row] = 0u;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (expert == 0u) {
        const uint tiles = atomic_load_explicit(&tile_count, memory_order_relaxed);
        dispatches[0] = params.y;
        dispatches[1] = tiles;
        dispatches[2] = 1u;
        dispatches[3] = params.z;
        dispatches[4] = tiles;
        dispatches[5] = 1u;
    }
}
