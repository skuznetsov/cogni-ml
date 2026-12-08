// Keep the original M32 route descriptors for gate/up. Repack only for down.
kernel void qwen4_moe_mma_repack_down(
    device const uint* source [[buffer(0)]],
    device uint* narrow [[buffer(1)]],
    device uint* wide [[buffer(2)]],
    device uint* dispatches [[buffer(3)]],
    device const packed_uint4* counts [[buffer(4)]],
    constant uint2& columns [[buffer(5)]],
    uint expert [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint narrow_stride = ROUTE_TILE_WIDTH + 2u;
    constexpr uint wide_rows = 2u * ROUTE_TILE_WIDTH;
    constexpr uint wide_stride = wide_rows + 2u;
    threadgroup uint3 tile_prefix[ROUTE_SEGMENTS];
    const uint rows = route_count(uint4(counts[expert]));
    if (expert != 0u && rows == 0u) return;

    const uint limit = expert == 0u ? ROUTE_EXPERTS : expert;
    uint3 totals(0u);
    for (uint e = tid; e < limit; e += ROUTE_THREADS) {
        const uint n = route_count(uint4(counts[e]));
        totals += uint3(route_tile_count(n), route_tile_count(n % wide_rows), n / wide_rows);
    }
    const uint3 reduced = simd_sum(totals);
    if (lane == 0u) tile_prefix[simd] = reduced;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint3 prefix = tile_prefix[0] + tile_prefix[1] + tile_prefix[2] + tile_prefix[3];
    if (expert == 0u && tid == 0u) {
        // Metal still receives a nonempty dispatch for an empty partition.
        if (prefix.y == 0u) narrow[0] = narrow[1] = 0u;
        if (prefix.z == 0u) wide[0] = wide[1] = 0u;
        dispatches[0] = columns.x;
        dispatches[1] = max(prefix.y, 1u);
        dispatches[2] = 1u;
        dispatches[3] = columns.y;
        dispatches[4] = max(prefix.z, 1u);
        dispatches[5] = 1u;
    }

    const uint3 first = expert == 0u ? uint3(0u) : prefix;
    const uint wide_tiles = rows / wide_rows;
    const uint narrow_tiles = route_tile_count(rows % wide_rows);
    for (uint index = tid; index < wide_tiles * wide_stride; index += ROUTE_THREADS) {
        const uint tile = index / wide_stride;
        const uint slot = index % wide_stride;
        const uint base = (first.x + 2u * tile) * narrow_stride;
        uint value;
        if (slot == 0u) {
            value = expert;
        } else if (slot == 1u) {
            value = wide_rows;
        } else {
            value = source[base + slot + (slot >= narrow_stride ? 2u : 0u)];
        }
        wide[first.z * wide_stride + index] = value;
    }
    for (uint index = tid; index < narrow_tiles * narrow_stride; index += ROUTE_THREADS) {
        narrow[first.y * narrow_stride + index] =
            source[(first.x + 2u * wide_tiles) * narrow_stride + index];
    }
}
