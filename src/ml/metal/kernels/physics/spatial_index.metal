#include <metal_stdlib>
using namespace metal;

// The host seeds four words: rebuild, candidate total, error bits, active total.
// Atom indices are stable across sorting. No allocation depends on cell occupancy.
struct SpatialSite {
    packed_float3 position;
    uint id;
};

inline float spatial_d2(float3 d) {
    #pragma clang fp contract(off)
    return (d.x * d.x + d.y * d.y) + d.z * d.z;
}

// Only the hash wraps. Coordinates and distances are never periodic. With at
// least four bins per axis, all 27 queried hashes are distinct even at seams.
inline uint spatial_hash(int3 c, uint side) {
    uint3 h = uint3(c) & (side - 1u);
    return (h.z * side + h.y) * side + h.x;
}

kernel void spatial_check(device const packed_float3 *x [[buffer(0)]],
                          device const packed_float3 *ref [[buffer(1)]],
                          device atomic_uint *status [[buffer(2)]],
                          constant float &half_skin2 [[buffer(3)]],
                          constant float &inv_cell [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    float3 p = x[i];
    // The cell edge has 1% headroom; here rounding in the scaled coordinates
    // is well below that margin even at the outer edge of the admitted range.
    if (!all(isfinite(p)) || !all(abs(p * inv_cell) < 8192.0f)) {
        atomic_fetch_or_explicit(status + 2, 2u, memory_order_relaxed);
        return;
    }
    if (!atomic_load_explicit(status, memory_order_relaxed) &&
        spatial_d2(p - float3(ref[i])) >= half_skin2)
        atomic_store_explicit(status, 1u, memory_order_relaxed);
}

kernel void spatial_clear(device uint *bins [[buffer(0)]],
                          device uint *status [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    if (!status[0]) return;
    bins[i] = 0;
    if (i == 0) status[1] = 0;
}

kernel void spatial_histogram(device const packed_float3 *x [[buffer(0)]],
                              device packed_float3 *ref [[buffer(1)]],
                              device const uint *status [[buffer(2)]],
                              device atomic_uint *bins [[buffer(3)]],
                              constant float &inv_cell [[buffer(4)]],
                              constant uint &side [[buffer(5)]],
                              uint i [[thread_position_in_grid]]) {
    if (!status[0] || status[2]) return;
    ref[i] = x[i];
    uint bin = spatial_hash(int3(floor(float3(x[i]) * inv_cell)), side);
    atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
}

// In-place exclusive scan in 64-bin blocks, followed by a small scan of
// block totals. Scatter uses the local offsets as atomic write cursors.
kernel void spatial_scan(device uint *bins [[buffer(0)]],
                         device uint *blocks [[buffer(1)]],
                         device const uint *status [[buffer(2)]],
                         uint block [[thread_position_in_grid]]) {
    if (!status[0] || status[2]) return;
    uint sum = 0;
    for (uint i = 64 * block; i < 64 * (block + 1); ++i) {
        uint n = bins[i];
        bins[i] = sum;
        sum += n;
    }
    blocks[block] = sum;
}

kernel void spatial_scan_blocks(device uint *blocks [[buffer(0)]],
                                device const uint *status [[buffer(1)]],
                                constant uint &size [[buffer(2)]]) {
    if (!status[0] || status[2]) return;
    uint sum = 0;
    for (uint i = 0; i < size; ++i) {
        uint n = blocks[i];
        blocks[i] = sum;
        sum += n;
    }
}

kernel void spatial_scatter(device const packed_float3 *x [[buffer(0)]],
                            device const uint *status [[buffer(1)]],
                            device atomic_uint *bins [[buffer(2)]],
                            device const uint *blocks [[buffer(3)]],
                            device SpatialSite *sites [[buffer(4)]],
                            constant float &inv_cell [[buffer(5)]],
                            constant uint &side [[buffer(6)]],
                            uint i [[thread_position_in_grid]]) {
    if (!status[0] || status[2]) return;
    uint bin = spatial_hash(int3(floor(float3(x[i]) * inv_cell)), side);
    uint dest = blocks[bin >> 6] + atomic_fetch_add_explicit(bins + bin, 1u, memory_order_relaxed);
    sites[dest] = SpatialSite{x[i], i};
}

inline uint spatial_end(device const uint *bins, device const uint *blocks, uint h) {
    return blocks[h >> 6] + bins[h];
}

// Count first, reserving one contiguous span per atom. Only the second
// dispatch may write IDs, after the global capacity check has succeeded.
kernel void spatial_build(device const SpatialSite *sites [[buffer(0)]],
                          device const uint *bins [[buffer(1)]],
                          device const uint *blocks [[buffer(2)]],
                          device atomic_uint *status [[buffer(3)]],
                          device uint2 *rows [[buffer(4)]],
                          device uint *ids [[buffer(5)]],
                          constant float &inv_cell [[buffer(6)]],
                          constant uint &side [[buffer(7)]],
                          constant float &radius2 [[buffer(8)]],
                          constant uint &capacity [[buffer(9)]],
                          constant uint &fill [[buffer(10)]],
                          uint idx [[thread_position_in_grid]]) {
    if (!atomic_load_explicit(status, memory_order_relaxed) ||
        atomic_load_explicit(status + 2, memory_order_relaxed)) return;
    SpatialSite a = sites[idx];
    float3 p = a.position;
    int3 c = int3(floor(p * inv_cell));
    uint start = fill ? rows[a.id].x : 0;
    uint count = 0;
    for (int z = -1; z <= 1; ++z)
    for (int y = -1; y <= 1; ++y)
    for (int x = -1; x <= 1; ++x) {
        uint h = spatial_hash(c + int3(x, y, z), side);
        uint begin = h ? spatial_end(bins, blocks, h - 1) : 0;
        uint end = spatial_end(bins, blocks, h);
        for (uint k = begin; k < end; ++k) {
            SpatialSite b = sites[k];
            if (b.id > a.id && spatial_d2(p - float3(b.position)) <= radius2) {
                if (fill) ids[start + count] = b.id;
                ++count;
            }
        }
    }
    if (!fill) {
        start = atomic_fetch_add_explicit(status + 1, count, memory_order_relaxed);
        // Test before addition so even a wrapped total cannot evade overflow.
        if (start > capacity || count > capacity - start)
            atomic_fetch_or_explicit(status + 2, 1u, memory_order_relaxed);
        rows[a.id] = uint2(start, count);
    }
}

// One SIMD group per row compacts consecutive IDs in parallel. Keep the
// padded list immutable: an inactive neighbor can come back.
kernel void spatial_filter(device const packed_float3 *x [[buffer(0)]],
                           device const uint2 *rows [[buffer(1)]],
                           device const uint *ids [[buffer(2)]],
                           device atomic_uint *status [[buffer(3)]],
                           device uint *active [[buffer(4)]],
                           device uint *counts [[buffer(5)]],
                           constant float &cutoff2 [[buffer(6)]],
                           uint i [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint width [[threads_per_simdgroup]]) {
    if (atomic_load_explicit(status + 2, memory_order_relaxed)) return;
    uint2 row = rows[i];
    float3 p = x[i];
    uint count = 0;
    for (uint base = 0; base < row.y; base += width) {
        uint k = base + lane;
        uint j = 0, keep = 0;
        if (k < row.y) {
            j = ids[row.x + k];
            keep = spatial_d2(p - float3(x[j])) <= cutoff2 ? 1u : 0u;
        }
        uint offset = simd_prefix_exclusive_sum(keep);
        if (keep) active[row.x + count + offset] = j;
        count += simd_sum(keep);
    }
    if (lane == 0) {
        counts[i] = count;
        atomic_fetch_add_explicit(status + 3, count, memory_order_relaxed);
    }
}
