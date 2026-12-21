#include <metal_stdlib>
using namespace metal;

// One thread owns one atom of the new lane. Only the retained prefix of
// the old topology is visible. x contains local birth coordinates on entry;
// v already contains the corresponding thermal birth velocities.
kernel void physics_grow_prefix(device const packed_float3 *old_x [[buffer(0)]],
                                device const packed_float3 *old_v [[buffer(1)]],
                                device packed_float3 *x [[buffer(2)]],
                                device packed_float3 *v [[buffer(3)]],
                                device atomic_uint *bad [[buffer(4)]],
                                constant uint &prev_width [[buffer(5)]],
                                constant uint &width [[buffer(6)]],
                                constant uint &keep [[buffer(7)]],
                                constant uint &ca [[buffer(8)]],
                                constant uint &carbon [[buffer(9)]],
                                constant uint &oxygen [[buffer(10)]],
                                uint i [[thread_position_in_grid]]) {
    uint base = (i / width) * prev_width;
    uint atom = i % width;
    if (atom < keep) {
        x[i] = old_x[base + atom];
        v[i] = old_v[base + atom];
        return;
    }
    float3 origin = old_x[base + carbon];
    float3 alpha = old_x[base + ca];
    float3 axis = origin - alpha;
    float3 normal = cross(alpha - float3(old_x[base + oxygen]), axis);
    if (!(dot(axis, axis) > 1e-12f && dot(normal, normal) > 1e-12f)) {
        atomic_store_explicit(bad, 1u, memory_order_relaxed);
        return;
    }
    float3 u = normalize(axis);
    float3 w = normalize(normal);
    float3 p = x[i];
    x[i] = origin + u * p.x + cross(w, u) * p.y + w * p.z;
}

// Keep boundary observations on the device until the entire chain finishes.
kernel void physics_growth_snapshot(device const packed_float3 *x [[buffer(0)]],
                                    device const packed_float3 *v [[buffer(1)]],
                                    device const float4 *f [[buffer(2)]],
                                    device packed_float3 *x0 [[buffer(3)]],
                                    device packed_float3 *v0 [[buffer(4)]],
                                    device float4 *f0 [[buffer(5)]],
                                    uint i [[thread_position_in_grid]]) {
    x0[i] = x[i];
    v0[i] = v[i];
    f0[i] = f[i];
}
