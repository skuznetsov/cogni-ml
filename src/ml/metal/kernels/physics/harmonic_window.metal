#include <metal_stdlib>
using namespace metal;

// All launches use dispatchThreads with the exact edge or atom count.
// Read a single coordinate snapshot. Each producer owns its float4 (F, U).
kernel void physics_bonds(device const packed_float3 *x [[buffer(0)]],
                          device const uint2 *ends [[buffer(1)]],
                          device const float2 *params [[buffer(2)]],
                          device float4 *edge [[buffer(3)]],
                          device atomic_uint *singular [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    uint2 pair = ends[i];
    float3 d = float3(x[pair.y]) - float3(x[pair.x]);
    float r = length(d);
    if (!(r > 0.0f)) {
        atomic_store_explicit(singular, 1u, memory_order_relaxed);
        edge[i] = 0.0f;
        return;
    }
    float excess = r - params[i].x;
    float tension = params[i].y * excess;
    edge[i] = float4(d * (tension / r), 0.5f * tension * excess);
}

kernel void physics_tether(device const packed_float3 *x [[buffer(0)]],
                           constant float4 &target [[buffer(1)]],
                           constant uint &atom [[buffer(2)]],
                           device float4 *external [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    float3 d = i == atom ? target.xyz - float3(x[i]) : float3(0.0f);
    external[i] = float4(target.w * d, 0.5f * target.w * dot(d, d));
}

// Signed one-based incidence IDs. Count each bond energy exactly once.
kernel void physics_gather(device const float4 *edge [[buffer(0)]],
                           device const float4 *external [[buffer(1)]],
                           device const uint *offset [[buffer(2)]],
                           device const int *ids [[buffer(3)]],
                           device float4 *result [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    float4 sum = external[i];
    for (uint j = offset[i]; j < offset[i+1]; ++j) {
        int id = ids[j];
        float4 term = edge[abs(id) - 1];
        sum += id > 0 ? term : float4(-term.xyz, 0.0f);
    }
    result[i] = sum;
}

// B-A-O-A; coeff = (half step / mass, thermal noise scale).
kernel void physics_baoa(device packed_float3 *x [[buffer(0)]],
                         device packed_float3 *v [[buffer(1)]],
                         device const float4 *force [[buffer(2)]],
                         device const float2 *coeff [[buffer(3)]],
                         device const packed_float3 *noise [[buffer(4)]],
                         device const uint *step [[buffer(5)]],
                         constant float &half_dt [[buffer(6)]],
                         constant float &decay [[buffer(7)]],
                         uint i [[thread_position_in_grid]],
                         uint n [[threads_per_grid]]) {
    float3 before = float3(v[i]) + coeff[i].x * force[i].xyz;
    float3 after = decay * before + coeff[i].y * float3(noise[step[0] * n + i]);
    x[i] = float3(x[i]) + half_dt * (before + after);
    v[i] = after;
}

// Final B uses freshly gathered forces; advance the tape only here.
kernel void physics_finish(device packed_float3 *v [[buffer(0)]],
                           device const float4 *force [[buffer(1)]],
                           device const float2 *coeff [[buffer(2)]],
                           device uint *step [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    v[i] = float3(v[i]) + coeff[i].x * force[i].xyz;
    if (i == 0) ++step[0];
}
