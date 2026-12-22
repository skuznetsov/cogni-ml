#include <metal_stdlib>
using namespace metal;

// One SIMD group, even on a hit: the old box stays in force unless the
// existing motion check selects this candidate. No host reduction.
kernel void tc_window_bounds(device const packed_float3 *x [[buffer(0)]],
                             device float4 *candidate [[buffer(1)]],
                             device uint4 *status [[buffer(2)]],
                             device uint *log [[buffer(3)]],
                             constant uint &n [[buffer(4)]],
                             constant uint &frame [[buffer(5)]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint lanes [[threads_per_simdgroup]]) {
    float3 lo = 1e6f, hi = -1e6f;
    for (uint i = lane; i < n; i += lanes) {
        float3 p = x[i];
        lo = min(lo, p);
        hi = max(hi, p);
    }
    lo = simd_min(lo);
    hi = simd_max(hi);
    if (!lane) {
        float3 span = hi - lo;
        float width = max(span.x, max(span.y, span.z));
        candidate[0] = float4(lo, max(width * 1.00001f, 1e-6f));
        status[0] = uint4(frame == 0, 0, 0, 0);
        log[4*frame] = 0;
    }
}

// Check the exponent bits even when a pipeline is built with fast math.
inline bool tc_invalid(float3 v) {
    return any((as_type<uint3>(v) & 0x7fffffffu) >= 0x7f800000u);
}

// Store full-step velocity, not the leapfrog half-step. Reuse the current
// force for the next kick. A failed step can never publish a later success.
kernel void tc_window_advance(device packed_float3 *x [[buffer(0)]],
                              device packed_float3 *v [[buffer(1)]],
                              device const float *mass [[buffer(2)]],
                              device const float4 *out [[buffer(3)]],
                              device const uint4 *counts [[buffer(4)]],
                              device const uint *status [[buffer(5)]],
                              device atomic_uint *log [[buffer(6)]],
                              device float *history [[buffer(7)]],
                              constant uint &n [[buffer(8)]],
                              constant uint &frame [[buffer(9)]],
                              constant uint &steps [[buffer(10)]],
                              constant float &dt [[buffer(11)]],
                              uint i [[thread_position_in_grid]]) {
    if (!i) {
        atomic_store_explicit(log + 4*frame + 1, status[0], memory_order_relaxed); // rebuild
        atomic_store_explicit(log + 4*frame + 2, status[1], memory_order_relaxed); // rewalk
        atomic_store_explicit(log + 4*frame + 3, status[3], memory_order_relaxed); // replay
    }
    uint4 c = counts[i];
    float4 fe = out[i];
    uint error = c.w ? 1u : 0u;
    if (c.z != n-1 || c.x > n-1 || c.y > n-1-c.x) error |= 2u;
    if (tc_invalid(fe.xyz) || (as_type<uint>(fe.w) & 0x7fffffffu) >= 0x7f800000u) error |= 4u;

    float3 p = x[i], velocity = v[i];
    float3 kick = (0.5f * dt / mass[i]) * fe.xyz;
    if (frame) velocity += kick;
    if (tc_invalid(velocity)) error |= 8u;
    device float *row = history + frame * (10*n);
    ((device packed_float3 *)row)[i] = p;
    ((device packed_float3 *)(row + 3*n))[i] = velocity;
    ((device packed_float3 *)(row + 6*n))[i] = fe.xyz;
    row[9*n + i] = fe.w;

    if (frame != steps) {
        velocity += kick;
        p += dt * velocity;
        if (tc_invalid(velocity) || tc_invalid(p) || any(abs(p) > 1e6f)) error |= 8u;
        // Keep coordinates safe for all subsequent Morton key calculations
        // even if this invocation has already invalidated the whole window.
        if (!(error & 8u)) {
            x[i] = p;
            v[i] = velocity;
        }
    }
    if (error) atomic_fetch_or_explicit(log + 4*frame, error, memory_order_relaxed);
}
