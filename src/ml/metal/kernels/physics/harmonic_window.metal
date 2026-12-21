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

// For a-b-c the angle is between u = a-b and v = c-b. Scatter into
// private slots, not atom accumulators; shared vertices need no atomics.
kernel void physics_angles(device const packed_float3 *x [[buffer(0)]],
                           device const uint *triplets [[buffer(1)]],
                           device const float2 *params [[buffer(2)]],
                           device float4 *out [[buffer(3)]],
                           device atomic_uint *singular [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    uint j = 3 * i;
    float3 b = float3(x[triplets[j+1]]);
    float3 u = float3(x[triplets[j]]) - b;
    float3 v = float3(x[triplets[j+2]]) - b;
    float3 normal = cross(u, v);
    float uu = dot(u, u), vv = dot(v, v), nn = dot(normal, normal);
    // No regularization of the potential: reject an undefined plane.
    if (!(uu > 0.0f && vv > 0.0f && nn > 1e-12f * uu * vv)) {
        atomic_store_explicit(singular, 1u, memory_order_relaxed);
        out[j] = out[j+1] = out[j+2] = float4(0.0f);
        return;
    }
    float area = sqrt(nn);
    float excess = atan2(area, dot(u, v)) - params[i].x;
    float torque = params[i].y * excess;
    float3 axis = normal / area;
    float3 fa = cross(axis, u) * (torque / uu);
    float3 fc = cross(v, axis) * (torque / vv);
    out[j]   = float4(fa, 0.5f * torque * excess);
    out[j+1] = float4(-(fa + fc), 0.0f);
    out[j+2] = float4(fc, 0.0f);
}

// Ordered periodic torsion: cis is zero. Keep each Fourier term separate
// even when several terms share the same quartet.
kernel void physics_torsions(device const packed_float3 *x [[buffer(0)]],
                             device const uint4 *quartets [[buffer(1)]],
                             device const packed_float3 *params [[buffer(2)]],
                             device float4 *out [[buffer(3)]],
                             device atomic_uint *singular [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
    uint4 ids = quartets[i];
    float3 u = float3(x[ids.y]) - float3(x[ids.x]);
    float3 v = float3(x[ids.z]) - float3(x[ids.y]);
    float3 w = float3(x[ids.w]) - float3(x[ids.z]);
    float3 p = cross(u, v), q = cross(v, w);
    float vv = dot(v, v), pp = dot(p, p), qq = dot(q, q);
    uint j = 4 * i;
    if (!(vv > 0.0f && pp > 1e-12f * vv * dot(u, u) && qq > 1e-12f * vv * dot(w, w))) {
        atomic_store_explicit(singular, 1u, memory_order_relaxed);
        out[j] = out[j+1] = out[j+2] = out[j+3] = float4(0.0f);
        return;
    }
    float length_v = sqrt(vv);
    float theta = atan2(length_v * dot(p, w), dot(p, q));
    float3 t = float3(params[i]); // periodicity, phase in radians, k in kJ/mol
    float arg = t.x * theta - t.y;
    float torque = t.x * t.z * sin(arg); // -dU/dtheta
    float3 fa = p * (-length_v * torque / pp);
    float3 fd = q * (length_v * torque / qq);
    // Motion of the shared axis contributes opposite forces to b and c.
    float3 transfer = (dot(u, v) * fa - dot(w, v) * fd) / vv;
    out[j]   = float4(fa, t.z * (1.0f + cos(arg)));
    out[j+1] = float4(-fa - transfer, 0.0f);
    out[j+2] = float4(transfer - fd, 0.0f);
    out[j+3] = float4(fd, 0.0f);
}

// NoCutoff. One entry per unordered pair, with exceptions already substituted.
// d points from a to b, so F_a = d * (dU/dr) / r. Never soften overlaps.
kernel void physics_nonbonded(device const packed_float3 *x [[buffer(0)]],
                              device const uint2 *ends [[buffer(1)]],
                              device const packed_float3 *params [[buffer(2)]],
                              device float4 *out [[buffer(3)]],
                              device atomic_uint *singular [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
    float3 t = float3(params[i]); // Coulomb coefficient, sigma, 4 epsilon
    if (t.x == 0.0f && t.z == 0.0f) {
        out[i] = 0.0f;
        return;
    }
    uint2 pair = ends[i];
    float3 d = float3(x[pair.y]) - float3(x[pair.x]);
    float r2 = dot(d, d);
    if (!(r2 > 0.0f)) {
        atomic_store_explicit(singular, 1u, memory_order_relaxed);
        out[i] = 0.0f;
        return;
    }
    float coulomb = t.x * rsqrt(r2);
    float s2 = t.z == 0.0f ? 0.0f : t.y * t.y / r2;
    float s6 = s2 * s2 * s2;
    float lj6 = t.z * s6;
    float radial = (6.0f * lj6 * (1.0f - 2.0f * s6) - coulomb) / r2;
    out[i] = float4(d * radial, coulomb + lj6 * (s6 - 1.0f));
}

kernel void physics_tether(device const packed_float3 *x [[buffer(0)]],
                           constant float4 &target [[buffer(1)]],
                           constant uint &atom [[buffer(2)]],
                           device float4 *external [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    float3 d = i == atom ? target.xyz - float3(x[i]) : float3(0.0f);
    external[i] = float4(target.w * d, 0.5f * target.w * dot(d, d));
}

// Signed one-based incidence IDs. Both kinds of pairs mirror a slot (negative ID).
// Only the first positive slot of each interaction carries energy.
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
