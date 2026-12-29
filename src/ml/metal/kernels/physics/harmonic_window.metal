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
                              device const float4 *params [[buffer(2)]],
                              device float4 *out [[buffer(3)]],
                              device atomic_uint *singular [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
    float4 t = params[i]; // Coulomb high, sigma, 4 epsilon, Coulomb low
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
    // Keep the trajectory arithmetic intact; recover coefficient bits only
    // for the observable. Fuse before rounding the product to one float.
    float inv_r = rsqrt(r2);
    float electrostatic = fma(t.x, inv_r, t.w * inv_r);
    out[i] = float4(d * radial, electrostatic + lj6 * (s6 - 1.0f));
}

inline void add_energy(thread float &sum, thread float &loss, float term) {
    float y = term - loss;
    float next = sum + y;
    loss = (next - sum) - y;
    sum = next;
}

// AG-2L CustomGBForce (OBC2, ACE, zero salt). Each lane owns one site.
// I_ij is directed: shielding by j uses i's offset and j's scaled radius.
// Return (I_ij, dI_ij/dr). The upper-limit terms in the derivative cancel;
// the lower-limit term survives only for a site fully inside its neighbour.
inline float2 obc2_integral(float r, float offset, float scaled) {
    float upper = r + scaled;
    if (upper <= offset) return float2(0.0f);
    float lower = max(offset, abs(r - scaled));
    float a = 1.0f / lower, b = 1.0f / upper;
    float diff = b*b - a*a;
    float t = scaled / r;
    float log_term = log(lower / upper) / r;
    float value = 0.5f * (a - b + 0.25f * (r - scaled*t) * diff + 0.5f * log_term);
    float deriv = 0.125f * (1.0f + t*t) * diff - 0.25f * log_term / r;
    if (scaled - r > offset) deriv += a*a;
    return float2(value, deriv);
}

kernel void physics_obc2_radii(device const packed_float3 *x [[buffer(0)]],
                               device const packed_float3 *sites [[buffer(1)]],
                               device float2 *born [[buffer(2)]],
                               device atomic_uint *singular [[buffer(3)]],
                               constant uint &width [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
    float offset = sites[i].y;
    float I = 0.0f;
    uint start = (i / width) * width;
    for (uint j = start; j < start + width; ++j) {
        if (i == j) continue;
        float r = length(float3(x[j]) - float3(x[i]));
        if (!(r > 0.0f)) {
            atomic_store_explicit(singular, 1u, memory_order_relaxed);
            continue;
        }
        I += obc2_integral(r, offset, sites[j].z).x;
    }
    float psi = I * offset;
    float radius = offset + 0.009f;
    float t = tanh(psi * (1.0f + psi * (-0.8f + 4.85f*psi)));
    float invB = 1.0f / offset - t / radius;
    if (!(invB > 0.0f)) atomic_store_explicit(singular, 1u, memory_order_relaxed);
    float B = 1.0f / invB;
    float dB = B*B * (1.0f - t*t) * offset/radius * (1.0f + psi * (-1.6f + 14.55f*psi));
    born[i] = float2(B, dB);
}

// Compute the explicit radial forces at fixed B and the complete dE/dI.
// Pair energy is split between endpoints, but each local derivative is full.
kernel void physics_obc2_energy(device const packed_float3 *x [[buffer(0)]],
                                device const packed_float3 *sites [[buffer(1)]],
                                device const float2 *born [[buffer(2)]],
                                device float *chain [[buffer(3)]],
                                device float4 *out [[buffer(4)]],
                                constant uint &width [[buffer(5)]],
                                uint i [[thread_position_in_grid]]) {
    // CustomGB uses its own literal, distinct from the direct Coulomb term.
    const float prefactor = 138.935485f * (1.0f - 1.0f/78.5f);
    float q = sites[i].x, B = born[i].x, radius = sites[i].y + 0.009f;
    float self_energy = -0.5f * prefactor * q*q / B;
    float ratio = radius / B;
    float cube = ratio * ratio * ratio;
    float surface = 28.3919551f * (radius + 0.14f) * (radius + 0.14f) * cube * cube;
    // Factor the common dielectric and site charge out of the energy
    // sum. The diagonal is the same screened potential at r = 0.
    float potential = q / B, loss = 0.0f;
    float dEdB = -(self_energy + 6.0f * surface) / B;
    float3 force = 0.0f;
    uint start = (i / width) * width;
    for (uint j = start; j < start + width; ++j) {
        if (i == j) continue;
        float3 d = float3(x[j]) - float3(x[i]);
        float r2 = dot(d, d), product = B * born[j].x;
        float u = 0.25f * r2 / product, atten = exp(-u);
        float f2 = r2 + product * atten;
        float pair = prefactor * q * sites[j].x * rsqrt(f2);
        float grad = pair / f2;
        add_energy(potential, loss, sites[j].x * rsqrt(f2));
        force += d * (grad * (1.0f - 0.25f * atten));
        dEdB += 0.5f * grad * born[j].x * atten * (1.0f + u);
    }
    chain[i] = dEdB * born[i].y;
    out[i] = float4(force, surface - 0.5f * prefactor * q * potential);
}

// Both directed shielding integrals change when a pair moves. Unlike the
// direct nonbonded channel, this pass has no topological exclusions.
kernel void physics_obc2_chain(device const packed_float3 *x [[buffer(0)]],
                               device const packed_float3 *sites [[buffer(1)]],
                               device const float *chain [[buffer(2)]],
                               device float4 *out [[buffer(3)]],
                               constant uint &width [[buffer(4)]],
                               uint i [[thread_position_in_grid]]) {
    float3 force = 0.0f;
    uint start = (i / width) * width;
    for (uint j = start; j < start + width; ++j) {
        if (i == j) continue;
        float3 d = float3(x[j]) - float3(x[i]);
        float r = length(d);
        if (!(r > 0.0f)) continue; // already flagged in the radii pass
        float ij = obc2_integral(r, sites[i].y, sites[j].z).y;
        float ji = obc2_integral(r, sites[j].y, sites[i].z).y;
        force += d * ((chain[i]*ij + chain[j]*ji) / r);
    }
    out[i] += float4(force, 0.0f);
}

kernel void physics_tether(device const packed_float3 *x [[buffer(0)]],
                           constant float4 &target [[buffer(1)]],
                           constant uint &atom [[buffer(2)]],
                           device float4 *external [[buffer(3)]],
                           constant uint &width [[buffer(4)]],
                           uint i [[thread_position_in_grid]]) {
    float3 d = i % width == atom ? target.xyz - float3(x[i]) : float3(0.0f);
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
    float3 force = external[i].xyz;
    float energy = external[i].w, loss = 0.0f;
    for (uint j = offset[i]; j < offset[i+1]; ++j) {
        int id = ids[j];
        float4 term = edge[abs(id) - 1];
        force += id > 0 ? term.xyz : -term.xyz;
        if (id > 0) add_energy(energy, loss, term.w);
    }
    result[i] = float4(force, energy);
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

// Philox4x32-10 (Salmon et al., SC11). Counter layout is part of the
// replay contract: absolute step low/high, atom in replica, replica.
inline uint4 physics_philox(uint4 c, uint2 key) {
    const uint2 multiplier(0xD2511F53u, 0xCD9E8D57u);
    for (uint round = 0; round < 10; ++round) {
        uint2 lo = c.xz * multiplier;
        uint2 hi = mulhi(c.xz, multiplier);
        c = uint4(hi.y ^ c.y ^ key.x, lo.y, hi.x ^ c.w ^ key.y, lo.x);
        key += uint2(0x9E3779B9u, 0xBB67AE85u);
    }
    return c;
}

inline float3 physics_innovation(uint4 params, uint step, uint i, uint lane_atoms) {
    uint low = params.z + step;
    uint high = params.w + uint(low < params.z);
    uint4 bits = physics_philox(uint4(low, high, i % lane_atoms, i / lane_atoms), params.xy);
    // Midpoints of 23-bit bins are exact float32 values strictly inside (0,1).
    float4 uniform = (float4(bits >> 9u) + 0.5f) * 0x1p-23f;
    float2 r = sqrt(-2.0f * log(uniform.xz));
    float2 a = 6.283185307179586f * uniform.yw;
    return float3(r.x * cos(a.x), r.x * sin(a.x), r.y * cos(a.y));
}

kernel void physics_baoa_philox(device packed_float3 *x [[buffer(0)]],
                                device packed_float3 *v [[buffer(1)]],
                                device const float4 *force [[buffer(2)]],
                                device const float2 *coeff [[buffer(3)]],
                                device const uint4 *params [[buffer(4)]],
                                device const uint *step [[buffer(5)]],
                                constant float &half_dt [[buffer(6)]],
                                constant float &decay [[buffer(7)]],
                                constant uint &lane_atoms [[buffer(8)]],
                                uint i [[thread_position_in_grid]]) {
    float3 noise = physics_innovation(params[0], step[0], i, lane_atoms);
    float3 before = float3(v[i]) + coeff[i].x * force[i].xyz;
    float3 after = decay * before + coeff[i].y * noise;
    x[i] = float3(x[i]) + half_dt * (before + after);
    v[i] = after;
}

// Final B uses freshly gathered forces; advance the cursor only here.
kernel void physics_finish(device packed_float3 *v [[buffer(0)]],
                           device const float4 *force [[buffer(1)]],
                           device const float2 *coeff [[buffer(2)]],
                           device uint *step [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    v[i] = float3(v[i]) + coeff[i].x * force[i].xyz;
    if (i == 0) ++step[0];
}

// Snapshot only after the final B. The cursor is the completed step count.
kernel void physics_window_checkpoint(device const packed_float3 *x [[buffer(0)]],
                                      device const packed_float3 *v [[buffer(1)]],
                                      device const float4 *f [[buffer(2)]],
                                      device packed_float3 *xs [[buffer(3)]],
                                      device packed_float3 *vs [[buffer(4)]],
                                      device float4 *fs [[buffer(5)]],
                                      device const uint *step [[buffer(6)]],
                                      constant uint &every [[buffer(7)]],
                                      uint i [[thread_position_in_grid]],
                                      uint n [[threads_per_grid]]) {
    uint slot = step[0] / every - 1;
    uint index = slot * n + i;
    xs[index] = x[i];
    vs[index] = v[i];
    fs[index] = f[i];
}
