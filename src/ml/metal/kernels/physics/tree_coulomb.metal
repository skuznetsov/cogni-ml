#include <metal_stdlib>
using namespace metal;

// Dense Morton tree, level order. Raw signed moments about geometric centers
// (not centers of charge): cancellation and neutral cells never divide by Q.
struct TCNode {
    float4 center_q;
    packed_float3 dipole;
    uint lo;
    packed_float3 diagonal;
    uint hi;
    packed_float3 cross_terms; // xy, xz, yz
    float width2;
};

inline uint tc_key(float3 x, float4 box, uint depth) {
    uint side = 1u << depth;
    uint3 p = uint3(clamp((x - box.xyz) * (float(side) / box.w), 0.0f, float(side - 1)));
    uint h = 0;
    for (uint k = 0; k < depth; ++k) {
        h |= ((p.x & 1u) | ((p.y & 1u) << 1) | ((p.z & 1u) << 2)) << (3*k);
        p >>= 1;
    }
    return h;
}

kernel void tc_histogram(device const packed_float3 *x [[buffer(0)]],
                         constant float4 &box [[buffer(1)]],
                         device atomic_uint *bins [[buffer(2)]],
                         device uint *keys [[buffer(3)]],
                         constant uint &depth [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    uint key = tc_key(x[i], box, depth);
    keys[i] = key;
    atomic_fetch_add_explicit(bins + key, 1u, memory_order_relaxed);
}

kernel void tc_scatter(device const uint *keys [[buffer(0)]],
                       device atomic_uint *bins [[buffer(1)]],
                       device const uint *blocks [[buffer(2)]],
                       device uint *ids [[buffer(3)]],
                       device uint *ranks [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    uint h = keys[i];
    uint rank = blocks[h >> 6] + atomic_fetch_add_explicit(bins + h, 1u, memory_order_relaxed);
    ids[rank] = i;
    ranks[i] = rank;
}

inline float3 tc_outer(float3 a, float3 b) {
    return a.xxy * b.yzz;
}

kernel void tc_moments(device const packed_float3 *x [[buffer(0)]],
                       device const float *charges [[buffer(1)]],
                       constant float4 &box [[buffer(2)]],
                       device const uint *bins [[buffer(3)]],
                       device const uint *blocks [[buffer(4)]],
                       device const uint *ids [[buffer(5)]],
                       device TCNode *nodes [[buffer(6)]],
                       constant uint &level [[buffer(7)]],
                       constant uint &depth [[buffer(8)]],
                       uint h [[thread_position_in_grid]]) {
    uint node = ((1u << (3*level)) - 1u)/7u + h;
    uint3 p = 0;
    for (uint k = 0; k < level; ++k) {
        uint code = h >> (3*k);
        p |= (uint3(code, code >> 1, code >> 2) & 1u) << k;
    }
    float width = box.w / float(1u << level);
    float3 center = box.xyz + (float3(p) + 0.5f) * width;
    float q = 0;
    float3 dip = 0, diag = 0, off = 0;
    uint lo, hi;
    if (level == depth) {
        // Scatter advanced each exclusive cursor to its local end.
        lo = h ? blocks[(h-1) >> 6] + bins[h-1] : 0;
        hi = blocks[h >> 6] + bins[h];
        for (uint k = lo; k < hi; ++k) {
            uint id = ids[k];
            float charge = charges[id];
            float3 d = float3(x[id]) - center;
            q += charge;
            dip += charge*d;
            diag += charge*d*d;
            off += charge*tc_outer(d,d);
        }
    } else {
        uint first = 8*node + 1;
        lo = nodes[first].lo;
        hi = nodes[first+7].hi;
        for (uint k = first; k < first+8; ++k) {
            TCNode child = nodes[k];
            if (child.lo == child.hi) continue;
            float3 d = child.center_q.xyz - center;
            float charge = child.center_q.w;
            float3 m = child.dipole;
            q += charge;
            dip += m + charge*d;
            diag += float3(child.diagonal) + (2*m + charge*d)*d;
            off += float3(child.cross_terms) + tc_outer(m,d) + tc_outer(d,m + charge*d);
        }
    }
    nodes[node] = TCNode{float4(center,q), packed_float3(dip), lo, packed_float3(diag),
                         hi, packed_float3(off), width*width};
}

// xyz = electric field, w = potential, through second order in source offset.
// d = target - center, M = sum(q * offset * offset^T).
inline float4 tc_field(TCNode cell, float3 d, float r2) {
    float3 diag = cell.diagonal, off = cell.cross_terms, p = cell.dipole;
    float3 md = diag*d + off.xxy*d.yxx + off.yzz*d.zzy;
    float tr = diag.x + diag.y + diag.z;
    float s = dot(d,p), u = 0.5f * (3*dot(d,md) - tr*r2);
    float v = rsqrt(r2), v2 = v*v;
    float phi = v * (cell.center_q.w + v2*(s + v2*u));
    float3 field = v*v2 * ((cell.center_q.w + v2*(3*s + 5*v2*u))*d - p - v2*(3*md - tr*d));
    return float4(field,phi);
}

inline float4 tc_pair(float3 d, float product, uint j, uint lo, uint hi,
                      device const uint2 *exceptions, thread uint &error) {
    for (uint k = lo; k < hi; ++k) {
        if (exceptions[k].x == j) {
            product = as_type<float>(exceptions[k].y);
            break;
        }
    }
    if (product == 0) return 0;
    float r2 = dot(d,d);
    if (r2 == 0) {
        error = 1;
        return 0;
    }
    float v = rsqrt(r2);
    return (product*v) * float4(d*(v*v), 1.0f);
}

inline void tc_add(thread float4 &sum, thread float4 &correction, float4 value) {
    float4 y = value - correction;
    float4 next = sum + y;
    correction = (next - sum) - y;
    sum = next;
}

constant float tc_k = 138.93545764438198f;

// Independent all-source traversal: one SIMD group per target, no pair array.
kernel void tc_direct(device const packed_float3 *x [[buffer(0)]],
                      device const float *q [[buffer(1)]],
                      device const uint *offsets [[buffer(2)]],
                      device const uint2 *exceptions [[buffer(3)]],
                      device float4 *out [[buffer(4)]],
                      device uint4 *counts [[buffer(5)]],
                      constant uint &n [[buffer(6)]],
                      constant uint &base [[buffer(7)]],
                      uint local_id [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint lanes [[threads_per_simdgroup]]) {
    uint i = base + local_id;
    float4 sum = 0, correction = 0;
    uint error = 0, pairs = 0;
    for (uint j = lane; j < n; j += lanes) {
        if (j == i) continue;
        tc_add(sum, correction, tc_pair(float3(x[i])-float3(x[j]), q[i]*q[j], j,
                                        offsets[i], offsets[i+1], exceptions, error));
        ++pairs;
    }
    sum = simd_sum(sum);
    error = simd_max(error);
    pairs = simd_sum(pairs);
    if (lane == 0) {
        out[i] = tc_k*sum;
        counts[i] = uint4(pairs,0,pairs,error);
    }
}

kernel void tc_walk(device const packed_float3 *x [[buffer(0)]],
                    device const float *q [[buffer(1)]],
                    device const uint *offsets [[buffer(2)]],
                    device const uint2 *exceptions [[buffer(3)]],
                    device float4 *out [[buffer(4)]],
                    device uint4 *counts [[buffer(5)]],
                    device const uint *ids [[buffer(6)]],
                    device const uint *ranks [[buffer(7)]],
                    device const TCNode *nodes [[buffer(8)]],
                    constant uint &first_leaf [[buffer(9)]],
                    constant float &theta2 [[buffer(10)]],
                    constant uint &base [[buffer(11)]],
                    uint local_id [[thread_position_in_grid]]) {
    uint rank = base + local_id;
    uint i = ids[rank], lo = offsets[i], hi = offsets[i+1];
    float3 target = x[i];
    float4 sum = 0, correction = 0;
    uint node = 0, pairs = 0, cells = 0, represented = 0, error = 0;
    for (;;) {
        TCNode cell = nodes[node];
        if (cell.lo != cell.hi) {
            float3 d = target - cell.center_q.xyz;
            float r2 = dot(d,d);
            // A singleton is cheaper and more accurate as an exact pair,
            // even if reached well above the leaves.
            bool singleton = cell.hi - cell.lo == 1;
            bool accept = !singleton && cell.width2 < theta2*r2 && (rank < cell.lo || rank >= cell.hi);
            if (accept) {
                for (uint k = lo; k < hi; ++k) {
                    uint partner = ranks[exceptions[k].x];
                    if (partner >= cell.lo && partner < cell.hi) { accept = false; break; }
                }
            }
            if (accept) {
                tc_add(sum, correction, q[i]*tc_field(cell,d,r2));
                ++cells;
                represented += cell.hi - cell.lo;
            } else if (!singleton && node < first_leaf) {
                node = node*8 + 1;
                continue;
            } else {
                for (uint k = cell.lo; k < cell.hi; ++k) {
                    uint j = ids[k];
                    if (i == j) continue;
                    tc_add(sum, correction, tc_pair(target-float3(x[j]), q[i]*q[j], j,
                                                    lo, hi, exceptions, error));
                    ++pairs;
                    ++represented;
                }
            }
        }
        // Stackless preorder: climb out of finished octets, then visit a sibling.
        while (node && (node & 7u) == 0u) node = (node-1) >> 3;
        if (!node) break;
        ++node;
    }
    out[i] = tc_k*sum;
    counts[i] = uint4(pairs,cells,represented,error);
}
