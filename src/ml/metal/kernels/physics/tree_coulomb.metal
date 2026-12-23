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

// A hit keeps the entire last build partition, including its extrema. Test
// every displacement before any thread may replace the reference or box.
kernel void tc_check_motion(device const packed_float3 *x [[buffer(0)]],
                            device const packed_float3 *reference [[buffer(1)]],
                            device atomic_uint *status [[buffer(2)]],
                            constant float &skin2 [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (atomic_load_explicit(status, memory_order_relaxed)) return;
    float3 d = float3(x[i]) - float3(reference[i]);
    if (dot(d,d) >= skin2) atomic_store_explicit(status, 1u, memory_order_relaxed);
}

kernel void tc_save_build(constant float4 &candidate [[buffer(0)]],
                          device float4 *box [[buffer(1)]],
                          device const uint *status [[buffer(2)]],
                          device const packed_float3 *x [[buffer(3)]],
                          device packed_float3 *reference [[buffer(4)]],
                          uint i [[thread_position_in_grid]]) {
    if (!status[0]) return;
    if (!i) box[0] = candidate;
    reference[i] = x[i];
}

kernel void tc_histogram(device const packed_float3 *x [[buffer(0)]],
                         constant float4 &box [[buffer(1)]],
                         device atomic_uint *bins [[buffer(2)]],
                         device uint *keys [[buffer(3)]],
                         constant uint &depth [[buffer(4)]],
                         device const uint *status [[buffer(5)]],
                         uint i [[thread_position_in_grid]]) {
    if (!status[0]) return;
    uint key = tc_key(x[i], box, depth);
    keys[i] = key;
    atomic_fetch_add_explicit(bins + key, 1u, memory_order_relaxed);
}

kernel void tc_scatter(device const uint *keys [[buffer(0)]],
                       device atomic_uint *bins [[buffer(1)]],
                       device const uint *blocks [[buffer(2)]],
                       device uint *ids [[buffer(3)]],
                       device uint *ranks [[buffer(4)]],
                       device const uint *status [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    if (!status[0]) return;
    uint h = keys[i];
    uint rank = blocks[h >> 6] + atomic_fetch_add_explicit(bins + h, 1u, memory_order_relaxed);
    ids[rank] = i;
    ranks[i] = rank;
}

// Refresh even on a list hit: only the permutation is cached, not the state.
kernel void tc_pack(device const packed_float3 *x [[buffer(0)]],
                    device const float *q [[buffer(1)]],
                    device const uint *ids [[buffer(2)]],
                    device float4 *sources [[buffer(3)]],
                    uint rank [[thread_position_in_grid]]) {
    uint i = ids[rank];
    sources[rank] = float4(float3(x[i]),q[i]);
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
                       constant float &padding [[buffer(9)]],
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
                         hi, packed_float3(off), (width+padding)*(width+padding)};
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

// Mutual tree. Each occupied target cell gathers one polynomial from its
// same-level partners. Both orientations use the same acceptance decision
// and expansion in a-b (atom offsets relative to the two cell centers).
// There is one writer per cell, then one per site. No force atomics.
struct TCLocal {
    float4 field_phi;
    packed_float3 linear_diag, linear_off;
    packed_float3 xxx, xxy, xxz; // cyclic triples: xxy/yyz/zzx, xxz/yyx/zzy
    float xyz;
    uint cells, represented, near_count;
};
static_assert(sizeof(TCLocal) == 96, "TCLocal host stride");

inline uint tc_first(uint level) {
    return ((1u << (3*level)) - 1u)/7u;
}

// Both offsets vary: the support of a-b spans twice the cell width.
// The padded geometry, unlike the moments, is invariant across skin hits.
inline bool tc_far(device const TCNode *nodes, uint a, uint b, float theta2) {
    float3 d = nodes[a].center_q.xyz - nodes[b].center_q.xyz;
    return 4*nodes[b].width2 < theta2*dot(d,d);
}

// One SIMD group per cell. Record only same-level partners that could
// be accepted as far. Zero is never a walk destination. A fifth distinct
// destination marks the row for the original exact scan, not truncation.
kernel void tc_exception_index(device const TCNode *nodes [[buffer(0)]],
                               device const uint *keys [[buffer(1)]],
                               device const uint *ids [[buffer(2)]],
                               device const uint *offsets [[buffer(3)]],
                               device const uint2 *exceptions [[buffer(4)]],
                               device uint4 *crossings [[buffer(5)]],
                               device const uint *status [[buffer(6)]],
                               constant uint &depth [[buffer(7)]],
                               constant float &theta2 [[buffer(8)]],
                               uint a [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint lanes [[threads_per_simdgroup]]) {
    if (!status[0] || !a) return;
    // tc_first(l) <= a < tc_first(l+1).
    uint level = (31u - clz(7u*a + 1u)) / 3u;
    uint first = tc_first(level), shift = 3u*(depth-level);
    uint4 row = 0;
    uint count = 0;
    for (uint p = nodes[a].lo + lane; p < nodes[a].hi && count <= 4; p += lanes) {
        uint i = ids[p];
        for (uint k = offsets[i]; k < offsets[i+1]; ++k) {
            uint b = first + (keys[exceptions[k].x] >> shift);
            if (a == b || !tc_far(nodes,a,b,theta2) || any(row == b)) continue;
            if (count == 4) {
                row = uint4(~0u);
                ++count;
                break;
            }
            row[count++] = b;
        }
    }
    // Merge the lane-local sets, largest key first. Zero terminates
    // the common empty case after just one reduction.
    uint4 merged = 0;
    for (uint n = 0; n <= 4; ++n) {
        uint b = simd_max(max(max(row.x,row.y),max(row.z,row.w)));
        if (!b) break;
        if (n == 4 || b == ~0u) {
            merged = uint4(~0u);
            break;
        }
        merged[n] = b;
        row = select(row, uint4(0), row == b);
    }
    if (!lane) crossings[a] = merged;
}

// Exceptions are stored in both orientations. Open a whole pair of cells
// if even one replacement crosses it, not just the two endpoint walks.
inline bool tc_crosses(uint2 a, uint2 b, device const uint *ids,
                       device const uint *ranks, device const uint *offsets,
                       device const uint2 *exceptions) {
    if (b.y-b.x < a.y-a.x) { uint2 t = a; a = b; b = t; }
    for (uint p = a.x; p < a.y; ++p) {
        uint i = ids[p];
        for (uint k = offsets[i]; k < offsets[i+1]; ++k) {
            uint j = ranks[exceptions[k].x];
            if (j >= b.x && j < b.y) return true;
        }
    }
    return false;
}

struct TCWalk { uint node, level; };

// Return the next nonempty source at the requested level whose ancestors
// were all opened. The target descends in lockstep along its Morton path.
inline uint tc_next(thread TCWalk &walk, uint key, uint level, float theta2,
                    device const TCNode *nodes, device const uint *ids,
                    device const uint *ranks, device const uint *offsets,
                    device const uint2 *exceptions, device const uint4 *crossings,
                    uint indexed, thread bool &far_pair) {
    while (walk.node) {
        uint k = walk.node, l = walk.level;
        uint lo = nodes[k].lo, hi = nodes[k].hi;
        if (lo != hi) {
            uint a = tc_first(l) + (key >> (3*(level-l)));
            far_pair = tc_far(nodes,a,k,theta2);
            if (far_pair && offsets[nodes[0].hi] != 0) {
                uint4 row = indexed ? crossings[a] : uint4(~0u);
                far_pair = row.x != ~0u ? !any(row == k)
                    : !tc_crosses(uint2(nodes[a].lo,nodes[a].hi), uint2(lo,hi),
                                  ids,ranks,offsets,exceptions);
            }
            if (!far_pair && l < level) {
                walk = TCWalk{8*k+1,l+1};
                continue;
            }
        }
        while (walk.node && (walk.node & 7u) == 0u) {
            walk.node = (walk.node-1) >> 3;
            --walk.level;
        }
        if (walk.node) ++walk.node;
        if (lo != hi && l == level) return k;
    }
    return 0;
}

// Expand F(R+a-b) to total degree two. The constant term includes all
// signed source moments, the linear term Q and P, the quadratic only Q.
// L is symmetric; H = (1/2) Hessian(F) is fully symmetric (10 entries).
inline void tc_translate(thread TCLocal &t, TCNode source, float3 r) {
    float r2 = dot(r,r), v = rsqrt(r2), v2 = v*v, v3 = v2*v;
    float q = source.center_q.w;
    float3 p = source.dipole;
    float s = dot(r,p)*v2;
    float c = 3*v2*v3, w = c*(q+5*s);
    t.field_phi += tc_field(source,r,r2);
    t.linear_diag = float3(t.linear_diag) + (q+3*s)*v3 + (2*c*p-w*r)*r;
    t.linear_off = float3(t.linear_off) + c*(tc_outer(r,p)+tc_outer(p,r)) - w*tc_outer(r,r);
    float z = -0.5f*q*c;
    float3 m = 5*v2*r*r;
    t.xxx = float3(t.xxx) + z*(3-m)*r;
    t.xxy = float3(t.xxy) + z*(1-m)*r.yzx;
    t.xxz = float3(t.xxz) + z*(1-m)*r.zxy;
    t.xyz -= z*5*v2*r.x*r.y*r.z;
    t.cells++;
    t.represented += source.hi-source.lo;
}

inline float4 tc_local_field(TCLocal t, float3 a) {
    float3 off = t.linear_off, b = t.xxy, c = t.xxz;
    float3 linear = float3(t.linear_diag)*a + off.xxy*a.yxx + off.yzz*a.zzy;
    float3 h = float3(t.xxx)*a*a + 2*a*(b*a.yzx+c*a.zxy)
             + b.zxy*a.zxy*a.zxy + c.yzx*a.yzx*a.yzx + 2*t.xyz*a.yzx*a.zxy;
    // A directed site potential omits the pure source cubic. Double the
    // pure target cubic instead: the reciprocal half-sum contains each
    // cubic exactly once, including mixed terms, without third moments.
    return float4(t.field_phi.xyz + linear + h,
                  t.field_phi.w - dot(a,t.field_phi.xyz + 0.5f*linear + (2.0f/3.0f)*h));
}

// Each word holds the absolute block number and a 16-bit occupancy
// mask. Even the last node at depth 6 fits in 15 block bits. Holes
// cost no extra words; replay set bits in the original Morton order.

kernel void tc_cell_fields(device const TCNode *nodes [[buffer(0)]],
                           device const uint *ids [[buffer(1)]],
                           device const uint *ranks [[buffer(2)]],
                           device const uint *offsets [[buffer(3)]],
                           device const uint2 *exceptions [[buffer(4)]],
                           device TCLocal *fields [[buffer(5)]],
                           device uint2 *ranges [[buffer(6)]],
                           constant uint &level [[buffer(7)]],
                           constant uint &depth [[buffer(8)]],
                           constant float &theta2 [[buffer(9)]],
                           constant uint &capacity [[buffer(10)]],
                           device uint *far_blocks [[buffer(11)]],
                           device uint *far_counts [[buffer(12)]],
                           device atomic_uint *status [[buffer(13)]],
                           constant uint &far_capacity [[buffer(14)]],
                           constant uint &level_offset [[buffer(15)]],
                           device const uint4 *crossings [[buffer(17)]],
                           constant uint &indexed [[buffer(18)]],
                           uint key [[thread_position_in_grid]]) {
    uint a = tc_first(level)+key;
    if (nodes[a].lo == nodes[a].hi) return;
    TCLocal t = {};
    // Both the Morton key and first rank strictly increase over occupied
    // leaves, so their minimum indexes a unique slot below min(n,leaves).
    uint base = min(key,nodes[a].lo)*capacity;
    uint slot = level_offset + min(key,nodes[a].lo);
    uint start = slot*far_capacity;
    bool build = atomic_load_explicit(status, memory_order_relaxed) != 0;
    if (!build) {
        uint n = far_counts[slot];
        if (n <= far_capacity) {
            t.near_count = fields[a].near_count;
            for (uint i = 0; i < n; ++i) {
                uint word = far_blocks[start+i], mask = word & 0xffffu;
                while (mask) {
                    uint b = ((word >> 16) << 4) + ctz(mask);
                    tc_translate(t,nodes[b],nodes[a].center_q.xyz - nodes[b].center_q.xyz);
                    mask &= mask-1;
                }
            }
            fields[a] = t;
            atomic_fetch_add_explicit(status+3, 1u, memory_order_relaxed);
            return;
        }
        // Overflow is local to one target. Repeat its exact padded walk.
        atomic_fetch_add_explicit(status+1, 1u, memory_order_relaxed);
    }
    uint blocks = 0, word = 0;
    TCWalk walk = {1,1};
    bool far_pair = false;
    uint2 span = 0;
    while (uint b = tc_next(walk,key,level,theta2,nodes,ids,ranks,offsets,exceptions,crossings,indexed,far_pair)) {
        if (far_pair) {
            tc_translate(t,nodes[b],nodes[a].center_q.xyz - nodes[b].center_q.xyz);
            if (far_capacity && build && blocks <= far_capacity) {
                if (!blocks || (b >> 4) != (word >> 16)) {
                    if (blocks) far_blocks[start+blocks-1] = word;
                    word = (b >> 4) << 16;
                    ++blocks;
                }
                word |= 1u << (b & 15);
            }
        } else if (level == depth) {
            // Morton neighbors often occupy consecutive ranks. Empty
            // cells do not split a range; an intervening far cell must.
            if (t.near_count && span.y == nodes[b].lo) {
                span.y = nodes[b].hi;
            } else {
                if (t.near_count && t.near_count <= capacity)
                    ranges[base+t.near_count-1] = span;
                span = uint2(nodes[b].lo,nodes[b].hi);
                ++t.near_count;
            }
        }
    }
    if (t.near_count && t.near_count <= capacity) ranges[base+t.near_count-1] = span;
    if (far_capacity && build) {
        if (blocks && blocks <= far_capacity) far_blocks[start+blocks-1] = word;
        far_counts[slot] = blocks;
    }
    fields[a] = t;
}

// Overflow replays only geometry, not the far sums. Never truncate a list.
inline uint2 tc_rewalk_near(thread TCWalk &walk, uint key, uint depth, float theta2,
                            device const TCNode *nodes, device const uint *ids,
                            device const uint *ranks, device const uint *offsets,
                            device const uint2 *exceptions, device const uint4 *crossings, uint indexed) {
    bool far_pair = false;
    uint b;
    do {
        b = tc_next(walk,key,depth,theta2,nodes,ids,ranks,offsets,exceptions,crossings,indexed,far_pair);
    } while (b && far_pair);
    return b ? uint2(nodes[b].lo,nodes[b].hi) : uint2(0);
}

inline void tc_finish_mutual(float4 sum, uint pairs, uint error, uint lane,
                             uint i, uint leaf, float3 target, float charge,
                             device const TCNode *nodes, device const TCLocal *fields,
                             device float4 *out, device uint4 *counts) {
    sum = simd_sum(sum);
    pairs = simd_sum(pairs);
    error = simd_max(error);
    if (lane == 0) {
        float4 correction = 0;
        uint cells = 0, represented = 0;
        for (uint k = leaf; k >= tc_first(2); k = (k-1) >> 3) {
            TCLocal t = fields[k];
            tc_add(sum,correction,charge*tc_local_field(t,target-nodes[k].center_q.xyz));
            cells += t.cells;
            represented += t.represented;
        }
        out[i] = tc_k*sum;
        counts[i] = uint4(pairs,cells,represented+pairs,error);
    }
}

kernel void tc_mutual(device const packed_float3 *x [[buffer(0)]],
                      device const float *q [[buffer(1)]],
                      device const uint *offsets [[buffer(2)]],
                      device const uint2 *exceptions [[buffer(3)]],
                      device float4 *out [[buffer(4)]],
                      device uint4 *counts [[buffer(5)]],
                      device const uint *ids [[buffer(6)]],
                      device const uint *ranks [[buffer(7)]],
                      device const TCNode *nodes [[buffer(8)]],
                      constant uint &depth [[buffer(9)]],
                      constant float &theta2 [[buffer(10)]],
                      constant uint &base [[buffer(11)]],
                      device const uint *keys [[buffer(12)]],
                      device const TCLocal *fields [[buffer(13)]],
                      device const uint2 *ranges [[buffer(14)]],
                      constant uint &capacity [[buffer(15)]],
                      device const uint4 *crossings [[buffer(17)]],
                      constant uint &indexed [[buffer(18)]],
                      uint local_id [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint lanes [[threads_per_simdgroup]]) {
    uint i = ids[base+local_id], key = keys[i], leaf = tc_first(depth)+key;
    float3 target = x[i];
    float4 sum = 0, correction = 0;
    uint pairs = 0, error = 0;
    uint count = fields[leaf].near_count, start = min(key,nodes[leaf].lo)*capacity;
    TCWalk walk = {1,1};
    for (uint p = 0; ; ++p) {
        uint2 span;
        if (count <= capacity) {
            if (p == count) break;
            span = ranges[start+p];
        } else {
            span = tc_rewalk_near(walk,key,depth,theta2,nodes,ids,ranks,offsets,exceptions,crossings,indexed);
            if (!span.y) break;
        }
        for (uint k = span.x+lane; k < span.y; k += lanes) {
            uint j = ids[k];
            if (i == j) continue;
            tc_add(sum,correction,tc_pair(target-float3(x[j]),q[i]*q[j],j,
                                         offsets[i],offsets[i+1],exceptions,error));
            ++pairs;
        }
    }
    tc_finish_mutual(sum,pairs,error,lane,i,leaf,target,q[i],nodes,fields,out,counts);
}

// Excluded pairs still count towards coverage. A zero product contributes
// exactly zero, including at coincident sites; never evaluate its distance.
template<bool Filter>
inline void tc_rank_pair(uint k, uint rank, uint4 excluded, float4 target,
                         device const float4 *sources, device const uint2 *exceptions,
                         thread float4 &sum, thread float4 &correction,
                         thread uint &pairs, thread uint &error) {
    if (k == rank) return;
    ++pairs;
    float4 s = sources[k];
    float product = Filter && any(uint4(k) == excluded) ? 0.0f : target.w*s.w;
    tc_add(sum,correction,tc_pair(target.xyz-s.xyz,product,0,0,0,exceptions,error));
}

// Compile out the four rank comparisons on targets without overrides.
template<bool Filter>
inline void tc_span_packets(uint strategy, uint start, uint count, uint lane, uint lanes,
                            uint rank, uint4 excluded, float4 target,
                            device const uint2 *ranges, device const float4 *sources,
                            device const uint2 *exceptions,
                            thread float4 &sum, thread float4 &correction,
                            thread uint &pairs, thread uint &error) {
    uint pending = 0, held = 0;
    for (uint p = 0; p < count; p += lanes) {
        uint valid = min(lanes,count-p);
        uint2 owned = lane < valid ? ranges[start+p+lane] : uint2(0);
        for (uint r = 0; r < valid; ++r) {
            uint2 span = simd_broadcast(owned,ushort(r));
            if (strategy == 3) {
                for (uint k = span.x+lane; k < span.y; k += lanes)
                    tc_rank_pair<Filter>(k,rank,excluded,target,sources,exceptions,sum,correction,pairs,error);
                continue;
            }
            // The low pending lanes retain one source rank each.
            // Append this span, drain full packets, keep the tail.
            // Disjoint ranges never imply processing the gap.
            uint total = pending + (span.y-span.x);
            uint full = total - total%lanes;
            uint u = lane;
            for (; u < full; u += lanes) {
                uint k = u < pending ? held : span.x + (u-pending);
                tc_rank_pair<Filter>(k,rank,excluded,target,sources,exceptions,sum,correction,pairs,error);
            }
            if (u >= pending) held = span.x + (u-pending);
            pending = total-full;
        }
    }
    if (lane < pending)
        tc_rank_pair<Filter>(held,rank,excluded,target,sources,exceptions,sum,correction,pairs,error);
}

// One SIMD group per target. A full group of co-leaf targets can load a
// source tile once; unlike the Morton rank, exception IDs never move.
kernel void tc_mutual_packed(device const float4 *sources [[buffer(0)]],
                             constant uint &end_rank [[buffer(1)]],
                             device const uint *offsets [[buffer(2)]],
                             device const uint2 *exceptions [[buffer(3)]],
                             device float4 *out [[buffer(4)]],
                             device uint4 *counts [[buffer(5)]],
                             device const uint *ids [[buffer(6)]],
                             device const uint *ranks [[buffer(7)]],
                             device const TCNode *nodes [[buffer(8)]],
                             constant uint &depth [[buffer(9)]],
                             constant float &theta2 [[buffer(10)]],
                             constant uint &base [[buffer(11)]],
                             device const uint *keys [[buffer(12)]],
                             device const TCLocal *fields [[buffer(13)]],
                             device const uint2 *ranges [[buffer(14)]],
                             constant uint &capacity [[buffer(15)]],
                             constant uint &strategy [[buffer(16)]],
                             device const uint4 *crossings [[buffer(17)]],
                             constant uint &indexed [[buffer(18)]],
                             threadgroup float4 *tile [[threadgroup(0)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint threads [[threads_per_threadgroup]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint lanes [[threads_per_simdgroup]]) {
    uint targets = threads/lanes, first = base + group*targets, rank = first+sg;
    // Decide sharing from the FIRST rank only. No partial or mixed group,
    // nor any overflow walk, can reach a threadgroup barrier.
    uint first_leaf = tc_first(depth)+keys[ids[first]];
    bool share = strategy == 1 && targets > 1 && first+targets <= end_rank &&
                 first+targets <= nodes[first_leaf].hi && fields[first_leaf].near_count <= capacity;
    if (rank >= end_rank) return;
    uint i = ids[rank], key = keys[i], leaf = tc_first(depth)+key;
    uint lo = offsets[i], hi = offsets[i+1];
    float4 target = sources[rank], sum = 0, correction = 0;
    uint pairs = 0, error = 0;
    uint count = fields[leaf].near_count, start = min(key,nodes[leaf].lo)*capacity;
    // Rank lookup is valid for the lifetime of this Morton permutation.
    // Larger exception sets and any nonzero override use the literal walk.
    if (strategy >= 3 && count <= capacity && hi-lo <= 4) {
        uint4 excluded = uint4(~0u);
        bool zero_only = true;
        for (uint e = lo; e < hi; ++e) {
            uint2 ex = exceptions[e];
            zero_only = zero_only && as_type<float>(ex.y) == 0.0f;
            excluded[e-lo] = ranks[ex.x];
        }
        if (zero_only) {
            if (lo == hi)
                tc_span_packets<false>(strategy,start,count,lane,lanes,rank,excluded,target,
                                       ranges,sources,exceptions,sum,correction,pairs,error);
            else
                tc_span_packets<true>(strategy,start,count,lane,lanes,rank,excluded,target,
                                      ranges,sources,exceptions,sum,correction,pairs,error);
            tc_finish_mutual(sum,pairs,error,lane,i,leaf,target.xyz,target.w,nodes,fields,out,counts);
            return;
        }
    }
    // Fetch a block of span descriptors coalesced, one per lane. Broadcast
    // each span in the original order, without a separate device load per
    // short run. No cross-SIMD barriers: all lanes of one target agree on
    // count, strategy and exception range. Keep the original overflow walk.
    if (strategy == 2 && count <= capacity && lo == hi) {
        for (uint p = 0; p < count; p += lanes) {
            uint valid = min(lanes,count-p);
            uint2 owned = lane < valid ? ranges[start+p+lane] : uint2(0);
            for (uint r = 0; r < valid; ++r) {
                uint2 span = simd_broadcast(owned,ushort(r));
                for (uint k = span.x+lane; k < span.y; k += lanes) {
                    if (rank == k) continue;
                    float4 s = sources[k];
                    tc_add(sum,correction,tc_pair(target.xyz-s.xyz,target.w*s.w,
                                                  0,0,0,exceptions,error));
                    ++pairs;
                }
            }
        }
        tc_finish_mutual(sum,pairs,error,lane,i,leaf,target.xyz,target.w,nodes,fields,out,counts);
        return;
    }
    TCWalk walk = {1,1};
    for (uint p = 0; ; ++p) {
        uint2 span;
        if (count <= capacity) {
            if (p == count) break;
            span = ranges[start+p];
        } else {
            span = tc_rewalk_near(walk,key,depth,theta2,nodes,ids,ranks,offsets,exceptions,crossings,indexed);
            if (!span.y) break;
        }
        // Only stage complete tiles. Stride is a multiple of SIMD width,
        // preserving each lane's original summation order through the tail.
        if (share) {
            while (span.y-span.x >= threads) {
                tile[tid] = sources[span.x+tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k = lane; k < threads; k += lanes) {
                    uint j = span.x+k;
                    if (rank == j) continue;
                    float4 s = tile[k];
                    tc_add(sum,correction,tc_pair(target.xyz-s.xyz,target.w*s.w,
                                                  lo == hi ? 0u : ids[j],lo,hi,exceptions,error));
                    ++pairs;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                span.x += threads;
            }
        }
        for (uint k = span.x+lane; k < span.y; k += lanes) {
            if (rank == k) continue;
            float4 s = sources[k];
            tc_add(sum,correction,tc_pair(target.xyz-s.xyz,target.w*s.w,
                                          lo == hi ? 0u : ids[k],lo,hi,exceptions,error));
            ++pairs;
        }
    }
    tc_finish_mutual(sum,pairs,error,lane,i,leaf,target.xyz,target.w,nodes,fields,out,counts);
}
