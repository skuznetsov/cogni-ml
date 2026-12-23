
// Sparse targets retain their original near spans. For dense targets,
// write sparse runs followed by dense tiles. Symmetric evaluation needs
// the upper triangle; target-owned SIMD sums need both orientations.
template<bool Write>
inline uint2 tc_split_queue(device const uint *keys, device const uint *ids,
                            device const TCNode *nodes, device const uint *dense,
                            device const uint2 *ranges, device uint2 *entries,
                            uint level_base, uint lower, uint count, uint tiles) {
    uint runs = 0, pairs = 0;
    for (uint p = 0; p < count; ++p) {
        uint2 span = ranges[p];
        uint begin = span.x;
        for (uint b = span.x; b < span.y; ) {
            uint next = nodes[level_base+keys[ids[b]]].hi;
            if (dense[b]) {
                if (begin < b) {
                    if (Write) entries[runs] = uint2(begin,b);
                    ++runs;
                }
                begin = next;
                if (b >= lower) {
                    if (Write) entries[tiles+pairs] = uint2(b,next);
                    ++pairs;
                }
            }
            b = next;
        }
        if (begin < span.y) {
            if (Write) entries[runs] = uint2(begin,span.y);
            ++runs;
        }
    }
    return uint2(runs,pairs);
}

kernel void tc_queue_build(device const uint *status [[buffer(0)]],
                           device const uint *keys [[buffer(1)]],
                           device const uint *ids [[buffer(2)]],
                           device const TCNode *nodes [[buffer(3)]],
                           device const TCLocal *fields [[buffer(4)]],
                           device const uint2 *ranges [[buffer(5)]],
                           device const uint *dense [[buffer(6)]],
                           device uint4 *heads [[buffer(7)]],
                           device uint2 *entries [[buffer(8)]],
                           device atomic_uint *stats [[buffer(9)]],
                           constant uint &depth [[buffer(10)]],
                           constant uint &capacity [[buffer(11)]],
                           constant uint &limit [[buffer(12)]],
                           constant uint &directed [[buffer(13)]],
                           uint key [[thread_position_in_grid]]) {
    if (!status[0]) return;
    uint base = tc_first(depth), leaf = base+key, first = nodes[leaf].lo;
    if (first == nodes[leaf].hi || !dense[first]) return;
    uint count = fields[leaf].near_count, slot = min(key,first);
    if (count <= capacity) {
        device const uint2 *input = ranges+slot*capacity;
        uint lower = directed ? 0 : first;
        uint2 size = tc_split_queue<false>(keys,ids,nodes,dense,input,entries,base,lower,count,0);
        uint total = size.x+size.y;
        uint offset = atomic_load_explicit(stats+2,memory_order_relaxed);
        while (total <= limit-offset) {
            if (atomic_compare_exchange_weak_explicit(stats+2,&offset,offset+total,
                                                      memory_order_relaxed,memory_order_relaxed)) {
                tc_split_queue<true>(keys,ids,nodes,dense,input,entries+offset,base,lower,count,size.x);
                heads[slot] = uint4(offset,size,0);
                atomic_fetch_add_explicit(stats+3,size.x,memory_order_relaxed);
                atomic_fetch_add_explicit(stats+4,size.y,memory_order_relaxed);
                atomic_fetch_add_explicit(stats+6,1u,memory_order_relaxed);
                return;
            }
        }
    }
    // Never publish a partial queue. Both consumers can split the original
    // ranges themselves (including an uncached walk for range overflow).
    heads[slot] = uint4(~0u,0,0,0);
    atomic_fetch_add_explicit(stats+5,1u,memory_order_relaxed);
}

// Independent groups stride through one dense leaf's source tiles. Each
// owns a separate force/energy stripe; only integer diagnostics are shared.
// Even lanes without a target broadcast sources from wider leaves.
#ifndef TC_DENSE_GROUPS
#define TC_DENSE_GROUPS 1
#endif
kernel void tc_queued_simd(device const float4 *sources [[buffer(0)]],
                         constant uint &end_rank [[buffer(1)]],
                         device const uint *offsets [[buffer(2)]],
                         device const uint2 *exceptions [[buffer(3)]],
                         device float4 *partial [[buffer(4)]],
#if TC_DENSE_GROUPS == 1
                         device uint *tallies [[buffer(5)]],
#else
                         device atomic_uint *tallies [[buffer(5)]],
#endif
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
                         constant uint &stripes [[buffer(16)]],
                         device const uint4 *crossings [[buffer(17)]],
                         constant uint &indexed [[buffer(18)]],
                         device const uint *dense [[buffer(19)]],
                         constant uint &minimum [[buffer(20)]],
                         device const uint4 *heads [[buffer(21)]],
                         device const uint2 *entries [[buffer(22)]],
#ifdef TC_DENSE_ADAPTIVE
                         device uint *active_parts [[buffer(23)]],
#endif
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint part = group % TC_DENSE_GROUPS;
    uint block = base+(group/TC_DENSE_GROUPS)*minimum, last = min(block+minimum,end_rank)-1;
    if (!dense[last]) return;
    uint key = keys[ids[last]], level = tc_first(depth), leaf = level+key;
    uint first = nodes[leaf].lo, width = nodes[leaf].hi-first;
    if (first < block) return;
    uint slot = min(key,first);
    uint4 head = heads[slot];
    bool queued = head.x != ~0u;
    // An overflow recovers the full original list once, not once per part.
    uint stride = TC_DENSE_GROUPS;
#ifdef TC_DENSE_ADAPTIVE
    // One group per 32 source tiles, rounded up. Each eligible leaf has
    // at least 16 ranks, so the flags never overlap a neighboring leaf.
    stride = queued ? min(stride, (head.z+31u)/32u) : 1u;
    if (lane == 0) active_parts[first+part] = uint(part < stride);
    if (part >= stride) return;
#else
    if (queued ? part >= head.z : part != 0) return;
#endif
    uint count = queued ? head.z : fields[leaf].near_count;
    uint start = queued ? head.x+head.y : slot*capacity;
    bool rewalk = !queued && count > capacity;
    if (queued) ranges = entries;

    uint rank = first+lane, safe = first+min(lane,width-1);
    uint i = ids[safe], lo = offsets[i], hi = offsets[i+1];
    uint4 excluded = uint4(~0u);
    bool simple = hi-lo <= 4;
    if (simple) {
        for (uint e = lo; e < hi; ++e) {
            uint2 ex = exceptions[e];
            simple = simple && as_type<float>(ex.y) == 0.0f;
            excluded[e-lo] = ranks[ex.x];
        }
    }
    bool fast = simd_all(simple), has_exclusions = simd_any(lo != hi);
    float4 x = sources[safe], sum = 0, correction = 0;
    uint pairs = 0, error = 0;
    TCWalk walk = {1,1};
    for (uint p = part; rewalk || p < count; p += queued ? stride : 1u) {
        uint2 span;
        if (rewalk) {
            span = tc_rewalk_near(walk,key,depth,theta2,nodes,ids,ranks,offsets,exceptions,crossings,indexed);
            if (!span.y) break;
        } else span = ranges[start+p];
        // On overflow the unsplit list may also contain sparse leaves.
        for (uint b = span.x; b < span.y; ) {
            uint next = queued ? span.y : nodes[level+keys[ids[b]]].hi;
            if (queued || dense[b]) {
                uint n = next-b;
                float4 source = lane < n ? sources[b+lane] : float4(0);
                uint id = !fast && lane < n ? ids[b+lane] : 0;
                for (uint t = 0; t < n; ++t) {
                    float4 y = simd_broadcast(source,ushort(t));
                    uint j = fast ? 0 : simd_broadcast(id,ushort(t));
                    uint k = b+t;
                    if (lane >= width || k == rank) continue;
                    float product = fast && has_exclusions && any(uint4(k) == excluded) ? 0.0f : x.w*y.w;
                    tc_add(sum,correction,tc_pair(x.xyz-y.xyz,product,j,lo,fast ? lo : hi,exceptions,error));
                    ++pairs;
                }
            }
            b = next;
        }
    }
    if (lane < width) {
        partial[rank*stripes+1+part] = sum;
#if TC_DENSE_GROUPS == 1
        tallies[4*rank] = pairs;
        if (error) tallies[4*rank+2] = error;
#else
        atomic_fetch_add_explicit(tallies+4*rank,pairs,memory_order_relaxed);
        if (error) atomic_store_explicit(tallies+4*rank+2,error,memory_order_relaxed);
#endif
    }
}

// Compile a second specialization of the same evaluation and reduction.
#define TC_QUEUED 1
#define tc_hybrid_clear tc_queued_clear
#define tc_hybrid_direct tc_queued_direct
#define tc_hybrid tc_queued
