
// One routing decision per unordered pair of whole Morton leaves. A flag
// is valid only for the same partition as the near lists. The queued
// specialization can retain it across skin hits.
kernel void tc_hybrid_clear(device float4 *partial [[buffer(0)]],
                            device uint4 *tallies [[buffer(1)]],
                            constant uint &stripes [[buffer(2)]],
                            device const uint *keys [[buffer(3)]],
                            device const uint *ids [[buffer(4)]],
                            device const TCNode *nodes [[buffer(5)]],
                            constant uint &depth [[buffer(6)]],
                            constant uint &minimum [[buffer(7)]],
                            device uint *dense [[buffer(8)]],
#ifdef TC_QUEUED
                            device const uint *status [[buffer(9)]],
                            device uint *stats [[buffer(10)]],
#endif
                            uint rank [[thread_position_in_grid]]) {
    for (uint s = 0; s < stripes; ++s) partial[rank*stripes+s] = 0;
    tallies[rank] = 0;
#ifdef TC_QUEUED
    if (!rank) {
        ++stats[status[0] ? 0 : 1];
        if (status[0]) for (uint j = 2; j < 7; ++j) stats[j] = 0;
    }
    if (!status[0]) return;
#endif
    uint leaf = tc_first(depth)+keys[ids[rank]];
    uint size = nodes[leaf].hi-nodes[leaf].lo;
    dense[rank] = size >= minimum && size <= 32;
}

// One SIMD group per target. A sparse target can take the existing fused
// packet path unchanged. For a dense target, a merged span may include
// both policies, so test the classification at each source rank.
kernel void tc_hybrid_direct(device const float4 *sources [[buffer(0)]],
                         constant uint &end_rank [[buffer(1)]],
                         device const uint *offsets [[buffer(2)]],
                         device const uint2 *exceptions [[buffer(3)]],
                         device atomic_float *partial [[buffer(4)]],
                         device atomic_uint *tallies [[buffer(5)]],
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
#ifdef TC_QUEUED
                         device const uint4 *heads [[buffer(21)]],
                         device const uint2 *entries [[buffer(22)]],
#endif
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint rank = base+group, i = ids[rank], key = keys[i], leaf = tc_first(depth)+key;
    uint count = fields[leaf].near_count, start = min(key,nodes[leaf].lo)*capacity;
    uint lo = offsets[i], hi = offsets[i+1], pairs = 0, error = 0;
    float4 target = sources[rank], sum = 0, correction = 0;
    bool filter_dense = dense[rank] != 0;
    bool rewalk = count > capacity;
#ifdef TC_QUEUED
    if (filter_dense) {
        uint4 head = heads[min(key,nodes[leaf].lo)];
        if (head.x != ~0u) {
            ranges = entries;
            start = head.x;
            count = head.y;
            filter_dense = false;
        }
    }
#endif
    uint4 excluded = uint4(~0u);
    bool simple = hi-lo <= 4;
    if (simple) {
        for (uint e = lo; e < hi; ++e) {
            uint2 ex = exceptions[e];
            simple = simple && as_type<float>(ex.y) == 0.0f;
            excluded[e-lo] = ranks[ex.x];
        }
    }
    if (!filter_dense && simple && !rewalk) {
        if (lo == hi)
            tc_span_packets<false>(4,start,count,lane,32,rank,excluded,target,
                                   ranges,sources,exceptions,sum,correction,pairs,error);
        else
            tc_span_packets<true>(4,start,count,lane,32,rank,excluded,target,
                                  ranges,sources,exceptions,sum,correction,pairs,error);
    } else {
        TCWalk walk = {1,1};
        for (uint p = 0; rewalk || p < count; ++p) {
            uint2 span;
            if (rewalk) {
                span = tc_rewalk_near(walk,key,depth,theta2,nodes,ids,ranks,offsets,exceptions,crossings,indexed);
                if (!span.y) break;
            } else span = ranges[start+p];
            for (uint k = span.x+lane; k < span.y; k += 32) {
                if (k == rank || (filter_dense && dense[k])) continue;
                if (simple) {
                    tc_rank_pair<true>(k,rank,excluded,target,sources,exceptions,sum,correction,pairs,error);
                } else {
                    float4 s = sources[k];
                    tc_add(sum,correction,tc_pair(target.xyz-s.xyz,target.w*s.w,ids[k],lo,hi,exceptions,error));
                    ++pairs;
                }
            }
        }
    }
    sum = simd_sum(sum);
    pairs = simd_sum(pairs);
    error = simd_max(error);
    if (lane == 0) {
        // Stripe zero and word w belong exclusively to this target.
        for (uint c = 0; c < 4; ++c)
            atomic_store_explicit(partial+4*rank*stripes+c,sum[c],memory_order_relaxed);
        atomic_store_explicit(tallies+4*rank+3,pairs,memory_order_relaxed);
        if (error) atomic_store_explicit(tallies+4*rank+2,error,memory_order_relaxed);
    }
}

// One group owns a leaf beginning in this block of 'minimum' ranks.
// A qualifying leaf covers the last rank of its block, so one lookup
// suffices, even when a tile straddles two batches. All control flow
// around the two scratch barriers is uniform across the four SIMD groups.
kernel void tc_hybrid(device const float4 *sources [[buffer(0)]],
                         constant uint &end_rank [[buffer(1)]],
                         device const uint *offsets [[buffer(2)]],
                         device const uint2 *exceptions [[buffer(3)]],
                         device atomic_float *partial [[buffer(4)]],
                         device atomic_uint *tallies [[buffer(5)]],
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
#ifdef TC_QUEUED
                         device const uint4 *heads [[buffer(21)]],
                         device const uint2 *entries [[buffer(22)]],
#endif
                         threadgroup float4 *columns [[threadgroup(0)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint block = base+group*minimum, last = min(block+minimum,end_rank)-1;
    if (!dense[last]) return;
    uint key = keys[ids[last]], leaf = tc_first(depth)+key, first = nodes[leaf].lo;
    if (first < block) return;
    uint width = nodes[leaf].hi-first;
    uint count = fields[leaf].near_count, start = min(key,first)*capacity;
    bool rewalk = count > capacity, queued = false;
#ifdef TC_QUEUED
    uint4 head = heads[min(key,first)];
    if (head.x != ~0u) {
        ranges = entries;
        start = head.x+head.y;
        count = head.z;
        queued = true;
    }
#endif
    uint i = ids[first+min(lane,width-1)], error = 0, owned_count = 0;
    uint2 csr = uint2(offsets[i],offsets[i+1]);
    float4 x = sources[first+min(lane,width-1)], owned = 0, compensation = 0;
    TCWalk walk = {1,1};
    for (uint p = 0; rewalk || p < count; ++p) {
        uint2 span;
        if (rewalk) {
            span = tc_rewalk_near(walk,key,depth,theta2,nodes,ids,ranks,offsets,exceptions,crossings,indexed);
            if (!span.y) break;
        } else span = ranges[start+p];
        // Cached spans merge consecutive leaves; split them at their
        // original boundaries, keeping only the upper triangle.
        for (uint b = max(span.x,first); b < span.y; ) {
            uint next = queued ? span.y : nodes[tc_first(depth)+keys[ids[b]]].hi;
            if (queued || dense[b]) {
                uint n = next-b, k = b+lane;
                uint j = lane < n ? ids[k] : 0;
                float4 y = lane < n ? sources[k] : float4(0);
                float4 reaction = 0, residual = 0;
                for (uint t = sg; t < width; t += 4) {
                    float4 target = simd_broadcast(x,ushort(t));
                    uint2 row_csr = simd_broadcast(csr,ushort(t));
                    float4 v = 0;
                    if (lane < n && k > first+t)
                        v = tc_pair(target.xyz-y.xyz,target.w*y.w,j,row_csr.x,row_csr.y,exceptions,error);
                    tc_add(reaction,residual,v);
                    float4 row = simd_sum(v);
                    if (lane == t) {
                        tc_add(owned,compensation,row);
                        owned_count += b == first ? width-t-1 : n;
                    }
                }
                columns[tid] = reaction;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < n) {
                    float4 v = (columns[tid]+columns[tid+32])+(columns[tid+64]+columns[tid+96]);
                    uint received = b == first ? tid : width;
                    if (received) {
                        // Opposite force, same energy (host halves the sum).
                        uint slot = (b+tid)*stripes+1+key%(stripes-1);
                        tc_deposit(partial,slot,float4(-v.xyz,v.w));
                        atomic_fetch_add_explicit(tallies+4*(b+tid)+1,received,memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            b = next;
        }
    }
    if (owned_count) {
        uint a = first+lane;
        tc_deposit(partial,a*stripes+1+key%(stripes-1),owned);
        atomic_fetch_add_explicit(tallies+4*a,owned_count,memory_order_relaxed);
    }
    error = simd_max(error);
    if (lane == 0 && error) atomic_store_explicit(tallies+4*first+2,error,memory_order_relaxed);
}
