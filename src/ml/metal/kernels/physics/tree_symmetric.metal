
// The lower Morton rank owns a near pair. The mutual opening predicate
// makes the two leaf lists reciprocal, even when one list must be replayed.
// Accumulate into stripes to shorten Float32 reduction chains. Only this
// pass uses atomics; serial dispatch boundaries publish all four components.
kernel void tc_symmetric_clear(device float4 *partial [[buffer(0)]],
                               device uint4 *tallies [[buffer(1)]],
                               constant uint &stripes [[buffer(2)]],
                               uint rank [[thread_position_in_grid]]) {
    for (uint s = 0; s < stripes; ++s) partial[rank*stripes+s] = 0;
    tallies[rank] = 0;
}

inline void tc_deposit(device atomic_float *partial, uint slot, float4 v) {
    for (uint c = 0; c < 4; ++c)
        atomic_fetch_add_explicit(partial+4*slot+c,v[c],memory_order_relaxed);
}

kernel void tc_symmetric(device const float4 *sources [[buffer(0)]],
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
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint lanes [[threads_per_simdgroup]]) {
    uint rank = base+group, key = keys[ids[rank]], leaf = tc_first(depth)+key;
    // Split a leaf into disjoint target tiles (including at a batch seam).
    // One SIMD worker per rank, round-robin over the tile's shared spans.
    uint first = max(base,nodes[leaf].lo);
    first += ((rank-first)/lanes)*lanes;
    uint width = min(lanes,min(end_rank,nodes[leaf].hi)-first), worker = rank-first;
    uint count = fields[leaf].near_count, start = min(key,nodes[leaf].lo)*capacity;
    if (count > capacity && worker != 0) return;
    uint a = first+lane, id = ids[min(a,first+width-1)];
    float4 target = sources[min(a,first+width-1)], owned = 0, correction = 0;
    uint2 csr = uint2(offsets[id],offsets[id+1]);
    uint error = 0, n = 0;
    TCWalk walk = {1,1};
    for (uint p = worker; count > capacity || p < count; p += width) {
        uint2 span;
        if (count > capacity) {
            span = tc_rewalk_near(walk,key,depth,theta2,nodes,ids,ranks,offsets,exceptions,crossings,indexed);
            if (!span.y) break;
        } else span = ranges[start+p];
        if (span.y <= first+1) continue;
        if (lane < width && span.y > a+1) n += span.y-max(span.x,a+1);
        for (uint b = max(span.x,first+1); b < span.y; b += lanes) {
            uint k = b+lane, j = k < span.y ? ids[k] : 0;
            float4 source = k < span.y ? sources[k] : float4(0);
            float4 reaction = 0, residual = 0;
            uint rows = min(width,min(span.y,b+lanes)-first-1);
            for (uint t = 0; t < rows; ++t) {
                float4 x = simd_broadcast(target,ushort(t));
                uint2 r = simd_broadcast(csr,ushort(t));
                float4 v = 0;
                if (k < span.y && k > first+t)
                    v = tc_pair(x.xyz-source.xyz,x.w*source.w,j,r.x,r.y,exceptions,error);
                tc_add(reaction,residual,v);
                float4 row = simd_sum(v);
                if (lane == t) tc_add(owned,correction,row);
            }
            // Same energy at both endpoints: the existing host total halves it.
            if (k < span.y) {
                tc_deposit(partial,k*stripes+((first/lanes)%stripes),float4(-reaction.xyz,reaction.w));
                atomic_fetch_add_explicit(tallies+4*k+1,min(width,k-first),memory_order_relaxed);
            }
        }
    }
    if (n) {
        tc_deposit(partial,a*stripes+(worker%stripes),owned);
        atomic_fetch_add_explicit(tallies+4*a,n,memory_order_relaxed);
    }
    uint failed = simd_max(error);
    if (failed && lane == 0) atomic_store_explicit(tallies+4*rank+2,failed,memory_order_relaxed);
}

kernel void tc_symmetric_finish(device const float4 *partial [[buffer(0)]],
                                device const uint4 *tallies [[buffer(1)]],
                                device const float4 *sources [[buffer(2)]],
                                device const uint *ids [[buffer(3)]],
                                device const uint *keys [[buffer(4)]],
                                device const TCNode *nodes [[buffer(5)]],
                                device const TCLocal *fields [[buffer(6)]],
                                device float4 *out [[buffer(7)]],
                                device uint4 *counts [[buffer(8)]],
                                constant uint &depth [[buffer(9)]],
                                constant uint &stripes [[buffer(10)]],
                                uint rank [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    uint i = ids[rank], leaf = tc_first(depth)+keys[i];
    uint4 t = tallies[rank];
    float4 x = sources[rank];
    float4 value = lane < stripes ? partial[rank*stripes+lane] : float4(0);
    tc_finish_mutual(value,lane == 0 ? t.x+t.y+t.w : 0,t.z,lane,i,leaf,x.xyz,x.w,nodes,fields,out,counts);
}
