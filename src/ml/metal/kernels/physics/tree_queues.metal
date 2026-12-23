
// Sparse targets retain their original near spans. For dense targets,
// write directed runs followed by upper-triangle tiles including self.
template<bool Write>
inline uint2 tc_split_queue(device const uint *keys, device const uint *ids,
                            device const TCNode *nodes, device const uint *dense,
                            device const uint2 *ranges, device uint2 *entries,
                            uint level_base, uint first, uint count, uint tiles) {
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
                if (b >= first) {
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
                           uint key [[thread_position_in_grid]]) {
    if (!status[0]) return;
    uint base = tc_first(depth), leaf = base+key, first = nodes[leaf].lo;
    if (first == nodes[leaf].hi || !dense[first]) return;
    uint count = fields[leaf].near_count, slot = min(key,first);
    if (count <= capacity) {
        device const uint2 *input = ranges+slot*capacity;
        uint2 size = tc_split_queue<false>(keys,ids,nodes,dense,input,entries,base,first,count,0);
        uint total = size.x+size.y;
        uint offset = atomic_load_explicit(stats+2,memory_order_relaxed);
        while (total <= limit-offset) {
            if (atomic_compare_exchange_weak_explicit(stats+2,&offset,offset+total,
                                                      memory_order_relaxed,memory_order_relaxed)) {
                tc_split_queue<true>(keys,ids,nodes,dense,input,entries+offset,base,first,count,size.x);
                heads[slot] = uint4(offset,size,0);
                atomic_fetch_add_explicit(stats+3,size.x,memory_order_relaxed);
                atomic_fetch_add_explicit(stats+4,size.y,memory_order_relaxed);
                atomic_fetch_add_explicit(stats+6,1u,memory_order_relaxed);
                return;
            }
        }
    }
    // Never publish a partial queue. Both consumers retain the original
    // hybrid traversal (including its uncached walk for range overflow).
    heads[slot] = uint4(~0u,0,0,0);
    atomic_fetch_add_explicit(stats+5,1u,memory_order_relaxed);
}

// Compile a second specialization of the same evaluation and reduction.
#define TC_QUEUED 1
#define tc_hybrid_clear tc_queued_clear
#define tc_hybrid_direct tc_queued_direct
#define tc_hybrid tc_queued
