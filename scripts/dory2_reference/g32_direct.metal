// Direct G32 rows keep aligned descriptors at byte 48 and payload at 256.
// The last 16 bytes of metadata are literal tail IDs or linear prefix ranks.
#define DORY2_G32_DIRECT 1
#define DORY2_G32_CODES 256u
struct Dory2G32IDs {
    uint linear_count;
    bool hot;
};

static inline Dory2G32IDs dory2_g32_direct_ids(device const uchar* row) {
    const bool hot = (row[255] & 128u) != 0u;
    const uint count = hot ? (uint(row[209]) >> 4u) | (uint(row[211]) & 240u)
                           : uint(row[245]);
    return Dory2G32IDs{count, hot};
}

static inline uint dory2_g32_compact_desc(device const uchar* row, uint group) {
    return uint(reinterpret_cast<device const ushort*>(row + 48u)[group]);
}

static inline uint dory2_g32_id(device const uchar* row, Dory2G32IDs ids,
                                uint group, uint desc) {
    if (ids.hot) {
        if (group < 80u) return group + (desc >> 12u);
        return uint(row[240u + group - 80u]) & 127u;
    }

    // Count how many original 16-group boundaries the stream rank crossed.
    // Equal prefixes skip entire chunks absent from this stream.
    const bool linear = group < ids.linear_count;
    const uint rank = linear ? group : group - ids.linear_count;
    const uint4 prefix = uint4(*reinterpret_cast<device const uchar4*>(row + 240u));
    const uint p5 = uint(row[244]);
    const uint4 boundary = linear ? prefix : uint4(16u, 32u, 48u, 64u) - prefix;
    const uint chunk = uint(rank >= boundary.x) + uint(rank >= boundary.y) +
                       uint(rank >= boundary.z) + uint(rank >= boundary.w) +
                       uint(rank >= (linear ? p5 : 80u - p5));
    return (chunk << 4u) | (desc >> 12u);
}
