// Append after g32_trial.metal and before the compact and five bodies.
// A byte selects two exact FP32 centroids. The low nibble addresses the
// column and the high nibble the row of this 2 KiB constant table.
#define DORY2_G32_TABLE 1
#define DORY2_G32_PAIR_ROW(hi) \
    uint2(0x3da18fb8u, hi), uint2(0x3e747262u, hi), \
    uint2(0x3ecf6ceau, hi), uint2(0x3f158a3au, hi), \
    uint2(0x3f491a06u, hi), uint2(0x3f8408fbu, hi), \
    uint2(0x3fb45dcfu, hi), uint2(0x4007469au, hi), \
    uint2(0xc007469au, hi), uint2(0xbfb45dcfu, hi), \
    uint2(0xbf8408fbu, hi), uint2(0xbf491a06u, hi), \
    uint2(0xbf158a3au, hi), uint2(0xbecf6ceau, hi), \
    uint2(0xbe747262u, hi), uint2(0xbda18fb8u, hi)
constant uint2 dory2_g32_pair_bits[256] = {
    DORY2_G32_PAIR_ROW(0x3da18fb8u), DORY2_G32_PAIR_ROW(0x3e747262u),
    DORY2_G32_PAIR_ROW(0x3ecf6ceau), DORY2_G32_PAIR_ROW(0x3f158a3au),
    DORY2_G32_PAIR_ROW(0x3f491a06u), DORY2_G32_PAIR_ROW(0x3f8408fbu),
    DORY2_G32_PAIR_ROW(0x3fb45dcfu), DORY2_G32_PAIR_ROW(0x4007469au),
    DORY2_G32_PAIR_ROW(0xc007469au), DORY2_G32_PAIR_ROW(0xbfb45dcfu),
    DORY2_G32_PAIR_ROW(0xbf8408fbu), DORY2_G32_PAIR_ROW(0xbf491a06u),
    DORY2_G32_PAIR_ROW(0xbf158a3au), DORY2_G32_PAIR_ROW(0xbecf6ceau),
    DORY2_G32_PAIR_ROW(0xbe747262u), DORY2_G32_PAIR_ROW(0xbda18fb8u),
};
#undef DORY2_G32_PAIR_ROW

static inline void dory2_g32_table_decode(
    uint2 q, thread float4& lo0, thread float4& lo1,
    thread float4& hi0, thread float4& hi1) {
    const uint2 a0 = dory2_g32_pair_bits[q.x & 255u];
    const uint2 a1 = dory2_g32_pair_bits[(q.x >> 8u) & 255u];
    const uint2 a2 = dory2_g32_pair_bits[(q.x >> 16u) & 255u];
    const uint2 a3 = dory2_g32_pair_bits[q.x >> 24u];
    const uint2 b0 = dory2_g32_pair_bits[q.y & 255u];
    const uint2 b1 = dory2_g32_pair_bits[(q.y >> 8u) & 255u];
    const uint2 b2 = dory2_g32_pair_bits[(q.y >> 16u) & 255u];
    const uint2 b3 = dory2_g32_pair_bits[q.y >> 24u];
    lo0 = as_type<float4>(uint4(a0.x, a1.x, a2.x, a3.x));
    lo1 = as_type<float4>(uint4(b0.x, b1.x, b2.x, b3.x));
    hi0 = as_type<float4>(uint4(a0.y, a1.y, a2.y, a3.y));
    hi1 = as_type<float4>(uint4(b0.y, b1.y, b2.y, b3.y));
}
