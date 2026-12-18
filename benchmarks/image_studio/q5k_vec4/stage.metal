// The caller supplies the same 64-channel tile and ascending K32 panel as
// the stock MM128 kernel. Each loader owns a channel quartet.
// Fewer loaders share scale metadata across more K positions per thread.
#ifndef Q5_LOADERS
#define Q5_LOADERS 128
#endif
static_assert(Q5_LOADERS == 64 || Q5_LOADERS == 128 || Q5_LOADERS == 256, "invalid loader count");
static inline void stage_f32out_q5_weights(
        threadgroup half *panel, device const uchar *packed,
        uint tile, uint k32, ushort lane) {
    if (lane >= Q5_LOADERS) return;
    const uint quad = lane & 15;
    const uint s = k32 & 7;
    const bool upper = (s & 1) != 0;
    device const uchar *base = packed + (tile * 16 + k32 / 8) * (64 * 176);
    device const half4 *factor = reinterpret_cast<device const half4 *>(base) + quad;
    device const uchar4 *bytes = reinterpret_cast<device const uchar4 *>(base) + quad;
    device const uchar4 *scales = bytes + 4 * 16;
    uchar4 sc, mn;
    if (s < 4) {
        sc = scales[16 * s] & 63;
        mn = scales[16 * (s + 4)] & 63;
    } else {
        const uchar4 lo = scales[16 * (s + 4)];
        sc = (lo & 15) | ((scales[16 * (s - 4)] & 192) >> 2);
        mn = (lo >> 4) | ((scales[16 * s] & 192) >> 2);
    }
    // Retain the high-nibble scale adjustment and FP32 operation order.
    const float4 d = upper ? float4(factor[0]) / 16.f : float4(factor[0]);
    const float4 dl = d * float4(sc);
    const float4 ml = float4(factor[16]) * float4(mn);
    const uchar4 high_bit = uchar4(1u << s);
    const uchar4 mask = uchar4(upper ? 0xf0 : 0x0f);
    const float4 high = float4(upper ? 256.f : 16.f);
    const uint k = lane >> 4;
    device const uchar4 *qh = bytes + (16 + k) * 16;
    device const uchar4 *qs = bytes + (48 + 32 * (s / 2) + k) * 16;
    threadgroup half *dst = panel + 64 * (quad / 2) + 4 * (quad & 1);
    FOR_UNROLL for (uint i = 0; i < 512 / Q5_LOADERS; ++i) {
        const uint p = i * Q5_LOADERS;
        const uint column = k + i * (Q5_LOADERS / 16);
        const float4 quant = float4(qs[p] & mask)
            + select(float4(0.f), high, (qh[p] & high_bit) != uchar4(0));
        *reinterpret_cast<threadgroup half4 *>(dst + 512 * (column / 8) + 8 * (column & 7)) = half4(dl * quant - ml);
    }
}
