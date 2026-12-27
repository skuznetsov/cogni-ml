// Decode the linear stream of the compact G32 trial. The Gaussian
// stream uses the same paired centroids as Table.
#define DORY2_G32_U16 1

static inline void dory2_g32_linear_word(uint word, thread float4& lo, thread float4& hi) {
#ifdef DORY2_G32_MANTISSA
    // At 1024 the binary16 spacing is 1. At 64 it is 1/16, so a
    // high nibble already shifted by four needs no further shift.
    // Both subtractions give exact integers in [0, 15] before the FP32 dot.
    const uint2 low = uint2(word & 0x000f000fu, (word >> 8u) & 0x000f000fu);
    const uint2 high = uint2(word & 0x00f000f0u, (word >> 8u) & 0x00f000f0u);
    const half4 lh = as_type<half4>(low | uint2(0x64006400u));
    const half4 hh = as_type<half4>(high | uint2(0x54005400u));
    lo = float4(lh - half4(1024.f)).xzyw;
    hi = float4(hh - half4(64.f)).xzyw;
#else
    // Split alternating bytes into 16-bit lanes and restore byte order.
    const ushort4 low = as_type<ushort4>(uint2(word & 0x000f000fu,
                                             (word >> 8u) & 0x000f000fu));
#ifdef DORY2_G32_SHIFT
    // Extract each high nibble in [0, 15] before converting to FP32.
    const ushort4 high = as_type<ushort4>(uint2((word >> 4u) & 0x000f000fu,
                                              (word >> 12u) & 0x000f000fu));
#else
    const ushort4 high = as_type<ushort4>(uint2(word & 0x00f000f0u,
                                              (word >> 8u) & 0x00f000f0u));
#endif
    const float4 lf = float4(low);
    const float4 hf = float4(high);
    lo = lf.xzyw;
#ifdef DORY2_G32_SHIFT
    hi = hf.xzyw;
#else
    hi = hf.xzyw * 0.0625f;
#endif
#endif
}
