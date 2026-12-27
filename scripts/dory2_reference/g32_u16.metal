// Decode the linear stream of the compact G32 trial. The Gaussian
// stream uses the same paired centroids as Table.
#define DORY2_G32_U16 1

static inline void dory2_g32_linear_word(uint word, thread float4& lo, thread float4& hi) {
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
}
