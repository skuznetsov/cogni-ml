// Decode the linear stream of the compact G32 trial. The Gaussian
// stream uses the same paired centroids as Table.
#define DORY2_G32_U16 1

static inline void dory2_g32_linear_word(uint word, thread float4& lo, thread float4& hi) {
    // Split alternating bytes into 16-bit lanes. High codes remain shifted
    // four bits until after their exact integer-to-float conversion.
    const ushort4 low = as_type<ushort4>(uint2(word & 0x000f000fu,
                                             (word >> 8u) & 0x000f000fu));
    const ushort4 high = as_type<ushort4>(uint2(word & 0x00f000f0u,
                                              (word >> 8u) & 0x00f000f0u));
    const float4 lf = float4(low);
    const float4 hf = float4(high);
    lo = lf.xzyw;
    hi = hf.xzyw * 0.0625f;
}
