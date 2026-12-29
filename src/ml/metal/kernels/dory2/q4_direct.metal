#ifndef DORY2_Q4_DIRECT_METAL
#define DORY2_Q4_DIRECT_METAL

// Load one lane's 16-byte Q4 code window, raw packed d/dmin half pair, and
// the predecoded scale/minimum pairs selected by this lane's iq bit. Rows
// and every addressed record are aligned for uint4, uint, and uint2 loads.
static inline void dory2_q4_direct_load(
    device const uchar* row, uint wave, uint lane,
    thread uint4& codes, thread uint& dh, thread uint2& scales) {
    const uint block = wave * 4u + (lane >> 3u);
    const uint iq = (lane >> 2u) & 1u;
    codes = *reinterpret_cast<device const uint4*>(row + wave * 512u + lane * 16u);
    dh = *reinterpret_cast<device const uint*>(row + 1536u + block * 4u);
    scales = *reinterpret_cast<device const uint2*>(row + 1584u + block * 16u + iq * 8u);
}

#endif
