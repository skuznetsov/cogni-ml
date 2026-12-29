#ifndef DORY2_Q4_COLUMN_METAL
#define DORY2_Q4_COLUMN_METAL

// Each pair starts on a 16-byte boundary. The code streams occupy 3072
// bytes, followed by two 184-byte rows of low bytes, high bits and scales.
static inline device const uchar* dory2_q4_column_metadata(
    device const uchar* pair, uint row) {
    return pair + 3072u + row * 184u;
}

static inline uint dory2_q4_column_high_word(
    device const uchar* pair, uint row, uint ix) {
    device const uchar* meta = dory2_q4_column_metadata(pair, row);
    return reinterpret_cast<device const uint*>(meta + 24u)[ix];
}

static inline uint4 dory2_q4_column_load(
    device const uchar* pair, uint row, uint wave, uint lane,
    uint packed_high, thread uint4& codes) {
    codes = *reinterpret_cast<device const uint4*>(
        pair + row * 1536u + wave * 512u + lane * 16u);

    device const uchar* meta = dory2_q4_column_metadata(pair, row);
    const uint block = wave * 4u + (lane >> 3u);
    const uint low = reinterpret_cast<device const ushort*>(meta)[block];
    const uint high = packed_high >> (wave * 10u);
    const uint d = (low & 255u) | ((high & 31u) << 8u);
    const uint biased = (low >> 8u) | ((high & 992u) << 3u);
    const uint dh = d | ((d + biased - 4096u) << 16u);

    // Each iq consumes one half of each of the three native GGUF words.
    // Return those halves in the low bits for the common scale unpacker.
    const uint iq = (lane >> 2u) & 1u;
    device const ushort* sc = reinterpret_cast<device const ushort*>(
        meta + 40u + block * 12u) + iq;
    return uint4(dh, sc[0], sc[2], sc[4]);
}

#endif
