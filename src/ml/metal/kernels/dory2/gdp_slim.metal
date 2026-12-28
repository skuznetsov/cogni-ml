// Exact Q6_K GDP row compaction. The row layout is 12*192 code bytes,
// 12*15 retained signed scales, 12 half d values, and 12 packed scale indices.
#define DORY2_GDP_SLIM_Q6_ROW_BYTES 2514u
#define DORY2_GDP_SLIM_Q6_CODES_BYTES 2304u
#define DORY2_GDP_SLIM_Q6_SCALES_BYTES 180u
#define DORY2_GDP_SLIM_Q6_D_OFFSET 2484u
#define DORY2_GDP_SLIM_Q6_INDEX_OFFSET 2508u

static inline uint dory2_gdp_slim_q6_scale_index(device const uchar* row, uint block) {
    const uchar packed = row[DORY2_GDP_SLIM_Q6_INDEX_OFFSET + block / 2u];
    return block & 1u ? uint(packed >> 4u) : uint(packed & 0x0fu);
}

static inline char dory2_gdp_slim_q6_scale(
    device const uchar* scales, uint omitted, uint index) {
    if (index == omitted) return char(-128);
    const uint packed_index = index < omitted ? index : index - 1u;
    return *(device const char*)(scales + packed_index);
}
