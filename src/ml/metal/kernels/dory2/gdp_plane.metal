// Matrix-wide slabs for Q6_K GDP V. The code rows and all three
// 128-byte spans per wave are aligned. Metadata follows all code rows.
#define DORY2_GDP_PLANE_Q6_ROWS 9216u
#define DORY2_GDP_PLANE_Q6_CODES_ROW_BYTES 2304u
#define DORY2_GDP_PLANE_Q6_CODE_WAVE_BYTES 384u
#define DORY2_GDP_PLANE_Q6_META_ROW_BYTES 216u
#define DORY2_GDP_PLANE_Q6_META_WAVE_BYTES 36u
