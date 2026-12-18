#include <metal_stdlib>
using namespace metal;

// Only for [24576, 4096] Q5_K. One thread transposes 16 bytes from each
// of four adjacent rows. Every 64-row tile keeps its 16 superblocks compact.
kernel void qi21_pack_q5k_channels4(
    device const uchar *raw [[buffer(0)]],
    device uchar *packed [[buffer(1)]],
    uint id [[thread_position_in_grid]]) {
    constexpr uint row_bytes = 16 * 176;
    const uint tile_block = id / (16 * 11);
    const uint quad = id & 15;
    const uint first = ((id / 16) % 11) * 16;
    const uint row = (tile_block / 16) * 64 + quad * 4;
    device const uchar *src = raw + row * row_bytes + (tile_block % 16) * 176;
    device uchar *dst = packed + tile_block * (64 * 176);

    // Preserve d and dmin bit for bit. The other 172 bytes remain compressed.
    if (first == 0) {
        device const ushort *v = reinterpret_cast<device const ushort *>(src);
        constexpr uint pitch = row_bytes / 2;
        for (uint i = 0; i < 2; ++i)
            reinterpret_cast<device ushort4 *>(dst)[i * 16 + quad] =
                ushort4(v[i], v[i + pitch], v[i + 2 * pitch], v[i + 3 * pitch]);
    }
    for (uint i = max(first, 4u); i < first + 16; ++i)
        reinterpret_cast<device uchar4 *>(dst)[i * 16 + quad] =
            uchar4(src[i], src[i + row_bytes], src[i + 2 * row_bytes], src[i + 3 * row_bytes]);
}
