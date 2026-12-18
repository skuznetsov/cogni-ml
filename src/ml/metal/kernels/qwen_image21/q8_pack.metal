#include <metal_stdlib>
using namespace metal;

// One SIMD lane per K position, four output rows per group of 32 lanes.
// Preserve the original bytes, including the bits of every FP16 scale.
kernel void qi21_pack_q8_channels4(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    uint id [[thread_position_in_grid]]) {
    constexpr uint width = 4096, row_bytes = (width / 32) * 34;
    const uint lane = id & 31u;
    const uint offset = (id / width) * (4 * row_bytes) + ((id % width) / 32) * 34;
    device const uchar* q = src + offset + 2 + lane;
    reinterpret_cast<device uchar4*>(dst)[id] =
        uchar4(q[0], q[row_bytes], q[2 * row_bytes], q[3 * row_bytes]);
    if (lane == 0) {
        device const ushort* scale = reinterpret_cast<device const ushort*>(src + offset);
        constexpr uint stride = row_bytes / 2;
        reinterpret_cast<device ushort4*>(dst + width * width)[id / 32] =
            ushort4(scale[0], scale[stride], scale[2 * stride], scale[3 * stride]);
    }
}
