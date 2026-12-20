#include <metal_stdlib>
using namespace metal;

// Each index addresses a complete normalized pre-SiLU vector. Keep the
// original maps immutable and materialize only the next projection's input.
kernel void studio_scene_gather(
    device const float4 *plate [[buffer(0)]],
    device const float4 *ninja [[buffer(1)]],
    device const float4 *box [[buffer(2)]],
    device const float4 *shutter [[buffer(3)]],
    device const uint *owner [[buffer(4)]],
    device float4 *scratch [[buffer(5)]],
    constant uint &width [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
    constexpr uint area = 512 * 512, patch = 192 * 192;
    if (i >= area * width) return;
    uint v = owner[i / width], c = i % width;
    if (v < area) scratch[i] = plate[v * width + c];
    else if (v < area + patch) scratch[i] = ninja[(v - area) * width + c];
    else if (v < area + 2 * patch) scratch[i] = box[(v - area - patch) * width + c];
    else if (v < area + 3 * patch) scratch[i] = shutter[(v - area - 2 * patch) * width + c];
    else scratch[i] = float4(0);
}
