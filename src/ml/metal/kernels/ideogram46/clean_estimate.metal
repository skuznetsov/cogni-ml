#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

kernel void ideogram46_clean_estimate(
    device const float* sample [[buffer(0)]],
    device const float* velocity [[buffer(1)]],
    device float* clean [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant float& timestep [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    if (index < count) {
        const float scaled = velocity[index] * timestep;
        clean[index] = sample[index] - scaled;
    }
}
