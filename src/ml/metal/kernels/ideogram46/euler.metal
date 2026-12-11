#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

kernel void ideogram46_euler_step(
    device float* sample [[buffer(0)]],
    device const float* velocity [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    constant float& delta [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < count) {
        const float scaled = velocity[index] * delta;
        sample[index] = sample[index] + scaled;
    }
}
