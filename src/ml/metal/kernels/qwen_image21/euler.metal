#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

kernel void qwen_image21_euler_step(
    device const float* sample [[buffer(0)]],
    device const float* model_output [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    constant uint& model_offset [[buffer(4)]],
    constant float& delta [[buffer(5)]],
    device atomic_uint* error_flag [[buffer(6)]],
    uint index [[thread_position_in_grid]])
{
    if (index < count) {
        const float velocity = model_output[model_offset + index];
        const float scaled = delta * velocity;
        const float updated = sample[index] + scaled;
        output[index] = updated;
        if (!isfinite(velocity) || !isfinite(updated)) {
            atomic_store_explicit(error_flag, 1u, memory_order_relaxed);
        }
    }
}
