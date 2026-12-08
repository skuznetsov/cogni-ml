#include <metal_stdlib>
using namespace metal;

kernel void qwen4_qsa_pack_half_kv(
    device const float* key [[buffer(0)]],
    device const float* value [[buffer(1)]],
    device half* half_key [[buffer(2)]],
    device half* half_value [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    if (index < n) {
        half_key[index] = half(key[index]);
        half_value[index] = half(value[index]);
    }
}
