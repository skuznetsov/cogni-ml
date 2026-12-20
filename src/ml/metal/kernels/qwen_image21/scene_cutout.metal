#include <metal_stdlib>
using namespace metal;

// Each index addresses a complete activated decoder vector. Keep the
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

// Inverse mapping uses 1/32-pixel coordinates. The packet validator checks
// bounds before dispatch. Skip interpolation at exact sample centers.
inline float4 scene_sample(device const float4 *layer, uint word, uint width, uint c) {
    uint u = word & 8191u, v = (word >> 13) & 8191u;
    uint x = u >> 5, y = v >> 5;
    uint base = (y * 192 + x) * width + c;
    float4 a = layer[base];
    if (!((u | v) & 31u)) return a;
    uint dx = x < 191 ? width : 0, dy = y < 191 ? width * 192 : 0;
    float fx = float(u & 31u) / 32.0f, fy = float(v & 31u) / 32.0f;
    return mix(mix(a, layer[base + dx], fx), mix(layer[base + dy], layer[base + dy + dx], fx), fy);
}

inline float4 scene_over(float4 under, uint word, uint width, uint c,
                         device const float4 *ninja, device const float4 *box, device const float4 *shutter) {
    uint slot = word >> 30;
    if (!slot) return under;
    device const float4 *layer = slot == 1 ? ninja : (slot == 2 ? box : shutter);
    float4 sample = scene_sample(layer, word, width, c);
    uint alpha = (word >> 26) & 15u;
    return alpha == 15 ? sample : mix(under, sample, float(alpha) / 15.0f);
}

kernel void studio_scene_affine(
    device const float4 *plate [[buffer(0)]],
    device const float4 *ninja [[buffer(1)]],
    device const float4 *box [[buffer(2)]],
    device const float4 *shutter [[buffer(3)]],
    device const uint *maps [[buffer(4)]],
    device float4 *scratch [[buffer(5)]],
    constant uint &width [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
    constexpr uint area = 512 * 512;
    if (i >= area * width) return;
    uint pixel = i / width, c = i % width;
    float4 back = scene_over(plate[i], maps[pixel], width, c, ninja, box, shutter);
    scratch[i] = scene_over(back, maps[area + pixel], width, c, ninja, box, shutter);
}

// Preserve small strokes through nonintegral samples. Use linear
// interpolation where the cubic stencil would leave the stored patch.
inline float4 scene_cubic(float4 a, float4 b, float4 c, float4 d, float t) {
    return b + (0.5f * t) * ((c - a) + t * ((2.0f * a - 5.0f * b + 4.0f * c - d)
                                        + t * (3.0f * (b - c) + d - a)));
}

inline float4 scene_detail(device const float4 *layer, uint word, uint width, uint c) {
    uint u = word & 8191u, v = (word >> 13) & 8191u;
    uint x = u >> 5, y = v >> 5;
    if (!((u | v) & 31u) || x == 0 || y == 0 || x >= 190 || y >= 190)
        return scene_sample(layer, word, width, c);
    uint top = ((y - 1) * 192 + x - 1) * width + c;
    float fx = float(u & 31u) / 32.0f, fy = float(v & 31u) / 32.0f;
    float4 row[4];
    for (uint k = 0; k < 4; ++k) {
        uint i = top + k * 192 * width;
        row[k] = scene_cubic(layer[i], layer[i + width], layer[i + 2 * width], layer[i + 3 * width], fx);
    }
    return scene_cubic(row[0], row[1], row[2], row[3], fy);
}

// An ordinary convolution on a rotated feature grid rotates the learned
// spatial filters relative to the object. Keep the nine offsets in object
// coordinates in opaque interiors. At seams the original scene-space
// neighborhood must see both layers. Accumulate OIHW in kh/kw/channel order.
inline uint scene_opaque(device const uint *maps, uint p) {
    uint front = maps[512 * 512 + p];
    uint word = front ? front : maps[p];
    return ((word >> 26) & 15u) == 15u ? word : 0u;
}

kernel void studio_scene_project(
    device const float *scene [[buffer(0)]],
    device const float4 *ninja [[buffer(1)]],
    device const float4 *box [[buffer(2)]],
    device const float4 *shutter [[buffer(3)]],
    device const uint *maps [[buffer(4)]],
    device const float *weight [[buffer(5)]],
    device const float *bias [[buffer(6)]],
    device float *output [[buffer(7)]],
    constant uint &channels [[buffer(8)]],
    constant uint &outputs [[buffer(9)]],
    uint3 pos [[thread_position_in_grid]]) {
    if (pos.x >= 512 || pos.y >= 512 || pos.z >= outputs) return;
    uint p = pos.y * 512 + pos.x, oc = pos.z;
    uint word = scene_opaque(maps, p);
    int u = int(word & 8191u), v = int((word >> 13) & 8191u);
    bool local = word && u >= 32 && v >= 32 && u <= 190 * 32 && v <= 190 * 32
                 && pos.x > 0 && pos.y > 0 && pos.x < 511 && pos.y < 511;
    if (local) {
        for (int j = -1; j <= 1; ++j)
            for (int k = -1; k <= 1; ++k)
                local = local && (scene_opaque(maps, uint(int(p) + j * 512 + k)) >> 30) == (word >> 30);
    }
    uint slot = word >> 30;
    device const float4 *layer = slot == 1 ? ninja : (slot == 2 ? box : shutter);
    float sum = 0.0f;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            int ix = int(pos.x) + x, iy = int(pos.y) + y;
            if (uint(ix) >= 512u || uint(iy) >= 512u) continue;
            uint wi = oc * channels * 9 + uint((y + 1) * 3 + x + 1);
            if (local) {
                uint tap = (uint(v + 32 * y) << 13) | uint(u + 32 * x);
                for (uint c = 0; c < channels; c += 4) {
                    float4 a = scene_detail(layer, tap, channels / 4, c / 4);
                    sum += a.x * weight[wi + c * 9];
                    sum += a.y * weight[wi + c * 9 + 9];
                    sum += a.z * weight[wi + c * 9 + 18];
                    sum += a.w * weight[wi + c * 9 + 27];
                }
            } else {
                uint offset = uint(iy * 512 + ix) * channels;
                for (uint c = 0; c < channels; ++c)
                    sum += scene[offset + c] * weight[wi + c * 9];
            }
        }
    }
    output[p * outputs + oc] = sum + bias[oc];
}
