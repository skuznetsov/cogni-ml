#include <metal_stdlib>
using namespace metal;

// The native Wide4 packer has already solved the Gaussian moments, rounded
// code boundaries and up to four refinements (or all mandatory outliers).
// Convert its records to Compact4 and spend the remaining Wide8 slots.
kernel void dory2_p8_candidates(device const ushort4 *source [[buffer(0)]],
                                device const uchar *native [[buffer(1)]],
                                device const float *levels [[buffer(2)]],
                                device const uint *mandatory [[buffer(3)]],
                                device uchar *compact [[buffer(4)]],
                                device uchar *wide [[buffer(5)]],
                                device ushort4 *base_bits [[buffer(6)]],
                                device ushort4 *wide_bits [[buffer(7)]],
                                uint3 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    #pragma METAL fp contract(off)
    const uint row = group.y * 32u + group.z;
    const uint head = row * 16u + group.x;
    const uint index = head * 32u + lane;
    device uchar *c = compact + head * 144u;
    device uchar *w = wide + head * 160u;
    const ushort4 original = source[index];
    if (row == 0u) {
        // Native encoding of a +zero head: zero codes and moments, all
        // exception indices unused. Only the separate FP16 header is read.
        ((device uint *)c)[lane] = 0u;
        ((device uint *)w)[lane] = 0u;
        if (lane == 0u) {
            *((device uint4 *)(c + 128)) = uint4(0u, 0u, 0xffffffffu, 0u);
            *((device uint4 *)(w + 128)) = uint4(0u, 0u, 0xffffffffu, 0xffffffffu);
            *((device uint4 *)(w + 144)) = uint4(0u);
        }
        base_bits[index] = original;
        wide_bits[index] = original;
        return;
    }
    const device uchar *src = native + (head - 16u) * 160u;
    const uint word = ((device const uint *)src)[lane];
    ((device uint *)w)[lane] = word;
    const uint4 hdr = *((device const uint4 *)(src + 128));
    const float2 moments = as_type<float2>(hdr.xy);
    uchar4 codes = as_type<uchar4>(word);
    const float4 level = float4(levels[codes.x], levels[codes.y], levels[codes.z], levels[codes.w]);
    const float4 product = moments.y * level;
    ushort4 decoded = as_type<ushort4>(half4(moments.x + product));
    const ushort4 channels = ushort4(lane * 4u) + ushort4(0u, 1u, 2u, 3u);
    uchar ids[8];
    uint count = 0u;
    uchar4 high = 0;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        ids[i] = src[136u + i];
        if (ids[i] == 255u) continue;
        ++count;
        const ushort bits = ((device const ushort *)(src + 144u))[i];
        decoded = select(decoded, ushort4(bits), channels == ushort(ids[i]));
        if (i < 4u) {
            high[i] = uchar(bits >> 8u);
            if ((uint(ids[i]) >> 2u) == lane) codes[ids[i] & 3u] = uchar(bits & 255u);
        }
    }
    ((device uint *)c)[lane] = as_type<uint>(codes);
    if (lane == 0u) *((device uint4 *)(c + 128)) = uint4(hdr.xyz, as_type<uint>(high));
    const ushort4 compact_bits = decoded;
    float4 errors = abs(float4(as_type<half4>(original)) - float4(as_type<half4>(decoded)));
    // Strict positive error, then lowest channel on equal rounded errors.
    for (uint i = count; i < 8u; ++i) {
        const float best = simd_max(max(max(errors.x, errors.y), max(errors.z, errors.w)));
        if (best == 0.0f) break;
        uint first = 255u;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            if (errors[j] == best) first = min(first, lane * 4u + j);
        const uint chosen = simd_min(first);
        if ((chosen >> 2u) == lane) {
            errors[chosen & 3u] = 0.0f;
            decoded[chosen & 3u] = original[chosen & 3u];
        }
        if (lane == 0u) {
            uint dst = i;
            while (dst > 0u && uint(ids[dst - 1u]) > chosen) {
                ids[dst] = ids[dst - 1u];
                --dst;
            }
            ids[dst] = uchar(chosen);
        }
    }
    if (lane == 0u) {
        *((device uint2 *)(w + 128)) = hdr.xy;
        const device ushort *values = (device const ushort *)(source + head * 32u);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            w[136u + i] = ids[i];
            ((device ushort *)(w + 144u))[i] = ids[i] == 255u ? ushort(0) : values[ids[i]];
        }
    }
    base_bits[index] = mandatory[group.y] != 0u ? decoded : compact_bits;
    wide_bits[index] = decoded;
}
