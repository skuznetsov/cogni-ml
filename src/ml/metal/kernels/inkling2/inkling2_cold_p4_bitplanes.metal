#include <metal_stdlib>
using namespace metal;

// The transform is an in-place permutation over a complete 16-row tile.
// A threadgroup owns the entire tile in scratch before any global write, so
// source words cannot be overwritten before another thread has read them.
constant uint inkling2_p4_bitplane_words_per_tile = 2304u;
constant uint inkling2_p4_bitplane_source_words_per_head = 18;
constant uint inkling2_p4_bitplane_heads = 8;
constant uint inkling2_p4_bitplane_rows = 16;

kernel void inkling2_cold_p4_transpose_k(
    device uint* keys [[buffer(0)]],
    constant uint& inverse [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgpig [[threadgroup_position_in_grid]])
{
    threadgroup uint scratch[2304];

    const uint row = tid % inkling2_p4_bitplane_rows;
    const uint kv_head = tid / inkling2_p4_bitplane_rows;
    const uint tile_base = tgpig.x * inkling2_p4_bitplane_words_per_tile;
    const uint source_head = (row * inkling2_p4_bitplane_heads + kv_head) *
                             inkling2_p4_bitplane_source_words_per_head;

    for (uint word = 0; word < inkling2_p4_bitplane_source_words_per_head; ++word)
        scratch[source_head + word] = keys[tile_base + source_head + word];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (inverse == 0u) {
        const uint affine_source = source_head;
        const uint affine_destination = 2048u +
            (kv_head * inkling2_p4_bitplane_rows + row) * 2u;
        keys[tile_base + affine_destination] = scratch[affine_source];
        keys[tile_base + affine_destination + 1u] = scratch[affine_source + 1u];

        for (uint plane = 0; plane < 4u; ++plane) {
            for (uint group = 0; group < 4u; ++group) {
                uint bits = 0u;
                for (uint bit = 0; bit < 32u; ++bit) {
                    const uint channel = group * 32u + bit;
                    const uint packed = scratch[source_head + 2u + channel / 8u];
                    const uint code = (packed >> (4u * (channel % 8u))) & 15u;
                    bits |= ((code >> plane) & 1u) << bit;
                }
                const uint destination = plane * 512u + kv_head * 64u + row * 4u + group;
                keys[tile_base + destination] = bits;
            }
        }
    } else {
        const uint affine_source = 2048u +
            (kv_head * inkling2_p4_bitplane_rows + row) * 2u;
        const uint affine_destination = source_head;
        keys[tile_base + affine_destination] = scratch[affine_source];
        keys[tile_base + affine_destination + 1u] = scratch[affine_source + 1u];

        for (uint word = 0; word < 16u; ++word) {
            uint packed = 0u;
            for (uint nibble = 0; nibble < 8u; ++nibble) {
                const uint channel = word * 8u + nibble;
                const uint group = channel / 32u;
                const uint bit = channel % 32u;
                uint code = 0u;
                for (uint plane = 0; plane < 4u; ++plane) {
                    const uint source = plane * 512u + kv_head * 64u + row * 4u + group;
                    code |= ((scratch[source] >> bit) & 1u) << plane;
                }
                packed |= code << (nibble * 4u);
            }
            keys[tile_base + source_head + 2u + word] = packed;
        }
    }
}
