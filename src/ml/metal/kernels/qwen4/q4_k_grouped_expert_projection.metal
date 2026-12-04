#include <metal_stdlib>
using namespace metal;

static inline ushort qwen4_grouped_q4_k_load_u16_le(
    device const uchar* bytes,
    ulong offset) {
    return ushort(bytes[offset]) | (ushort(bytes[offset + 1ul]) << 8);
}

static inline float qwen4_grouped_q4_k_load_f16_le(
    device const uchar* bytes,
    ulong offset) {
    return float(as_type<half>(qwen4_grouped_q4_k_load_u16_le(bytes, offset)));
}

static inline uchar2 qwen4_grouped_q4_k_get_scale_min(
    uint sub_block,
    device const uchar* scales) {
    if (sub_block < 4u) {
        return uchar2{
            uchar(scales[sub_block] & 0x3fu),
            uchar(scales[sub_block + 4u] & 0x3fu)
        };
    }

    return uchar2{
        uchar((scales[sub_block + 4u] & 0x0fu) | ((scales[sub_block - 4u] >> 6u) << 4u)),
        uchar((scales[sub_block + 4u] >> 4u) | ((scales[sub_block] >> 6u) << 4u))
    };
}

template <uint rows>
static inline void qwen4_grouped_q4_k_rows(
    device const uchar* weights,
    device const float* input,
    device const uint* groups,
    device float* output,
    uint output_group,
    uint group_index,
    uint blocks_per_row,
    uint out_dim,
    uint expert_count,
    uint route_count,
    ushort lane,
    ushort simdgroup) {
    const device uint* descriptor = groups + ulong(group_index) * 6ul;
    const uint output_channel = output_group * 4u + uint(simdgroup);
    if (output_channel >= out_dim) return;

    const uint expert_id = descriptor[0];
    const uint count = descriptor[1];
    if (count != rows) return;
    for (uint row = 0u; row < rows; ++row) {
        if (descriptor[2u + row] >= route_count) return;
    }
    if (expert_id >= expert_count) {
        for (uint row = 0u; row < rows; ++row) {
            const uint route = descriptor[2u + row];
            if (lane == 0u) {
                output[ulong(route) * out_dim + output_channel] = as_type<float>(0x7fc00000u);
            }
        }
        return;
    }

    const ulong block_bytes = 144ul;
    const ulong blocks64 = ulong(blocks_per_row);
    const ulong row_bytes = blocks64 * block_bytes;
    const ulong output_row_base = ulong(expert_id) * ulong(out_dim) * row_bytes + ulong(output_channel) * row_bytes;
    float partial[rows] = {};

    for (uint block = 0u; block < blocks_per_row; ++block) {
        const ulong block_offset = output_row_base + ulong(block) * block_bytes;
        const float d = qwen4_grouped_q4_k_load_f16_le(weights, block_offset);
        const float dmin = qwen4_grouped_q4_k_load_f16_le(weights, block_offset + 2ul);
        device const uchar* scales = weights + block_offset + 4ul;

        for (uint sub_block = 0u; sub_block < 8u; ++sub_block) {
            const uchar2 scale_min = qwen4_grouped_q4_k_get_scale_min(sub_block, scales);
            const ulong packed_offset = block_offset + 16ul + ulong(sub_block / 2u) * 32ul + ulong(lane);
            const uint packed = uint(weights[packed_offset]);
            const uint code = (sub_block & 1u) == 0u ? (packed & 0x0fu) : (packed >> 4u);
            const float scaled = d * float(scale_min.x);
            const float minimum = dmin * float(scale_min.y);
            const float quantized = scaled * float(code) - minimum;

            for (uint row = 0u; row < rows; ++row) {
                const uint route = descriptor[2u + row];
                const ulong input_index = ulong(route) * blocks64 * 256ul + ulong(block) * 256ul +
                                          ulong(sub_block) * 32ul + ulong(lane);
                partial[row] += input[input_index] * quantized;
            }
        }
    }

    for (uint row = 0u; row < rows; ++row) {
        const uint route = descriptor[2u + row];
        const float total = simd_sum(partial[row]);
        if (lane == 0u) {
            output[ulong(route) * out_dim + output_channel] = total;
        }
    }
}

kernel void qwen4_q4_k_grouped_expert_projection(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const uint* groups [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint blocks_per_row = params[0];
    const uint out_dim = params[1];
    const uint expert_count = params[2];
    const uint route_count = params[3];
    const uint count = groups[ulong(group.y) * 6ul + 1ul];
    switch (count) {
        case 1u: qwen4_grouped_q4_k_rows<1>(weights, input, groups, output, group.x, group.y,
            blocks_per_row, out_dim, expert_count, route_count, lane, simdgroup); break;
        case 2u: qwen4_grouped_q4_k_rows<2>(weights, input, groups, output, group.x, group.y,
            blocks_per_row, out_dim, expert_count, route_count, lane, simdgroup); break;
        case 3u: qwen4_grouped_q4_k_rows<3>(weights, input, groups, output, group.x, group.y,
            blocks_per_row, out_dim, expert_count, route_count, lane, simdgroup); break;
        case 4u: qwen4_grouped_q4_k_rows<4>(weights, input, groups, output, group.x, group.y,
            blocks_per_row, out_dim, expert_count, route_count, lane, simdgroup); break;
        default: break;
    }
}

// Each lane scans the routes for one expert, then emits groups of up to four.
kernel void qwen4_group_expert_routes(
    device const uint* ids [[buffer(0)]],
    device uint* groups [[buffer(1)]],
    device uint* grid [[buffer(2)]],
    constant uint& route_count [[buffer(3)]],
    constant uint& output_groups [[buffer(4)]],
    uint expert [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint group_count;
    if (expert == 0u) atomic_store_explicit(&group_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint4 rows = uint4(0u);
    uint count = 0u;
    for (uint route = 0u; route < route_count; ++route) {
        if (ids[route] != expert) continue;
        rows[count++] = route;
        if (count == 4u) {
            const uint group = atomic_fetch_add_explicit(&group_count, 1u, memory_order_relaxed);
            device uint* descriptor = groups + group * 6u;
            descriptor[0] = expert;
            descriptor[1] = count;
            for (uint row = 0u; row < count; ++row) descriptor[row + 2u] = rows[row];
            count = 0u;
        }
    }
    if (count != 0u) {
        const uint group = atomic_fetch_add_explicit(&group_count, 1u, memory_order_relaxed);
        device uint* descriptor = groups + group * 6u;
        descriptor[0] = expert;
        descriptor[1] = count;
        for (uint row = 0u; row < count; ++row) descriptor[row + 2u] = rows[row];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (expert == 0u) {
        grid[0] = output_groups;
        grid[1] = atomic_load_explicit(&group_count, memory_order_relaxed);
        grid[2] = 1u;
    }
}
