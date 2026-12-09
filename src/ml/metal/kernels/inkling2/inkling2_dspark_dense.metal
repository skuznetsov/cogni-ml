#include <metal_stdlib>
using namespace metal;

static inline float inkling2_dspark_bf16_to_f32(ushort value) {
    return as_type<float>(((uint)value) << 16);
}

// Eight neighboring rows share each loaded BF16 weight. One simdgroup owns
// one output channel; its 32 lanes reduce F32 partial sums over the input
// width. The threadgroup computes an 8x8 output tile.
template <uint FixedRows>
static inline void inkling2_dspark_dense_tile(
    device const ushort* weights,
    device const float* input,
    device float* output,
    uint in_dim,
    uint out_dim,
    uint rows,
    uint first_row,
    uint column_tile,
    ushort lane,
    ushort simdgroup) {
    const uint output_column = column_tile * 8 + uint(simdgroup);
    if (output_column >= out_dim || (FixedRows == 0 && first_row >= rows)) return;

    device const ushort* weight_row = weights + output_column * in_dim;
    constexpr uint max_rows = FixedRows == 0 ? 8u : FixedRows;
    const uint row_count = FixedRows == 0 ? min(max_rows, rows - first_row) : max_rows;
    float sums[max_rows] = {0.0f};
    for (uint column = uint(lane); column < in_dim; column += 32) {
        const float weight = inkling2_dspark_bf16_to_f32(weight_row[column]);
        #pragma unroll
        for (uint row = 0; row < max_rows; ++row) {
            if (row < row_count) {
                sums[row] += input[(first_row + row) * in_dim + column] * weight;
            }
        }
    }

    #pragma unroll
    for (uint row = 0; row < max_rows; ++row) {
        if (row < row_count) {
            const float total = simd_sum(sums[row]);
            if (lane == 0) {
                output[(first_row + row) * out_dim + output_column] = total;
            }
        }
    }
}

kernel void inkling2_dspark_dense(
    device const ushort* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    inkling2_dspark_dense_tile<0>(weights, input, output, in_dim, out_dim, rows, group.y * 8, group.x, lane, simdgroup);
}

// The final draft layer and the Markov heads use one to three rows.
kernel void inkling2_dspark_dense_candidates(
    device const ushort* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    switch (rows) {
        case 1: inkling2_dspark_dense_tile<1>(weights, input, output, in_dim, out_dim, rows, 0u, group.x, lane, simdgroup); break;
        case 2: inkling2_dspark_dense_tile<2>(weights, input, output, in_dim, out_dim, rows, 0u, group.x, lane, simdgroup); break;
        case 3: inkling2_dspark_dense_tile<3>(weights, input, output, in_dim, out_dim, rows, 0u, group.x, lane, simdgroup); break;
    }
}

// Full draft blocks specialize eight rows so there are no row predicates
// in the accumulation loop.
kernel void inkling2_dspark_dense_rows8(
    device const ushort* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    inkling2_dspark_dense_tile<8>(weights, input, output, in_dim, out_dim, 8u, 0u, group.x, lane, simdgroup);
}

// Context absorption can specialize every complete row tile and handle the
// last partial tile in the same dispatch.
kernel void inkling2_dspark_dense_tiled(
    device const ushort* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& in_dim [[buffer(3)]],
    constant uint& out_dim [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint first_row = group.y * 8;
    if (group.y < rows / 8u) {
        inkling2_dspark_dense_tile<8>(weights, input, output, in_dim, out_dim, rows, first_row, group.x, lane, simdgroup);
    } else {
        inkling2_dspark_dense_tile<0>(weights, input, output, in_dim, out_dim, rows, first_row, group.x, lane, simdgroup);
    }
}
