// Compiled with shared/gemm_q4k.metal. A group owns four rows and
// never straddles two matrices. Q6_K values use their own GEMV.
kernel void dory2_gdp_q4_k_decode(
    device const uchar* wv [[buffer(0)]], device const uchar* wk [[buffer(1)]],
    device const uchar* wq [[buffer(2)]], device const uchar* wz [[buffer(3)]],
    device const uchar* wa [[buffer(4)]], device const uchar* wb [[buffer(5)]],
    device const float* input [[buffer(6)]], device float* mixed [[buffer(7)]],
    device float* z [[buffer(8)]], device float* alpha [[buffer(9)]],
    device float* beta [[buffer(10)]], constant uint& include_v [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 4u + (include_v ? 0u : 9216u);
    device const uchar* weights;
    device float* output;
    uint start, rows;
    if (row < 9216u) {
        weights = wv; output = mixed; start = 0u; rows = 9216u;
    } else if (row < 10752u) {
        weights = wk; output = mixed + 9216u; start = 9216u; rows = 1536u;
    } else if (row < 11264u) {
        weights = wq; output = mixed + 10752u; start = 10752u; rows = 512u;
    } else if (row < 14336u) {
        weights = wz; output = z; start = 11264u; rows = 3072u;
    } else if (row < 14432u) {
        weights = wa; output = alpha; start = 14336u; rows = 96u;
    } else {
        weights = wb; output = beta; start = 14432u; rows = 288u;
    }
    group.x = (row - start) / 4u;
    simd_mv_q4k_f32_impl(weights, input, output, 3072u, rows, 1u, group, lane, simd);
}
