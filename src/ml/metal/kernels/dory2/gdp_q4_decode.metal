// Dory validates 16-byte weight offsets. The Q4_K row stride and all
// quant windows preserve the 8-byte alignment needed by the packed loads.
kernel void dory2_mv_q4_k_decode(
    device const uint8_t* w_raw   [[buffer(0)]],
    device const float*   x       [[buffer(1)]],
    device       float*   output  [[buffer(2)]],
    constant     uint&    in_dim  [[buffer(3)]],
    constant     uint&    out_dim [[buffer(4)]],
    constant     uint&    batch   [[buffer(5)]],
    uint3  tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    // Adjacent groups use the same weight rows for different tokens.
    // The existing packed GEMV expects (weight group, token).
    simd_mv_q4k_f32_impl<true>(w_raw, x, output, in_dim, out_dim, batch, tgpig.yxz, tiisg, sgitg);
}

// Six disjoint projections share one dispatch. The X coordinate selects
// the verifier token and Y selects the weight group. Each projection keeps
// the same packed GEMV and its own output pitch as the single-token path.
kernel void dory2_gdp_q4_k_decode(
    device const uchar* wv [[buffer(0)]], device const uchar* wk [[buffer(1)]],
    device const uchar* wq [[buffer(2)]], device const uchar* wz [[buffer(3)]],
    device const uchar* wa [[buffer(4)]], device const uchar* wb [[buffer(5)]],
    device const float* input [[buffer(6)]], device float* mixed [[buffer(7)]],
    device float* z [[buffer(8)]], device float* alpha [[buffer(9)]],
    device float* beta [[buffer(10)]], constant uint& include_v [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint token = group.x;
    const uint row = group.y * 4u + (include_v ? 0u : 9216u);
    input += token * 3072u;
    mixed += token * 11264u;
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
        weights = wz; output = z + token * 3072u; start = 11264u; rows = 3072u;
    } else if (row < 14432u) {
        weights = wa; output = alpha + token * 96u; start = 14336u; rows = 96u;
    } else {
        weights = wb; output = beta + token * 288u; start = 14432u; rows = 288u;
    }
    const uint3 local_group = uint3((row - start) / 4u, 0u, 0u);
    simd_mv_q4k_f32_impl<true>(weights, input, output, 3072u, rows, 1u, local_group, lane, simd);
}
