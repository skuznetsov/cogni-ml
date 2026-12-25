// Dory validates 16-byte weight offsets. The Q4_K row stride and all
// quant windows preserve the 8-byte alignment needed by the packed loads.
template<bool Relu2>
kernel void dory2_mv_q4_k_decode_impl(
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
    simd_mv_q4k_f32_impl<Q4KMatVec::WordScales, Relu2>(w_raw, x, output, in_dim, out_dim, batch, tgpig.yxz, tiisg, sgitg);
}

using Dory2Q4MatVec = void(device const uint8_t*, device const float*, device float*,
                           constant uint&, constant uint&, constant uint&, uint3, ushort, ushort);
template [[host_name("dory2_mv_q4_k_decode")]] kernel Dory2Q4MatVec dory2_mv_q4_k_decode_impl<false>;
template [[host_name("dory2_mv_q4_k_relu2")]] kernel Dory2Q4MatVec dory2_mv_q4_k_decode_impl<true>;

// Six disjoint projections share one dispatch. The X coordinate selects
// the verifier token and Y selects the weight group. V can use Q6_K,
// while K/Q/Z/alpha/beta always use the packed Q4_K GEMV.
template<bool VQ6>
kernel void dory2_gdp_decode(
    device const uchar* wv [[buffer(0)]], device const uchar* wk [[buffer(1)]],
    device const uchar* wq [[buffer(2)]], device const uchar* wz [[buffer(3)]],
    device const uchar* wa [[buffer(4)]], device const uchar* wb [[buffer(5)]],
    device const float* input [[buffer(6)]], device float* mixed [[buffer(7)]],
    device float* z [[buffer(8)]], device float* alpha [[buffer(9)]],
    device float* beta [[buffer(10)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint token = group.x;
    input += token * 3072u;
    mixed += token * 11264u;
    // Two SIMD groups each compute three V rows from the same input.
    constexpr uint v_groups = VQ6 ? 9216u / 6u : 0u;
    if (group.y < v_groups) {
        simd_mv_q6k_f32_rows<false, 3, 2>(wv, input, mixed, 3072u, 9216u, 1u, uint3(group.y, 0, 0), lane, simd);
        return;
    }
    // The Q4_K suffix still starts at K after a Q6_K prefix.
    const uint row = (group.y - v_groups) * 4u + (VQ6 ? 9216u : 0u);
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
    simd_mv_q4k_f32_impl<Q4KMatVec::Packed>(weights, input, output, 3072u, rows, 1u, local_group, lane, simd);
}

using Dory2GDPDecode = void(device const uchar*, device const uchar*, device const uchar*,
                             device const uchar*, device const uchar*, device const uchar*,
                             device const float*, device float*, device float*, device float*, device float*,
                             uint3, ushort, ushort);
template [[host_name("dory2_gdp_q4_k_decode")]] kernel Dory2GDPDecode dory2_gdp_decode<false>;
template [[host_name("dory2_gdp_q6_k_decode")]] kernel Dory2GDPDecode dory2_gdp_decode<true>;

kernel void dory2_adapter_down(
    device const uchar* weights [[buffer(0)]], device const float* x [[buffer(1)]],
    device float* down [[buffer(2)]], device const float* gate [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    simd_mv_q4k_f32_impl<Q4KMatVec::AdapterDown>(weights, x, down, 3072u, 256u, 1u, group, lane, simd, gate);
}

kernel void dory2_adapter_up(
    device const uchar* weights [[buffer(0)]], device const float* down [[buffer(1)]],
    device float* x [[buffer(2)]], uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort simd [[simdgroup_index_in_threadgroup]])
{
    simd_mv_q4k_f32_impl<Q4KMatVec::AdapterUp>(weights, down, x, 256u, 3072u, 1u, group, lane, simd);
}

kernel void dory2_q6_k_down_residual(
    device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *hidden [[buffer(2)]], device const float *gate [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    simd_mv_q6k_f32_rows<true, 1, 4>(w, x, hidden, 12288u, 3072u, 1u, group, lane, simd, gate);
}
