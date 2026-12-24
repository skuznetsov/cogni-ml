#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Qwen4's blocked layout with BF16 weights, FP32 inputs, strided outputs
// and masked tails. One SIMD group owns an entire 16x8 tile or a 16 by C/2
// subtile. The host binds four threads per token and K divisible by 128.
template<uint C, uint T>
inline void dory_tile(device const ushort4* weights, device const float4* input, device float* output,
                      uint in_dim, uint out_dim, uint tokens, uint out_stride, uint3 group,
                      uint tid, ushort simd, threadgroup float* weight_tiles, threadgroup float* input_tiles)
{
    constexpr uint step = 32, fragments = T / 8, threads = T * 4;
    constexpr uint threads_per_channel = threads / C;
    constexpr uint weights_per_thread = step / threads_per_channel;
    constexpr uint weight_vectors = weights_per_thread / 4;
    constexpr uint wfrags = T == 8 ? C / 8 : C / 16, xfrags = T == 8 ? 1 : 2;
    static_assert((C == 16 && (T == 8 || T == 16)) ||
                  ((C == 32 || C == 64) && T == 32), "Unsupported tile");
    const uint first_channel = group.x * C;
    const uint first_row = group.y * T;
    const uint weight_row = tid / threads_per_channel;
    const uint weight_k = tid % threads_per_channel * weights_per_thread;
    const uint input_row = tid / 4;
    const uint input_k = tid % 4 * 8;
    const uint channel_base = (uint(simd) % 2) * (C / 2);
    const uint row_base = (uint(simd) / 2) * 16;
    const uint stride4 = in_dim / 4;
    // Replicate an in-bounds row for padded lanes. The epilogue only stores
    // real cells, so a tail needs no conditionals inside the K loop.
    const device ushort4* weight_data =
        weights + ulong(min(first_channel + weight_row, out_dim - 1)) * stride4 + weight_k / 4;
    const device float4* input_data =
        input + ulong(min(first_row + input_row, tokens - 1)) * stride4 + input_k / 4;
    threadgroup float* weight_stage = weight_tiles
        + (weight_k / 8 * (C / 8) + weight_row / 8) * 64 + weight_row % 8;
    threadgroup float* input_stage = input_tiles
        + (input_k / 8 * fragments + input_row / 8) * 64 + input_row % 8 * 8;

    simdgroup_float8x8 acc[xfrags * wfrags];
    #pragma unroll
    for (uint i = 0; i < xfrags * wfrags; ++i)
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (uint k = 0; k < in_dim; k += step) {
        // Prefetch into registers before the barrier that protects scratch reuse.
        float4 decoded[weight_vectors];
        const uint k4 = k / 4;
        #pragma unroll
        for (uint v = 0; v < weight_vectors; ++v)
            decoded[v] = as_type<float4>(uint4(weight_data[k4 + v]) << 16);
        const float4 left = input_data[k4];
        const float4 right = input_data[k4 + 1];

        if (T == 8) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
        // Scratch contains contiguous 8x8 fragments. Weight fragments are
        // transposed here, so SIMD loads do not need a transpose operation.
        #pragma unroll
        for (uint v = 0; v < weight_vectors; ++v) {
            #pragma unroll
            for (uint lane = 0; lane < 4; ++lane)
                weight_stage[(v / 2) * (C / 8) * 64 + (v % 2 * 4 + lane) * 8] = decoded[v][lane];
        }
        *reinterpret_cast<threadgroup packed_float4*>(input_stage) = packed_float4(left);
        *reinterpret_cast<threadgroup packed_float4*>(input_stage + 4) = packed_float4(right);
        if (T == 8) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint part = 0; part < step / 8; ++part) {
            simdgroup_float8x8 w[wfrags], x[xfrags];
            const threadgroup float* ws = weight_tiles
                + (part * (C / 8) + channel_base / 8) * 64;
            const threadgroup float* xs = input_tiles
                + (part * fragments + row_base / 8) * 64;
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < wfrags; ++i) simdgroup_load(w[i], ws + i * 64, 8);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < xfrags; ++i) simdgroup_load(x[i], xs + i * 64, 8);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < xfrags * wfrags; ++i)
                simdgroup_multiply_accumulate(acc[i], x[i / wfrags], w[i % wfrags], acc[i]);
        }
    }

    if (first_channel + C <= out_dim && first_row + T <= tokens) {
        device float* dest = output + (first_row + row_base) * out_stride + first_channel + channel_base;
        #pragma unroll
        for (uint i = 0; i < xfrags * wfrags; ++i)
            simdgroup_store(acc[i], dest + (i / wfrags * 8) * out_stride + i % wfrags * 8, out_stride);
        return;
    }

    // Reuse W scratch only after every group has read its last fragment.
    if (T == 8) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < xfrags * wfrags; ++i)
        simdgroup_store(acc[i], weight_tiles + (row_base + i / wfrags * 8) * C + channel_base + i % wfrags * 8, C);
    if (T == 8) simdgroup_barrier(mem_flags::mem_threadgroup);
    else threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < C * T; i += threads) {
        const uint t = first_row + i / C, c = first_channel + i % C;
        if (t < tokens && c < out_dim) output[t * out_stride + c] = weight_tiles[i];
    }
}

template<uint C, uint T>
kernel void dory_project(
    device const ushort4* weights [[buffer(0)]], device const float4* input [[buffer(1)]],
    device float* output [[buffer(2)]], constant uint& width [[buffer(3)]],
    constant uint& rows [[buffer(4)]], constant uint& tokens [[buffer(5)]],
    constant uint& stride [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort simd [[simdgroup_index_in_threadgroup]])
{
    threadgroup float wf[C * 32], xf[T * 32];
    dory_tile<C, T>(weights, input, output, width, rows, tokens, stride, group, tid, simd, wf, xf);
}

using DoryProjection = void(device const ushort4*, device const float4*, device float*,
    constant uint&, constant uint&, constant uint&, constant uint&, uint3, uint, ushort);
template [[host_name("dory2_mm_16x8")]] kernel DoryProjection dory_project<16, 8>;
template [[host_name("dory2_mm_16x16")]] kernel DoryProjection dory_project<16, 16>;
template [[host_name("dory2_mm_32x32")]] kernel DoryProjection dory_project<32, 32>;
template [[host_name("dory2_mm_64x32")]] kernel DoryProjection dory_project<64, 32>;

// Each group accesses one original GDP matrix. The final two projections
// may each end in a partial tile. Their output strides remain unpadded.
template<uint C, uint T>
kernel void dory_gdp_project(
    device const ushort4* wv [[buffer(0)]], device const ushort4* wk [[buffer(1)]],
    device const ushort4* wq [[buffer(2)]], device const ushort4* wz [[buffer(3)]],
    device const ushort4* wa [[buffer(4)]], device const ushort4* wb [[buffer(5)]],
    device const float4* input [[buffer(6)]], device float* mixed [[buffer(7)]],
    device float* z [[buffer(8)]], device float* alpha [[buffer(9)]],
    device float* beta [[buffer(10)]], constant uint& tokens [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]])
{
    device const ushort4 *w;
    device float *out;
    uint rows, stride;
    constexpr uint k = 9216 / C, q = 10752 / C, gate = 11264 / C;
    constexpr uint a = 14336 / C, b = a + (96 + C - 1) / C;
    if (group.x < k) {
        w = wv; out = mixed; rows = 9216; stride = 11264;
    } else if (group.x < q) {
        group.x -= k; w = wk; out = mixed + 9216; rows = 1536; stride = 11264;
    } else if (group.x < gate) {
        group.x -= q; w = wq; out = mixed + 10752; rows = 512; stride = 11264;
    } else if (group.x < a) {
        group.x -= gate; w = wz; out = z; rows = stride = 3072;
    } else if (group.x < b) {
        group.x -= a; w = wa; out = alpha; rows = stride = 96;
    } else {
        group.x -= b; w = wb; out = beta; rows = stride = 288;
    }
    threadgroup float wf[C * 32], xf[T * 32];
    dory_tile<C, T>(w, input, out, 3072, rows, tokens, stride, group, tid, simd, wf, xf);
}

using DoryGDP = void(device const ushort4*, device const ushort4*, device const ushort4*,
    device const ushort4*, device const ushort4*, device const ushort4*, device const float4*,
    device float*, device float*, device float*, device float*, constant uint&, uint3, uint, ushort);
template [[host_name("dory2_gdp_mm_16x8")]] kernel DoryGDP dory_gdp_project<16, 8>;
template [[host_name("dory2_gdp_mm_16x16")]] kernel DoryGDP dory_gdp_project<16, 16>;
template [[host_name("dory2_gdp_mm_64x32")]] kernel DoryGDP dory_gdp_project<64, 32>;
