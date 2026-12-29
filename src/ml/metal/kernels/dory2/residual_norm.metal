#include <metal_stdlib>
using namespace metal;

// Apply the pending gated residual before computing the next modulated RMS.
// The host dispatches one 256-thread threadgroup for one decode row.
kernel void dory2_residual_norm(device float *hidden [[buffer(0)]],
                                device const float *delta [[buffer(1)]],
                                device const float *gate [[buffer(2)]],
                                device const float *weight [[buffer(3)]],
                                device float *out [[buffer(4)]],
                                device const float *gamma [[buffer(5)]],
                                device const float *beta [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[8];
    float values[12], weights[12], gammas[12], betas[12], sum = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 12; ++j) {
        const uint i = tid + j * 256;
        // Match the contracted multiply-add in dory2_residual. Rounding
        // the product separately changes hidden and the next RMS sum.
        const float value = fma(1.0f + gate[i], delta[i], hidden[i]);
        hidden[i] = value;
        values[j] = value;
        weights[j] = weight[i];
        gammas[j] = gamma[i];
        betas[j] = beta[i];
        sum += value * value;
    }
    const float inv = dory2_rms_inverse(sum, sums, lane, sg);
    #pragma unroll
    for (uint j = 0; j < 12; ++j) {
        const float normalized = (values[j] * inv) * weights[j];
        out[tid + j * 256] = normalized * (1.0f + gammas[j]) + betas[j];
    }
}
