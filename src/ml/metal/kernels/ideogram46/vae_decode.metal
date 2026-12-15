#include <metal_stdlib>
using namespace metal;

static inline float ideogram46_vae_bf16(float value) {
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        return value;
    }
    const uint rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    return as_type<float>(rounded);
}

// Convert the denoiser's [1024,128] patch-major FP32 latent directly into the
// VAE's [1,64,64,32] NHWC input. This is the GPU equivalent of
// VaeDecode::Latent.unpack: restore per-feature latent statistics and round to
// BF16 before the first convolution, without staging latent activations on CPU.
kernel void ideogram46_vae_unpack_latent(
    device const float* token_major [[buffer(0)]],
    device float* nhwc [[buffer(1)]],
    constant float* latent_shift [[buffer(2)]],
    constant float* latent_scale [[buffer(3)]],
    device atomic_uint* status [[buffer(4)]],
    uint index [[thread_position_in_grid]])
{
    constexpr uint Grid = 32u;
    constexpr uint Patch = 2u;
    constexpr uint Channels = 32u;
    constexpr uint Features = Patch * Patch * Channels;
    constexpr uint Height = Grid * Patch;
    constexpr uint Width = Grid * Patch;
    constexpr uint Count = Height * Width * Channels;
    if (index >= Count) return;

    const uint channel = index % Channels;
    const uint pixel = index / Channels;
    const uint x = pixel % Width;
    const uint y = pixel / Width;
    const uint token = (y / Patch) * Grid + x / Patch;
    const uint feature = ((y % Patch) * Patch + x % Patch) * Channels + channel;
    const float value = token_major[token * Features + feature];
    if (!isfinite(value)) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
    }

    // Keep the multiply and add as separate FP32 operations to match Crystal's
    // scalar implementation before BF16 rounding (and prevent contraction).
    volatile float scaled = value * latent_scale[feature];
    volatile float shifted = scaled + latent_shift[feature];
    nhwc[index] = ideogram46_vae_bf16(shifted);
}

kernel void ideogram46_vae_round_bf16(
    device float* values [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < count) {
        values[index] = ideogram46_vae_bf16(values[index]);
    }
}

kernel void ideogram46_vae_silu(
    device float* values [[buffer(0)]],
    constant uint& count [[buffer(1)]],
    uint index [[thread_position_in_grid]])
{
    if (index < count) {
        const float x = values[index];
        float sigmoid;
        if (x >= 0.0f) {
            sigmoid = 1.0f / (1.0f + exp(-x));
        } else {
            const float exponential = exp(x);
            sigmoid = exponential / (1.0f + exponential);
        }
        const float sigmoid_bf16 = ideogram46_vae_bf16(sigmoid);
        values[index] = ideogram46_vae_bf16(x * sigmoid_bf16);
    }
}

kernel void ideogram46_vae_residual_add(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    if (index < count) {
        output[index] = ideogram46_vae_bf16(left[index] + right[index]);
    }
}

kernel void ideogram46_vae_group_norm(
    device const float* input [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& height [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& channels [[buffer(6)]],
    constant uint& groups [[buffer(7)]],
    constant float& epsilon [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint threads [[threads_per_threadgroup]])
{
    constexpr uint Threads = 256;
    constexpr uint Simdgroups = Threads / 32;
    threadgroup float partials[Simdgroups];
    threadgroup float mean_value;
    threadgroup float inverse_std;

    if (groups == 0 || channels % groups != 0 || group >= groups) {
        return;
    }

    const uint spatial = height * width;
    const uint channels_per_group = channels / groups;
    const uint elements = spatial * channels_per_group;
    const uint channel_start = group * channels_per_group;

    float local_sum = 0.0f;
    for (uint element = tid; element < elements; element += threads) {
        const uint pixel = element / channels_per_group;
        const uint channel = channel_start + element % channels_per_group;
        local_sum += input[pixel * channels + channel];
    }
    const float simd_sum_value = simd_sum(local_sum);
    if (lane == 0) {
        partials[simd] = simd_sum_value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float sum = simd_sum(lane < Simdgroups ? partials[lane] : 0.0f);
        if (lane == 0) {
            mean_value = sum / float(elements);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_variance = 0.0f;
    for (uint element = tid; element < elements; element += threads) {
        const uint pixel = element / channels_per_group;
        const uint channel = channel_start + element % channels_per_group;
        const float delta = input[pixel * channels + channel] - mean_value;
        local_variance += delta * delta;
    }
    const float simd_variance = simd_sum(local_variance);
    if (lane == 0) {
        partials[simd] = simd_variance;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const float variance_sum = simd_sum(lane < Simdgroups ? partials[lane] : 0.0f);
        if (lane == 0) {
            inverse_std = rsqrt(variance_sum / float(elements) + epsilon);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint element = tid; element < elements; element += threads) {
        const uint pixel = element / channels_per_group;
        const uint channel = channel_start + element % channels_per_group;
        const float normalized = (input[pixel * channels + channel] - mean_value) * inverse_std;
        output[pixel * channels + channel] = ideogram46_vae_bf16(normalized * gamma[channel] + beta[channel]);
    }
}

kernel void ideogram46_vae_pad_bottom_right(
    device const float *input [[buffer(0)]],
    device float *output [[buffer(1)]],
    constant uint &height [[buffer(2)]],
    constant uint &width [[buffer(3)]],
    constant uint &channels [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    uint padded_width = width + 1;
    if (index >= (height + 1) * padded_width * channels) {
        return;
    }
    uint pixel = index / channels;
    uint x = pixel % padded_width;
    uint y = pixel / padded_width;
    output[index] = (x < width && y < height)
        ? input[(y * width + x) * channels + index % channels]
        : 0.0f;
}

// Full-key attention with bounded device scratch for grids exceeding threadgroup memory.
kernel void ideogram46_vae_attention_global_scores(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* output [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    constant uint& first_query [[buffer(8)]],
    threadgroup float* shared_v [[threadgroup(0)]],
    uint bh_i [[threadgroup_position_in_grid]],  // batch_head * seq_len + query_i
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint bh = 0;
    uint i = first_query + bh_i;
    device float* shared_scores = scores + bh_i * seq_len;

    uint Q_offset = bh * seq_len * head_dim;
    uint K_offset = bh * seq_len * head_dim;
    uint V_offset = bh * seq_len * head_dim;

    // Step 1: Compute attention scores (parallelized over key positions)
    float local_max = -INFINITY;
    for (uint j = tid; j < seq_len; j += tg_size) {
        float score = 0.0f;
        for (uint k = 0; k < head_dim; k++) {
            score += Q[Q_offset + i * head_dim + k] * K[K_offset + j * head_dim + k];
        }
        score *= scale;
        shared_scores[j] = score;
        local_max = max(local_max, score);
    }

    // Reduce to find global max
    shared_v[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    for (uint stride = tg_size / 2; stride > 0; stride /= 2) {
        if (tid < stride && tid + stride < tg_size) {
            shared_v[tid] = max(shared_v[tid], shared_v[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    float max_score = shared_v[0];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // Step 2: Compute softmax (exp and sum)
    float local_sum = 0.0f;
    for (uint j = tid; j < seq_len; j += tg_size) {
        float attn = exp(shared_scores[j] - max_score);
        shared_scores[j] = attn;  // Store attention weights
        local_sum += attn;
    }

    // Reduce sum
    shared_v[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    for (uint stride = tg_size / 2; stride > 0; stride /= 2) {
        if (tid < stride && tid + stride < tg_size) {
            shared_v[tid] += shared_v[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    float sum_exp = shared_v[0];
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // Normalize attention weights
    for (uint j = tid; j < seq_len; j += tg_size) {
        shared_scores[j] /= sum_exp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // Step 3: Compute output = attention @ V (parallelized over head_dim)
    for (uint d = tid; d < head_dim; d += tg_size) {
        float out_val = 0.0f;
        for (uint j = 0; j < seq_len; j++) {
            out_val += shared_scores[j] * V[V_offset + j * head_dim + d];
        }
        output[bh * seq_len * head_dim + i * head_dim + d] = out_val;
    }
}
