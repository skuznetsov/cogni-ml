#include <metal_stdlib>
using namespace metal;

static inline ushort qwen4_q4_k_load_u16_le(
    device const uchar* bytes,
    ulong offset) {
    return ushort(bytes[offset]) | (ushort(bytes[offset + 1ul]) << 8);
}

static inline float qwen4_q4_k_load_f16_le(
    device const uchar* bytes,
    ulong offset) {
    return float(as_type<half>(qwen4_q4_k_load_u16_le(bytes, offset)));
}

// Decode the packed 6-bit scale and minimum for one of Q4_K's eight
// 32-value sub-blocks. This matches get_scale_min_k4_scalar in gemm_q4k.metal.
static inline uchar2 qwen4_q4_k_get_scale_min(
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

// One SIMD group computes one output channel; its 32 lanes cover the same
// position in each Q4_K 32-value sub-block. Four SIMD groups cover four
// output channels per threadgroup, matching qwen4_iq4_xs_expert_projection.
kernel void qwen4_q4_k_expert_projection(
    device const uchar* weights [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const uint* expert_ids [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint blocks_per_row = params[0];
    const uint out_dim = params[1];
    const uint expert_count = params[2];
    const uint routes_per_input = params[3];
    const uint route = group.y;
    const uint output_channel = group.x * 4u + uint(simdgroup);
    if (output_channel >= out_dim) return;

    const ulong output_index = ulong(route) * ulong(out_dim) + ulong(output_channel);
    const uint expert_id = expert_ids[ulong(route)];
    if (expert_id >= expert_count) {
        if (lane == 0) output[output_index] = as_type<float>(0x7fc00000u);
        return;
    }

    // Q4_K blocks store [d:f16][dmin:f16][scales:12][qs:128]. Widen every
    // tensor offset before multiplication so resident buffers cannot wrap 32-bit.
    const ulong block_bytes = 144ul;
    const ulong blocks_per_row_64 = ulong(blocks_per_row);
    const ulong row_bytes = blocks_per_row_64 * block_bytes;
    const ulong expert_bytes = ulong(out_dim) * row_bytes;
    const ulong expert_base = ulong(expert_id) * expert_bytes;
    const ulong output_row_base = expert_base + ulong(output_channel) * row_bytes;

    const uint input_row = route / routes_per_input;
    const ulong input_row_base = ulong(input_row) * blocks_per_row_64 * 256ul;
    float partial = 0.0f;

    for (uint block = 0; block < blocks_per_row; ++block) {
        const ulong block_offset = output_row_base + ulong(block) * block_bytes;
        const float d = qwen4_q4_k_load_f16_le(weights, block_offset);
        const float dmin = qwen4_q4_k_load_f16_le(weights, block_offset + 2ul);
        device const uchar* scales = weights + block_offset + 4ul;

        // Each scale/min pair describes 32 values. Q4_K packs each adjacent
        // pair into one 32-byte qs range: low nibbles first, then high nibbles.
        for (uint sub_block = 0; sub_block < 8u; ++sub_block) {
            const uchar2 scale_min = qwen4_q4_k_get_scale_min(sub_block, scales);
            const ulong packed_offset = block_offset + 16ul +
                                        ulong(sub_block / 2u) * 32ul + ulong(lane);
            const uint packed = uint(weights[packed_offset]);
            const uint code = (sub_block & 1u) == 0u ? (packed & 0x0fu) : (packed >> 4u);

            const float scaled = d * float(scale_min.x);
            const float minimum = dmin * float(scale_min.y);
            const float quantized = scaled * float(code) - minimum;
            const ulong input_index = input_row_base + ulong(block) * 256ul +
                                      ulong(sub_block) * 32ul + ulong(lane);
            partial += input[input_index] * quantized;
        }
    }

    const float total = simd_sum(partial);
    if (lane == 0) output[output_index] = total;
}

static inline uchar qwen4_q4_nr4_scale_byte(uint i, uint s0, uint s1, uint s2) {
    const uint word = i < 4u ? s0 : (i < 8u ? s1 : s2);
    return uchar((word >> ((i & 3u) * 8u)) & 0xffu);
}

static inline uchar2 qwen4_q4_nr4_scale_min(uint j, uint s0, uint s1, uint s2) {
    if (j < 4u) {
        return uchar2{uchar(qwen4_q4_nr4_scale_byte(j, s0, s1, s2) & 0x3fu),
                     uchar(qwen4_q4_nr4_scale_byte(j + 4u, s0, s1, s2) & 0x3fu)};
    }
    return uchar2{
        uchar((qwen4_q4_nr4_scale_byte(j + 4u, s0, s1, s2) & 0x0fu) |
              ((qwen4_q4_nr4_scale_byte(j - 4u, s0, s1, s2) >> 6u) << 4u)),
        uchar((qwen4_q4_nr4_scale_byte(j + 4u, s0, s1, s2) >> 4u) |
              ((qwen4_q4_nr4_scale_byte(j, s0, s1, s2) >> 6u) << 4u))
    };
}

// Each SIMD group handles four adjacent output rows, with one packed
// payload word per lane in each Q4_K block. The low and high nibbles
// share that single load across adjacent 32-value sub-blocks.
kernel void qwen4_q4_k_expert_projection_nr4(
    device const uchar* weights [[buffer(0)]],
    device const packed_float4* input [[buffer(1)]],
    device const uint* expert_ids [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint blocks = params[0];
    const uint out_dim = params[1];
    const uint expert_count = params[2];
    const uint routes_per_input = params[3];
    const uint route = group.y;
    const uint first_row = group.x * 16u + uint(simdgroup) * 4u;
    if (first_row >= out_dim) return;
    const uint rows = min(4u, out_dim - first_row);
    device float* destination = output + ulong(route) * out_dim + first_row;
    const uint expert = expert_ids[ulong(route)];
    if (expert >= expert_count) {
        if (lane == 0u) {
            for (uint row = 0u; row < rows; ++row) {
                destination[row] = as_type<float>(0x7fc00000u);
            }
        }
        return;
    }

    const ulong row_words = ulong(blocks) * 36ul;
    device const uint* first_weight = reinterpret_cast<device const uint*>(
        weights + (ulong(expert) * out_dim + first_row) * row_words * 4ul);
    device const packed_float4* first_input = input +
        ulong(route / routes_per_input) * ulong(blocks) * 64ul;
    const uint pair = uint(lane) >> 3u;
    const uint word_in_pair = uint(lane) & 7u;
    float accumulators[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint block = 0u; block < blocks; ++block) {
        device const packed_float4* x = first_input + ulong(block) * 64ul +
                                       ulong(pair) * 16ul + ulong(word_in_pair);
        const float4 input_even = float4(x[0]);
        const float4 input_odd = float4(x[8]);
        const float input_sum_even = (input_even.x + input_even.y) +
                                     (input_even.z + input_even.w);
        const float input_sum_odd = (input_odd.x + input_odd.y) +
                                    (input_odd.z + input_odd.w);
        device const uint* w = first_weight + ulong(block) * 36ul;

        #pragma unroll
        for (uint row = 0u; row < 4u; ++row) {
            if (row >= rows) break;
            device const uint* weight = w + ulong(row) * row_words;
            const half2 d_dmin_half = as_type<half2>(weight[0]);
            const float d = float(d_dmin_half.x);
            const float dmin = float(d_dmin_half.y);
            const uint s0 = weight[1];
            const uint s1 = weight[2];
            const uint s2 = weight[3];
            const uint packed = weight[4u + pair * 8u + word_in_pair];
            const uint even_sub_block = pair * 2u;
            const uchar2 even = qwen4_q4_nr4_scale_min(even_sub_block, s0, s1, s2);
            const uchar2 odd = qwen4_q4_nr4_scale_min(even_sub_block + 1u, s0, s1, s2);
            const float4 codes_even = float4(as_type<uchar4>(packed & 0x0f0f0f0fu));
            const float4 codes_odd = float4(as_type<uchar4>((packed >> 4u) & 0x0f0f0f0fu));
            const float even_dot = dot(input_even, codes_even);
            const float odd_dot = dot(input_odd, codes_odd);
            accumulators[row] +=
                even_dot * (d * float(even.x)) - input_sum_even * (dmin * float(even.y)) +
                odd_dot * (d * float(odd.x)) - input_sum_odd * (dmin * float(odd.y));
        }
    }

    #pragma unroll
    for (uint row = 0u; row < 4u; ++row) {
        if (row >= rows) break;
        const float total = simd_sum(accumulators[row]);
        if (lane == 0u) destination[row] = total;
    }
}

static inline float qwen4_q4_nr4_dot(device const uint* weight, uint packed, uint pair,
                                    float4 input_even, float4 input_odd,
                                    float input_sum_even, float input_sum_odd) {
    const half2 d_dmin_half = as_type<half2>(weight[0]);
    const float d = float(d_dmin_half.x);
    const float dmin = float(d_dmin_half.y);
    const uint s0 = weight[1];
    const uint s1 = weight[2];
    const uint s2 = weight[3];
    // Decode adjacent sub-blocks together. Each metadata byte is independent.
    const uint shift = (pair & 1u) * 16u;
    const uint low = s2 >> shift;
    const uint scale_low = s0 >> shift;
    const uint min_low = s1 >> shift;
    const uint both_scales = pair < 2u ? (scale_low & 0x3f3fu) :
        ((low & 0x0f0fu) | ((scale_low >> 2u) & 0x3030u));
    const uint both_mins = pair < 2u ? (min_low & 0x3f3fu) :
        (((low >> 4u) & 0x0f0fu) | ((min_low >> 2u) & 0x3030u));
    const uchar2 even = uchar2(uchar(both_scales), uchar(both_mins));
    const uchar2 odd = uchar2(uchar(both_scales >> 8u), uchar(both_mins >> 8u));
    const float4 codes_even = float4(as_type<uchar4>(packed & 0x0f0f0f0fu));
    const float4 codes_odd = float4(as_type<uchar4>((packed >> 4u) & 0x0f0f0f0fu));
    const float even_dot = dot(input_even, codes_even);
    const float odd_dot = dot(input_odd, codes_odd);
    return even_dot * (d * float(even.x)) - input_sum_even * (dmin * float(even.y)) +
        odd_dot * (d * float(odd.x)) - input_sum_odd * (dmin * float(odd.y));
}

kernel void qwen4_q4_k_expert_projection_nr4_pair_blocks(
    device const uchar* weights [[buffer(0)]],
    device const packed_float4* input [[buffer(1)]],
    device const uint* expert_ids [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    const uint blocks = 2u;
    const uint out_dim = params[1];
    const uint expert_count = params[2];
    const uint routes_per_input = params[3];
    const uint route = group.y;
    const uint first_row = group.x * 16u + uint(simdgroup) * 4u;
    if (first_row >= out_dim) return;
    const uint rows = min(4u, out_dim - first_row);
    device float* destination = output + ulong(route) * out_dim + first_row;
    const uint expert = expert_ids[ulong(route)];
    if (expert >= expert_count) {
        if (lane == 0u) {
            for (uint row = 0u; row < rows; ++row) {
                destination[row] = as_type<float>(0x7fc00000u);
            }
        }
        return;
    }

    const ulong row_words = ulong(blocks) * 36ul;
    device const uint* first_weight = reinterpret_cast<device const uint*>(
        weights + (ulong(expert) * out_dim + first_row) * row_words * 4ul);
    device const packed_float4* first_input = input +
        ulong(route / routes_per_input) * ulong(blocks) * 64ul;
    const uint pair = uint(lane) >> 3u;
    const uint word_in_pair = uint(lane) & 7u;
    float accumulators[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    // Issue both packed loads before accumulating either block.
    // Each row still adds its two contributions in block order.
    device const packed_float4* x = first_input + ulong(pair) * 16ul + ulong(word_in_pair);
    const float4 input_even = float4(x[0]);
    const float4 input_odd = float4(x[8]);
    const float input_sum_even = (input_even.x + input_even.y) +
                                 (input_even.z + input_even.w);
    const float input_sum_odd = (input_odd.x + input_odd.y) +
                                (input_odd.z + input_odd.w);
    const float4 input_even_next = float4(x[64]);
    const float4 input_odd_next = float4(x[72]);
    const float input_sum_even_next = (input_even_next.x + input_even_next.y) +
                                      (input_even_next.z + input_even_next.w);
    const float input_sum_odd_next = (input_odd_next.x + input_odd_next.y) +
                                     (input_odd_next.z + input_odd_next.w);

    #pragma unroll
    for (uint row = 0u; row < 4u; ++row) {
        if (row >= rows) break;
        device const uint* weight = first_weight + ulong(row) * 72ul;
        device const uint* weight_next = weight + 36ul;
        const uint packed = weight[4u + pair * 8u + word_in_pair];
        const uint packed_next = weight_next[4u + pair * 8u + word_in_pair];
        accumulators[row] += qwen4_q4_nr4_dot(weight, packed, pair,
            input_even, input_odd, input_sum_even, input_sum_odd);
        accumulators[row] += qwen4_q4_nr4_dot(weight_next, packed_next, pair,
            input_even_next, input_odd_next, input_sum_even_next, input_sum_odd_next);
    }

    #pragma unroll
    for (uint row = 0u; row < 4u; ++row) {
        if (row >= rows) break;
        const float total = simd_sum(accumulators[row]);
        if (lane == 0u) destination[row] = total;
    }
}
