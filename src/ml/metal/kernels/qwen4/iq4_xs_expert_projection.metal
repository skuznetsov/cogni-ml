#include <metal_stdlib>
using namespace metal;

static inline ushort qwen4_iq4_xs_load_u16_le(
    device const uchar* bytes,
    ulong offset) {
    return ushort(bytes[offset]) | (ushort(bytes[offset + 1ul]) << 8);
}

static inline float qwen4_iq4_xs_load_f16_le(
    device const uchar* bytes,
    ulong offset) {
    return float(as_type<half>(qwen4_iq4_xs_load_u16_le(bytes, offset)));
}

// IQ4_NL's signed codebook, used by every IQ4_XS scale group.
constant int8_t qwen4_iq4_xs_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

// One SIMD group computes one output channel. Each lane accumulates one
// element from each 32-value IQ4_XS group in every 256-value block, then the
// SIMD reduction produces the row dot product without materializing weights.
kernel void qwen4_iq4_xs_expert_projection(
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

    // Weight storage is [expert][out][block], with 136 bytes per IQ4_XS
    // block. Widen before each product so large resident tensors do not wrap
    // 32-bit element or byte offsets.
    const ulong block_bytes = 136ul;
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
        const float d = qwen4_iq4_xs_load_f16_le(weights, block_offset);
        const ushort scales_h = qwen4_iq4_xs_load_u16_le(weights, block_offset + 2ul);

        // Each 32-value group has its own signed 6-bit scale. Its first 16
        // values use packed low nibbles; its second 16 use high nibbles.
        for (uint scale_group = 0; scale_group < 8u; ++scale_group) {
            const uint scales_l_byte = uint(weights[
                block_offset + 4ul + ulong(scale_group / 2u)]);
            const uint scale_low = (scales_l_byte >> ((scale_group & 1u) * 4u)) & 0x0fu;
            const uint scale_high = (uint(scales_h) >> (scale_group * 2u)) & 0x03u;
            const int signed_scale = int(scale_low | (scale_high << 4u)) - 32;
            const float group_scale = d * float(signed_scale);

            const uint lane_in_half = uint(lane) & 0x0fu;
            const uint packed_byte = uint(weights[
                block_offset + 8ul + ulong(scale_group) * 16ul + ulong(lane_in_half)]);
            const uint code = (lane < 16u) ? (packed_byte & 0x0fu) : (packed_byte >> 4u);
            const float quantized = group_scale * float(qwen4_iq4_xs_values[code]);

            const ulong input_index = input_row_base + ulong(block) * 256ul +
                                      ulong(scale_group) * 32ul + ulong(lane);
            partial += input[input_index] * quantized;
        }
    }

    const float total = simd_sum(partial);
    if (lane == 0) output[output_index] = total;
}

static inline float4 qwen4_iq4_xs_nr4_lookup(uint packed, threadgroup const float* values) {
    const uchar4 indices = as_type<uchar4>(packed & 0x0f0f0f0fu);
    return float4(values[indices.x], values[indices.y], values[indices.z], values[indices.w]);
}

static inline void qwen4_iq4_xs_fill_lookup(threadgroup float* values, uint tid) {
    if (tid < 16u) values[tid] = float(qwen4_iq4_xs_values[tid]);
}

static inline void qwen4_iq4_xs_fill_lookup(threadgroup half2* values, uint tid) {
    // The signed integer codes are exact in half. Each entry decodes both
    // nibbles, and the dot products still operate on float.
    for (uint code = tid; code < 256u; code += 128u) {
        values[code] = half2(qwen4_iq4_xs_values[code & 15u], qwen4_iq4_xs_values[code >> 4u]);
    }
}

struct Qwen4IQ4Pair {
    float4 low;
    float4 high;
};

static inline Qwen4IQ4Pair qwen4_iq4_xs_nr4_codes(uint packed, threadgroup const float* values) {
    return {qwen4_iq4_xs_nr4_lookup(packed, values), qwen4_iq4_xs_nr4_lookup(packed >> 4u, values)};
}

static inline Qwen4IQ4Pair qwen4_iq4_xs_nr4_codes(uint packed, threadgroup const half2* values) {
    const uchar4 codes = as_type<uchar4>(packed);
    const float2 a = float2(values[codes.x]);
    const float2 b = float2(values[codes.y]);
    const float2 c = float2(values[codes.z]);
    const float2 d = float2(values[codes.w]);
    return {float4(a.x, b.x, c.x, d.x), float4(a.y, b.y, c.y, d.y)};
}

template <typename LookupEntry, bool FullRows = false>
static inline float4 qwen4_iq4_xs_nr4_dots(
    device const uint* weights, device const packed_float4* input,
    uint blocks, uint out_dim, uint expert, uint first_row, uint rows,
    uint route, uint routes_per_input, ushort lane, threadgroup const LookupEntry* values) {
    const uint lane_block = uint(lane) / 16u;
    const uint scale_group = (uint(lane) % 16u) / 2u;
    const uint half_group = uint(lane) % 2u;
    const uint scale_shift = 4u * scale_group;
    const uint high_shift = 16u + 2u * scale_group;
    const ulong row_words = ulong(blocks) * 34ul;
    device const uint* first_weight = weights + (ulong(expert) * out_dim + first_row) * row_words;
    device const packed_float4* first_input = input + ulong(route / routes_per_input) * blocks * 64ul;
    float4 accumulators(0.0f);

    for (uint block = lane_block; block < blocks; block += 2u) {
        device const packed_float4* x = first_input + ulong(block) * 64ul + scale_group * 8u + half_group * 2u;
        const float4 xlo0 = float4(x[0]);
        const float4 xlo1 = float4(x[1]);
        const float4 xhi0 = float4(x[4]);
        const float4 xhi1 = float4(x[5]);
        device const uint* w = first_weight + ulong(block) * 34ul;

        #pragma unroll
        for (uint row = 0; row < 4u; ++row) {
            if (!FullRows && row >= rows) break;
            device const uint* weight = w + ulong(row) * row_words;
            const uint header = weight[0];
            const uint scale_lo = (weight[1] >> scale_shift) & 15u;
            const uint scale_hi = (header >> high_shift) & 3u;
            const float scale = float(as_type<half>(ushort(header))) * float(int(scale_lo | (scale_hi << 4u)) - 32);
            const uint packed0 = weight[2u + scale_group * 4u + half_group * 2u];
            const uint packed1 = weight[3u + scale_group * 4u + half_group * 2u];
            const auto codes0 = qwen4_iq4_xs_nr4_codes(packed0, values);
            const auto codes1 = qwen4_iq4_xs_nr4_codes(packed1, values);
            float4 products = xlo0 * codes0.low;
            products += xhi0 * codes0.high;
            products += xlo1 * codes1.low;
            products += xhi1 * codes1.high;
            accumulators[row] += scale * ((products.x + products.y) + (products.z + products.w));
        }
    }

    return accumulators;
}

// Each SIMD group projects up to four rows. Sixteen lanes cover one block,
// each taking eight consecutive packed bytes and both corresponding halves
// of the input. The same input fragment is reused for all four rows.
template <typename LookupEntry>
static inline void qwen4_iq4_xs_expert_projection_nr4_row_group(
    device const uint* weights,
    device const packed_float4* input,
    device const uint* expert_ids,
    device float* output,
    constant uint* params,
    uint2 group,
    ushort thread_index,
    ushort lane,
    ushort simdgroup,
    threadgroup LookupEntry* values) {
    qwen4_iq4_xs_fill_lookup(values, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint blocks = params[0];
    const uint out_dim = params[1];
    const uint first_row = group.x * 16u + uint(simdgroup) * 4u;
    if (first_row >= out_dim) return;
    const uint rows = min(4u, out_dim - first_row);
    device float* destination = output + ulong(group.y) * out_dim + first_row;
    const uint expert = expert_ids[group.y];
    if (expert >= params[2]) {
        if (lane == 0) {
            for (uint row = 0; row < rows; ++row) destination[row] = as_type<float>(0x7fc00000u);
        }
        return;
    }

    const float4 accumulators = qwen4_iq4_xs_nr4_dots(weights, input, blocks, out_dim,
        expert, first_row, rows, group.y, params[3], lane, values);

    #pragma unroll
    for (uint row = 0; row < 4u; ++row) {
        if (row >= rows) break;
        const float total = simd_sum(accumulators[row]);
        if (lane == 0) destination[row] = total;
    }
}

kernel void qwen4_iq4_xs_expert_projection_nr4(
    device const uint* weights [[buffer(0)]],
    device const packed_float4* input [[buffer(1)]],
    device const uint* expert_ids [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup float values[16];
    qwen4_iq4_xs_expert_projection_nr4_row_group(weights, input, expert_ids, output,
        params, group, thread_index, lane, simdgroup, values);
}

// A common launch lets the GPU schedule both independent projections together.
kernel void qwen4_iq4_xs_expert_projection_nr4_pair(
    device const uint* gate_weights [[buffer(0)]],
    device const packed_float4* input [[buffer(1)]],
    device const uint* expert_ids [[buffer(2)]],
    device float* gate_output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    device const uint* up_weights [[buffer(5)]],
    device float* up_output [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup half2 values[256];
    qwen4_iq4_xs_expert_projection_nr4_row_group(group.z == 0u ? gate_weights : up_weights,
        input, expert_ids, group.z == 0u ? gate_output : up_output,
        params, group.xy, thread_index, lane, simdgroup, values);
}

// Two SIMD groups project eight gate rows and two project the matching up
// rows. Only the fused activation leaves the threadgroup.
kernel void qwen4_iq4_xs_expert_projection_nr4_fused(
    device const uint* gate_weights [[buffer(0)]],
    device const packed_float4* input [[buffer(1)]],
    device const uint* expert_ids [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint* params [[buffer(4)]],
    device const uint* up_weights [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup half2 values[256];
    threadgroup float dots[16];
    qwen4_iq4_xs_fill_lookup(values, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint blocks = params[0];
    const uint out_dim = params[1];
    const uint first_row = group.x * 8u + uint(simdgroup & 1u) * 4u;
    const uint expert = expert_ids[group.y];
    if (expert >= params[2]) {
        if (thread_index < 8u) {
            output[ulong(group.y) * out_dim + group.x * 8u + thread_index] = as_type<float>(0x7fc00000u);
        }
        return;
    }
    device const uint* weights = simdgroup < 2 ? gate_weights : up_weights;

    const float4 accumulators = qwen4_iq4_xs_nr4_dots<half2, true>(weights, input,
        blocks, out_dim, expert, first_row, 4u, group.y, params[3], lane, values);

    #pragma unroll
    for (uint row = 0; row < 4u; ++row) {
        const float total = simd_sum(accumulators[row]);
        if (lane == 0) dots[simdgroup * 4u + row] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index < 8u) {
        const float gate = dots[thread_index];
        output[ulong(group.y) * out_dim + group.x * 8u + thread_index] =
            (gate / (1.0f + exp(-gate))) * dots[thread_index + 8u];
    }
}
