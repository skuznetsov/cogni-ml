#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// GGML K blocks contain 256 values. The mmap view is at least half aligned;
// in particular the 210-byte Q6_K block stride is not vector aligned.
static inline float dory2_k_half(device const uchar* p) {
    return float(*reinterpret_cast<device const half*>(p));
}

enum Dory2KFormat { Dory2Q4K, Dory2Q6K, Dory2LUT8 };

template<uint Vectors>
static inline float dory2_q6_codes(device const uchar* row, uint k, uint within,
                                   thread uchar4 (&codes)[Vectors]) {
    const device uchar* block = row + ulong(k / 256u) * 210ul;
    const uint half_index = within / 128u;
    const uint quarter = (within / 32u) & 3u;
    const uint lane = within & 31u;
    const device char* scales = reinterpret_cast<device const char*>(block + 192u);
    const float scale = dory2_k_half(block + 208u) * float(scales[within / 16u]);
    // Odd Q6_K blocks are only two-byte aligned. Assemble the word
    // in registers before extracting four independent six-bit codes.
    const device packed_ushort2* low = reinterpret_cast<device const packed_ushort2*>(
        block + half_index * 64u + (quarter & 1u) * 32u + lane);
    const device packed_ushort2* high = reinterpret_cast<device const packed_ushort2*>(
        block + 128u + half_index * 32u + lane);
    #pragma unroll
    for (uint v = 0; v < Vectors; ++v) {
        const uint lo = (as_type<uint>(ushort2(low[v])) >> ((quarter / 2u) * 4u)) & 0x0f0f0f0fu;
        const uint hi = (as_type<uint>(ushort2(high[v])) >> (quarter * 2u)) & 0x03030303u;
        codes[v] = as_type<uchar4>(lo | (hi << 4u));
    }
    return scale;
}

// Q4_K has one scale/minimum pair per 32 codes. Both the ordinary
// decoder and the tile producer use the same GGUF scale extraction.
static inline float2 dory2_q4_scales(device const uchar* block, uint sub) {
    const device uchar* scales = block + 4u;
    const uint p = sub % 4u;
    const uint ds = scales[p], dm = scales[p + 4u], extra = scales[p + 8u];
    const uint s = sub < 4u ? (ds & 63u) : ((extra & 15u) | ((ds >> 6u) << 4u));
    const uint m = sub < 4u ? (dm & 63u) : ((extra >> 4u) | ((dm >> 6u) << 4u));
    return float2(dory2_k_half(block) * float(s), dory2_k_half(block + 2u) * float(m));
}

// Each 64x64 Q4_K tile holds 128 scale/minimum pairs and 4096
// unsigned four-bit codes expanded to bytes. It has the same footprint as
// a Q6 tile, but uses the first 1024 bytes for its paired metadata.
struct Dory2Q4Tile {
    float2 scales[128];
    uint4 codes[256];
};

static inline void dory2_pack_q4_row(device const uchar* weights, device Dory2Q4Tile* tiles,
                                     uint width, uint channel, uint2 group, uint tid) {
    const uint k = group.y * 64u + (tid & 1u) * 16u;
    const uint within = k & 255u, sub = within / 32u;
    const device uchar* block = weights + ulong(channel) * (width / 256u * 144ul)
                                       + ulong(k / 256u) * 144ul;
    device Dory2Q4Tile& tile = tiles[group.x * (width / 64u) + group.y];
    tile.scales[tid] = dory2_q4_scales(block, sub + (tid & 1u));
    const device uint4* codes = reinterpret_cast<device const uint4*>(
        block + 16u + (sub / 2u) * 32u + (within & 31u));
    // Each byte supplies the low and high nibbles for two K32 groups.
    const uint4 both = *codes;
    const uint slot = (tid / 2u) * 4u + (tid & 1u);
    tile.codes[slot] = both & 0x0f0f0f0fu;
    tile.codes[slot + 2u] = (both >> 4u) & 0x0f0f0f0fu;
}

kernel void dory2_q4_k_pack(device const uchar* weights [[buffer(0)]],
                           device Dory2Q4Tile* tiles [[buffer(1)]],
                           constant uint& width [[buffer(2)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    dory2_pack_q4_row(weights, tiles, width, group.x * 64u + tid / 2u, group, tid);
}

// Same 231 channel groups as the consumer. The final alpha and beta
// groups each have 32 unused rows. Replicate their last valid row.
kernel void dory2_gdp_q4_k_pack(
    device const uchar* wv [[buffer(0)]], device const uchar* wk [[buffer(1)]],
    device const uchar* wq [[buffer(2)]], device const uchar* wz [[buffer(3)]],
    device const uchar* wa [[buffer(4)]], device const uchar* wb [[buffer(5)]],
    device Dory2Q4Tile* tiles [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const device uchar* weights;
    uint row = group.x * 64u + tid / 2u;
    if (row < 9216u) {
        weights = wv;
    } else if (row < 10752u) {
        weights = wk; row -= 9216u;
    } else if (row < 11264u) {
        weights = wq; row -= 10752u;
    } else if (row < 14336u) {
        weights = wz; row -= 11264u;
    } else if (row < 14464u) {
        weights = wa; row = min(row - 14336u, 95u);
    } else {
        weights = wb; row = min(row - 14464u, 287u);
    }
    dory2_pack_q4_row(weights, tiles, 3072u, row, group, tid);
}

// Each worker writes two K16 vectors and their FP32 scales. The 64x64
// tile is packed once per matrix and reused across all token tiles.
struct Dory2Q6Tile {
    float scales[256];
    uint4 codes[256];
};

kernel void dory2_q6_k_pack(device const uchar* weights [[buffer(0)]],
                           device Dory2Q6Tile* tiles [[buffer(1)]],
                           constant uint& width [[buffer(2)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    // Pair K16 vectors 32 columns apart. They use separate low bytes
    // but adjacent two-bit fields in the same high bytes. Only source
    // rows use group.x. The destination slot is local to this tile.
    const uint channel = group.x * 64u + tid / 2u;
    const uint lane = (tid & 1u) * 16u;
    const uint k = group.y * 64u + lane;
    const uint within = k & 255u, half_index = within / 128u;
    const uint shift = (within / 64u % 2u) * 4u;
    const device uchar* block = weights + ulong(channel) * (width / 256u * 210ul)
                                       + ulong(k / 256u) * 210ul;
    // Odd 210-byte blocks are only two-byte aligned.
    const device packed_ushort2* lo = reinterpret_cast<device const packed_ushort2*>(
        block + half_index * 64u + lane);
    const device packed_ushort2* hi = reinterpret_cast<device const packed_ushort2*>(
        block + 128u + half_index * 32u + lane);
    const device char* scales = reinterpret_cast<device const char*>(block + 192u);
    const float d = dory2_k_half(block + 208u);
    device Dory2Q6Tile& tile = tiles[group.x * (width / 64u) + group.y];
    const uint slot = (tid / 2u) * 4u + (tid & 1u);
    tile.scales[slot] = d * float(scales[within / 16u]);
    tile.scales[slot + 2u] = d * float(scales[within / 16u + 2u]);
    uint4 left, right;
    #pragma unroll
    for (uint v = 0; v < 4u; ++v) {
        const uint high = as_type<uint>(ushort2(hi[v])) >> shift;
        const uint low0 = as_type<uint>(ushort2(lo[v])) >> shift;
        const uint low1 = as_type<uint>(ushort2(lo[v + 8u])) >> shift;
        const uint q0 = (low0 & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4u);
        const uint q1 = (low1 & 0x0f0f0f0fu) | ((high & 0x0c0c0c0cu) << 2u);
        left[v] = as_type<uint>(char4(int4(as_type<uchar4>(q0)) - 32));
        right[v] = as_type<uint>(char4(int4(as_type<uchar4>(q1)) - 32));
    }
    tile.codes[slot] = left;
    tile.codes[slot + 2u] = right;
}

template<Dory2KFormat Format, uint Vectors, bool FloatOffset = false>
static inline void dory2_k_decode(device const uchar* row, uint k, uint offset,
                                  thread float4 (&values)[Vectors]) {
    const uint within = (k + offset) & 255u;
    if (Format == Dory2Q4K) {
        const device uchar* block = row + ulong(k / 256u) * 144ul;
        const uint sub = within / 32u;
        const float2 scales = dory2_q4_scales(block, sub);
        const float scale = scales.x, minimum = scales.y;
        // Each 144-byte Q4_K block and code offset is word aligned.
        // Mask after the shift to discard bits crossing byte boundaries.
        const device uint* codes = reinterpret_cast<device const uint*>(
            block + 16u + (sub / 2u) * 32u + (within & 31u));
        const uint shift = (sub & 1u) * 4u;
        #pragma unroll
        for (uint v = 0; v < Vectors; ++v) {
            const uint bits = (codes[v] >> shift) & 0x0f0f0f0fu;
            values[v] = scale * float4(as_type<uchar4>(bits)) - minimum;
        }
    } else {
        uchar4 codes[Vectors];
        const float scale = dory2_q6_codes<Vectors>(row, k, within, codes);
        #pragma unroll
        for (uint v = 0; v < Vectors; ++v) {
            // The six-bit codes and the centered values are exact in FP32.
            if (FloatOffset) values[v] = scale * (float4(codes[v]) - 32.0f);
            else values[v] = scale * float4(int4(codes[v]) - 32);
        }
    }
}

#ifndef DORY2_PP_STAGE
#define DORY2_PP_STAGE 0
#endif
#if DORY2_PP_STAGE
#define DORY2_TALL(name) name "_stage"
#elif defined(DORY2_PP_K8)
#define DORY2_TALL(name) name "_k8"
#else
#define DORY2_TALL(name) name
#endif

// Each of the eight workers per channel reads one word of a K32 panel.
// Mixed GDP keeps its non-V matrices in raw Q4_K blocks.
template<Dory2KFormat Format, bool Tiled>
static inline float4 dory2_stage_word(
    device const uchar* weights, device const uchar* row, uint width,
    uint tile_x, uint channel, uint k, uint offset) {
    if (!Tiled) {
        float4 value[1];
        dory2_k_decode<Format, 1, true>(row, k, offset, value);
        return value[0];
    }
    const uint tile = tile_x * (width / 64u) + k / 64u;
    const uint word = channel * 16u + ((k + offset) % 64u) / 4u;
    if (Format == Dory2Q4K) {
        const device Dory2Q4Tile& w = reinterpret_cast<device const Dory2Q4Tile*>(weights)[tile];
        const float2 s = w.scales[word / 8u];
        const uint q = reinterpret_cast<device const uint*>(w.codes)[word];
        return s.x * float4(as_type<uchar4>(q)) - s.y;
    }
    const device Dory2Q6Tile& w = reinterpret_cast<device const Dory2Q6Tile*>(weights)[tile];
    const uint q = reinterpret_cast<device const uint*>(w.codes)[word];
    return w.scales[word / 4u] * float4(as_type<char4>(q));
}

// Each SIMD group multiplies one part of the C-by-T tile. All threads
// in a group must use the same format and reach every barrier together.
template<Dory2KFormat Format, uint C, uint T, bool Relu2 = false, bool DirectInput = false,
         bool Tiled = false, bool Sg8 = false, bool GateOutput = false, bool AddResidual = false>
static inline void dory2_k_tile(
    device const uchar* weights, device const float* input, device float* output,
    uint width, uint rows, uint tokens, uint stride, uint3 group,
    uint tid, ushort simd, threadgroup float* weight_tiles, device const float* gate = nullptr) {
    // Staging shares each activation between the two SIMD columns. The
    // direct path uses the entire scratch tile for decoded weights.
    constexpr bool stage = DORY2_PP_STAGE && T == 128u && !Sg8;
    constexpr bool direct_x = DirectInput && !stage;
    static_assert(!DirectInput || (C == 64u && (T == 64u || T == 128u)),
                  "Direct input requires a full 64-channel tile");
    static_assert(T != 128u || DirectInput, "128-token tiles require direct input");
    static_assert(!Tiled || DirectInput, "Packed K tiles require full direct input");
    // The packed layout always has 64 channels. Each SG8 group consumes
    // half of two adjacent K panels, keeping the original 128-wide K step.
    constexpr uint channels = Sg8 ? 32u : C;
    constexpr uint step = direct_x ? (T == 128u ? 128u : 64u) : 32u;
    constexpr uint threads = Sg8 ? 256u : 4u * T;
    constexpr uint threads_per_channel = threads / channels;
    constexpr uint weights_per_thread = step / threads_per_channel;
    constexpr uint vectors = weights_per_thread / 4u;
    constexpr uint wfrags = T == 8u ? C / 8u : C / 16u;
    constexpr uint xfrags = T == 8u ? 1u : 2u;
    // The larger tiles consume adjacent 8-wide K fragments in pairs.
    constexpr uint input_pitch = T >= 64u ? 16u : 8u;
    static_assert(!Sg8 || (C == 64u && T == 128u && DirectInput),
                  "SG8 requires a 64x128 direct-input tile");
    static_assert((C == 16u && (T == 8u || T == 16u)) ||
                  ((C == 32u || C == 64u) && T == 32u) || (C == 64u && (T == 64u || T == 128u)), "Unsupported Dory K tile");
    threadgroup float* input_tiles = weight_tiles + channels * step;

    const uint first_channel = group.x * C + (Sg8 ? group.z * 32u : 0u);
    const uint first_token = group.y * T;
    // The host routes partial groups to another pipeline. Keep this
    // group-uniform bound before all barriers and direct input loads.
    if (T == 128u && first_token + T > tokens) return;
    // A padded half of GDP alpha or beta has no output. Skip it uniformly.
    if (Sg8 && first_channel >= rows) return;
    // Direct K128 reads a full 16-code vector per worker. Staging uses
    // the ordinary row-major worker map with four codes per worker.
    constexpr uint panel_threads = Sg8 ? 128u : 256u;
    const uint worker = tid % panel_threads + (Sg8 ? group.z * 128u : 0u);
    const uint weight_row = T == 128u && !stage ? (tid % panel_threads) / 4u : tid / threads_per_channel;
    const uint weight_k = T == 128u && !stage
        ? (tid / panel_threads) * 64u + (tid % 4u) * 16u
        : (tid % threads_per_channel) * weights_per_thread;
    const uint input_row = tid / 4u, input_k = (tid % 4u) * 8u;
    const uint channel_base = Sg8 ? 0u : (uint(simd) % 2u) * (C / 2u);
    const uint token_base = (Sg8 ? uint(simd) : uint(simd) / 2u) * 16u;
    const ulong row_bytes = Format == Dory2LUT8 ? 0ul :
        ulong(width / 256u) * (Format == Dory2Q4K ? 144ul : 210ul);
    // Replicate valid rows at tile edges; only valid output cells are stored.
    const device uchar* wrow = weights + ulong(min(first_channel + weight_row, rows - 1u)) * row_bytes;
    const device float* xrow = input + ulong(min(first_token + input_row, tokens - 1u)) * width;
    // Each direct K16 worker writes two 8x8 fragments. Keep them
    // adjacent so the matching pair of loads is 64 floats apart.
    // Raw, staged and split-channel tiles keep their K8-major layout.
    constexpr bool paired = Tiled && T == 128u && !stage && !Sg8;
    constexpr uint block_k = paired ? 16u : 8u;
    constexpr uint block_stride = block_k * 8u;
    constexpr uint k8_stride = paired ? 64u : channels * 8u;
    threadgroup float* ws = weight_tiles +
        (weight_k / block_k * (channels / 8u) + weight_row / 8u) * block_stride + weight_row % 8u;

    // Each pair of four-code workers fills a column of the transposed 8x8 tile.
    if (stage) ws += (weight_k % 8u) * 8u;

    simdgroup_float8x8 acc[xfrags * wfrags];
    #pragma unroll
    for (uint i = 0; i < xfrags * wfrags; ++i)
        acc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    float4 next_word;
    if (stage)
        next_word = dory2_stage_word<Format, Tiled>(weights, wrow, width, group.x, weight_row, 0u, weight_k);
    for (uint k = 0; k < width; k += step) {
        float4 decoded[vectors];
        if (stage) {
            decoded[0] = next_word;
        } else if (Format == Dory2LUT8) {
            // The table and selector streams are matrix-wide. Each worker
            // decodes an aligned vector within one 32-value group.
            const uint column = k + weight_k;
            const uint block = min(first_channel + weight_row, rows - 1u) * 12u + column / 256u;
            const uint sub = (column & 255u) / 32u;
            const uint selector = weights[1024u + block * 8u + sub];
            const float2 scales = float2(reinterpret_cast<device const half2*>(weights)[selector]);
            const device uint* codes = reinterpret_cast<device const uint*>(
                weights + 1024u + 12288u * 12u * 8u + block * 128u +
                (sub / 2u) * 32u + (column & 31u));
            #pragma unroll
            for (uint v = 0; v < vectors; ++v) {
                const uint bits = (codes[v] >> ((sub & 1u) * 4u)) & 0x0f0f0f0fu;
                decoded[v] = scales.x * float4(as_type<uchar4>(bits)) - scales.y;
            }
        } else if (Tiled && Format == Dory2Q4K) {
            const device Dory2Q4Tile* tiles = reinterpret_cast<const device Dory2Q4Tile*>(weights);
            const device Dory2Q4Tile& tile = tiles[group.x * (width / 64u) + k / 64u + tid / panel_threads];
            const float2 scales = tile.scales[worker / 2u];
            const uint4 codes = tile.codes[worker];
            #pragma unroll
            for (uint v = 0; v < vectors; ++v)
                decoded[v] = scales.x * float4(as_type<uchar4>(codes[v])) - scales.y;
        } else if (Tiled) {
            const device Dory2Q6Tile* tiles = reinterpret_cast<const device Dory2Q6Tile*>(weights);
            const device Dory2Q6Tile& tile = tiles[group.x * (width / 64u) + k / 64u + tid / panel_threads];
            const float scale = tile.scales[worker];
            const uint4 codes = tile.codes[worker];
            #pragma unroll
            for (uint v = 0; v < vectors; ++v)
                decoded[v] = scale * float4(as_type<char4>(codes[v]));
        } else {
            dory2_k_decode<Format, vectors, DirectInput>(wrow, k, weight_k, decoded);
        }
        if (!stage || k != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint v = 0; v < vectors; ++v) {
            #pragma unroll
            for (uint lane = 0; lane < 4u; ++lane)
                ws[(v / 2u) * k8_stride + (v % 2u * 4u + lane) * 8u] = decoded[v][lane];
        }
        if (!direct_x) {
            threadgroup float* xs = input_tiles + (input_k / input_pitch * T + input_row) * input_pitch
                                    + input_k % input_pitch;
            // Stage weights before loading activations to shorten register lifetimes.
            const device packed_float4* x = reinterpret_cast<device const packed_float4*>(xrow + k + input_k);
            const float4 left = float4(x[0]), right = float4(x[1]);
            *reinterpret_cast<threadgroup packed_float4*>(xs) = packed_float4(left);
            *reinterpret_cast<threadgroup packed_float4*>(xs + 4u) = packed_float4(right);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pair adjacent K fragments within a 16-wide activation panel.
        // Each accumulator still visits K in ascending order. Keep one
        // operand live and stream the other to limit register pressure.
        constexpr uint parts = input_pitch / 8u;
        #pragma unroll
        for (uint panel = 0; panel < step / input_pitch; ++panel) {
            const threadgroup float* wsrc0 = weight_tiles + panel * input_pitch * channels
                                             + (channel_base / 8u) * block_stride;
            const threadgroup float* xsrc0 = direct_x ? nullptr :
                input_tiles + (panel * T + token_base) * input_pitch;
            // Issue the next decode between the two K16 panels. Keep it
            // private until all readers of this shared tile have retired.
            if (stage && panel == 1u && k + step < width)
                next_word = dory2_stage_word<Format, Tiled>(
                    weights, wrow, width, group.x, weight_row, k + step, weight_k);
            if (parts == 1u) {
                simdgroup_float8x8 w[wfrags], a[xfrags];
                #pragma unroll
                for (uint i = 0; i < wfrags; ++i) simdgroup_load(w[i], wsrc0 + i * 64u, 8);
                #pragma unroll
                for (uint i = 0; i < xfrags; ++i) simdgroup_load(a[i], xsrc0 + i * 8u * input_pitch, input_pitch);
                #pragma unroll
                for (uint i = 0; i < xfrags * wfrags; ++i)
                    simdgroup_multiply_accumulate(acc[i], a[i / wfrags], w[i % wfrags], acc[i]);
#ifdef DORY2_PP_K8
            } else if (paired) {
                // Visit all eight independent accumulators before advancing K8.
                // Reuse four weight fragments across the two token fragments.
                for (uint part = 0; part < parts; ++part) {
                    const device float* xs = input + ulong(first_token + token_base) * width
                                             + k + panel * input_pitch + part * 8u;
                    const threadgroup float* ws_part = wsrc0 + part * k8_stride;
                    simdgroup_float8x8 a[xfrags], w[wfrags];
                    #pragma unroll
                    for (uint i = 0; i < xfrags; ++i)
                        simdgroup_load(a[i], xs + i * 8u * width, width);
                    #pragma unroll
                    for (uint j = 0; j < wfrags; ++j)
                        simdgroup_load(w[j], ws_part + j * block_stride, 8);
                    #pragma unroll
                    for (uint i = 0; i < xfrags; ++i) {
                        #pragma unroll
                        for (uint j = 0; j < wfrags; ++j) {
                            const uint n = i * wfrags + j;
                            simdgroup_multiply_accumulate(acc[n], a[i], w[j], acc[n]);
                        }
                    }
                }
#endif
            } else {
                const threadgroup float* wsrc1 = wsrc0 + k8_stride;
                const threadgroup float* xsrc1 = direct_x ? nullptr : xsrc0 + 8u;
                // Keep the activation pair live for device loads and Q6_K.
                // Staged Q4_K favors holding the weight pair instead.
                if (Format == Dory2Q6K || DirectInput) {
                    simdgroup_float8x8 a0[xfrags], a1[xfrags];
                    if (direct_x) {
                        const device float* xs0 = input + ulong(first_token + token_base) * width
                                                  + k + panel * input_pitch;
                        const device float* xs1 = xs0 + 8u;
                        #pragma unroll
                        for (uint i = 0; i < xfrags; ++i) {
                            simdgroup_load(a0[i], xs0 + i * 8u * width, width);
                            simdgroup_load(a1[i], xs1 + i * 8u * width, width);
                        }
                    } else {
                        #pragma unroll
                        for (uint i = 0; i < xfrags; ++i) {
                            simdgroup_load(a0[i], xsrc0 + i * 8u * input_pitch, input_pitch);
                            simdgroup_load(a1[i], xsrc1 + i * 8u * input_pitch, input_pitch);
                        }
                    }
                    #pragma unroll
                    for (uint j = 0; j < wfrags; ++j) {
                        simdgroup_float8x8 w0, w1;
                        simdgroup_load(w0, wsrc0 + j * block_stride, 8);
                        simdgroup_load(w1, wsrc1 + j * block_stride, 8);
                        #pragma unroll
                        for (uint i = 0; i < xfrags; ++i) {
                            const uint n = i * wfrags + j;
                            simdgroup_multiply_accumulate(acc[n], a0[i], w0, acc[n]);
                            simdgroup_multiply_accumulate(acc[n], a1[i], w1, acc[n]);
                        }
                    }
                } else {
                    simdgroup_float8x8 w0[wfrags], w1[wfrags];
                    #pragma unroll
                    for (uint j = 0; j < wfrags; ++j) {
                        simdgroup_load(w0[j], wsrc0 + j * block_stride, 8);
                        simdgroup_load(w1[j], wsrc1 + j * block_stride, 8);
                    }
                    #pragma unroll
                    for (uint i = 0; i < xfrags; ++i) {
                        simdgroup_float8x8 a0, a1;
                        simdgroup_load(a0, xsrc0 + i * 8u * input_pitch, input_pitch);
                        simdgroup_load(a1, xsrc1 + i * 8u * input_pitch, input_pitch);
                        #pragma unroll
                        for (uint j = 0; j < wfrags; ++j) {
                            const uint n = i * wfrags + j;
                            simdgroup_multiply_accumulate(acc[n], a0, w0[j], acc[n]);
                            simdgroup_multiply_accumulate(acc[n], a1, w1[j], acc[n]);
                        }
                    }
                }
            }
        }
    }

    // In the unsplit tile only one of the two SIMD columns may be
    // valid for GDP alpha and beta. Both must reach the last barrier.
    if (T == 128u && !Relu2 && first_channel + channel_base >= rows) return;
    // Adapter kernels only receive complete tiles. A zero row stride
    // broadcasts the same eight gate values across the fragment.
    if (GateOutput || AddResidual) {
        device float* dst = output + ulong(first_token + token_base) * stride + first_channel + channel_base;
        #pragma unroll
        for (uint i = 0; i < xfrags * wfrags; ++i) {
            const uint col = i % wfrags * 8u;
            device float* fragment_ptr = dst + ulong(i / wfrags * 8u) * stride + col;
            simdgroup_float8x8 other, out;
            if (GateOutput) simdgroup_load(other, gate + first_channel + channel_base + col, 0u);
            else simdgroup_load(other, fragment_ptr, stride);
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                const float x = acc[i].thread_elements()[j];
                const float y = other.thread_elements()[j];
                out.thread_elements()[j] = GateOutput ? x * y : y + x;
            }
            simdgroup_store(out, fragment_ptr, stride);
        }
        return;
    }
    if (!Relu2 && (T == 128u || (first_channel + C <= rows && first_token + T <= tokens && (stride & 7u) == 0u))) {
        device float* dest = output + ulong(first_token + token_base) * stride + first_channel + channel_base;
        #pragma unroll
        for (uint i = 0; i < xfrags * wfrags; ++i)
            simdgroup_store(acc[i], dest + ulong(i / wfrags * 8u) * stride + i % wfrags * 8u, stride);
        return;
    }
    // Full packed FFN tiles need no output mask. Transform a separate
    // fragment so simdgroup_store owns the lane layout and we can skip
    // both scratch barriers without modifying the MMA accumulators.
    if (T == 128u && Relu2) {
        device float* dst = output + ulong(first_token + token_base) * stride + first_channel + channel_base;
        #pragma unroll
        for (uint i = 0; i < xfrags * wfrags; ++i) {
            simdgroup_float8x8 out;
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                const float x = max(acc[i].thread_elements()[j], 0.0f);
                out.thread_elements()[j] = x * x;
            }
            simdgroup_store(out, dst + ulong(i / wfrags * 8u) * stride + i % wfrags * 8u, stride);
        }
        return;
    }
    // The scratch path also handles strides that do not preserve 8-float
    // alignment between rows.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint i = 0; i < xfrags * wfrags; ++i)
        simdgroup_store(acc[i], weight_tiles + (token_base + i / wfrags * 8u) * C + channel_base + i % wfrags * 8u, C);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Reuse the tile scratch to apply ReLU squared in groups of four.
    // Smaller tiles also cover the partial token case.
    if (Relu2) {
        #pragma unroll
        for (uint i = tid * 4u; i < C * T; i += threads * 4u) {
            const uint t = first_token + i / C, c = first_channel + i % C;
            if (t < tokens && c + 4u <= rows) {
                const float4 v = max(float4(*reinterpret_cast<threadgroup packed_float4*>(weight_tiles + i)), 0.0f);
                *reinterpret_cast<device packed_float4*>(output + ulong(t) * stride + c) = packed_float4(v * v);
            }
        }
        return;
    }
    for (uint i = tid; i < C * T; i += threads) {
        const uint t = first_token + i / C, c = first_channel + i % C;
        if (t < tokens && c < rows) output[ulong(t) * stride + c] = weight_tiles[i];
    }
}

// Complete rank-256 Q4_K tiles keep the input and output in separate
// buffers. Up accumulates into the original 3072-wide activation.
template<bool Down>
kernel void dory2_adapter_project(
    device const uchar* weights [[buffer(0)]], device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]], device const float* gate [[buffer(3)]],
    constant uint& count [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint width = Down ? 3072u : 256u;
    constexpr uint rows = Down ? 256u : 3072u;
    threadgroup float scratch[4096];
    dory2_k_tile<Dory2Q4K, 64, 64, false, true, false, false, Down, !Down>(
        weights, input, output, width, rows, count, rows, group, tid, simd, scratch, gate);
}

using Dory2AdapterProject = void(device const uchar*, device const float*, device float*,
    device const float*, constant uint&, uint3, uint, ushort);
template [[host_name("dory2_adapter_down_mm")]] kernel Dory2AdapterProject dory2_adapter_project<true>;
template [[host_name("dory2_adapter_up_mm")]] kernel Dory2AdapterProject dory2_adapter_project<false>;

template<Dory2KFormat Format, uint C, uint T, bool Relu2 = false, bool FfnDown = false,
         bool Tiled = false, bool Sg8 = false>
kernel void dory2_k_project(
    device const uchar* weights [[buffer(0)]], device const float* input [[buffer(1)]],
    device float* output [[buffer(2)]], constant uint& width [[buffer(3)]],
    constant uint& rows [[buffer(4)]], constant uint& tokens [[buffer(5)]],
    constant uint& stride [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    constexpr bool Tall = T == 128u;
    constexpr uint raw_tokens = Tall ? 64u : T;
    threadgroup float scratch[Tall && !DORY2_PP_STAGE ? (Sg8 ? 32u : C) * 128u : (C + T) * 32u];
    // Keep x in packed-tile units and carry the channel half in z.
    if (Sg8) group = uint3(group.x / 2u, group.y, group.x % 2u);
    // Direct matrix loads need eight real rows per fragment. Keep edge
    // replication in the staged path for a partial final token tile.
    // Keep the two direct input widths in separate pipelines. Sharing
    // their hot loops slows the 3072-wide GDP projection on M2 Max.
    static_assert(!Tall || Tiled, "Tall projections require packed weights");
    static_assert(!FfnDown || (C == 64u && (T == 64u || (Tall && Tiled)) && !Relu2), "Invalid FFN down tile");
    constexpr uint ffn_width = 12288u;
    static_assert(!Sg8 || (C == 64u && T == 128u && Tiled),
                  "SG8 is only valid for packed 64x128 projections");
    if (Tiled) {
        // Only dispatched for complete tiles. The generic fallback
        // below expects raw GGUF blocks and must never see this buffer.
        static_assert(!Tiled || (C == 64u && (T == 64u || Tall) &&
                      ((FfnDown && Format == Dory2Q6K) || Format == Dory2Q4K)),
                      "Invalid packed projection");
        dory2_k_tile<Format, 64, Tall ? 128 : 64, Relu2, true, true, Sg8>(weights, input, output,
            FfnDown ? ffn_width : 3072u, rows, tokens, stride, group, tid, simd, scratch);
        return;
    }
    if (FfnDown && width == ffn_width && (group.y + 1u) * T <= tokens) {
        dory2_k_tile<Format, 64, 64, false, true>(weights, input, output, ffn_width, rows, tokens, stride,
                                                 group, tid, simd, scratch);
        return;
    }
    // FFN up and the 3072-channel GDP output have the same input width.
    if (!FfnDown && (Format == Dory2Q4K || Format == Dory2LUT8) && C == 64u && T == 64u && width == 3072u &&
        (Relu2 || rows == 3072u) && (group.y + 1u) * T <= tokens) {
        dory2_k_tile<Format, 64, 64, Relu2, true>(weights, input, output, 3072u, rows, tokens, stride,
                                                    group, tid, simd, scratch);
        return;
    }
    dory2_k_tile<Format, C, raw_tokens, Relu2>(weights, input, output, width, rows, tokens, stride,
                                      group, tid, simd, scratch);
}

using Dory2KProject = void(device const uchar*, device const float*, device float*,
    constant uint&, constant uint&, constant uint&, constant uint&, uint3, uint, ushort);
template [[host_name("dory2_q4_k_mm_16x8")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 16, 8>;
template [[host_name("dory2_q4_k_mm_16x16")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 16, 16>;
template [[host_name("dory2_q4_k_mm_32x32")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 32, 32>;
template [[host_name("dory2_q4_k_mm_64x32")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 32>;
template [[host_name("dory2_q6_k_mm_16x8")]] kernel Dory2KProject dory2_k_project<Dory2Q6K, 16, 8>;
template [[host_name("dory2_q6_k_mm_16x16")]] kernel Dory2KProject dory2_k_project<Dory2Q6K, 16, 16>;
template [[host_name("dory2_q6_k_mm_32x32")]] kernel Dory2KProject dory2_k_project<Dory2Q6K, 32, 32>;
template [[host_name("dory2_q6_k_mm_64x32")]] kernel Dory2KProject dory2_k_project<Dory2Q6K, 64, 32>;
template [[host_name("dory2_q4_k_mm_64x64")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 64>;
template [[host_name("dory2_q4_k_mm_64x64_down")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 64, false, true>;
template [[host_name("dory2_q4_k_mm_64x64_relu2")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 64, true>;
template [[host_name("dory2_lut8_mm_64x64_relu2")]] kernel Dory2KProject dory2_k_project<Dory2LUT8, 64, 64, true>;
template [[host_name("dory2_q4_k_mm_64x64_relu2_tiled")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 64, true, false, true>;
template [[host_name(DORY2_TALL("dory2_q4_k_mm_64x128_relu2_tiled"))]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 128, true, false, true>;
template [[host_name("dory2_q4_k_mm_64x64_tiled")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 64, false, false, true>;
template [[host_name(DORY2_TALL("dory2_q4_k_mm_64x128_tiled"))]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 128, false, false, true>;
template [[host_name("dory2_q4_k_mm_64x64_down_tiled")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 64, false, true, true>;
template [[host_name(DORY2_TALL("dory2_q4_k_mm_64x128_down_tiled"))]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 128, false, true, true>;
template [[host_name("dory2_q6_k_mm_64x64")]] kernel Dory2KProject dory2_k_project<Dory2Q6K, 64, 64, false, true>;
template [[host_name("dory2_q6_k_mm_64x64_tiled")]] kernel Dory2KProject dory2_k_project<Dory2Q6K, 64, 64, false, true, true>;
template [[host_name(DORY2_TALL("dory2_q6_k_mm_64x128_tiled"))]] kernel Dory2KProject dory2_k_project<Dory2Q6K, 64, 128, false, true, true>;

#ifdef DORY2_PP_SG8
template [[host_name("dory2_q4_k_mm_32x128_relu2_tiled_sg8")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 128, true, false, true, true>;
template [[host_name("dory2_q4_k_mm_32x128_tiled_sg8")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 128, false, false, true, true>;
template [[host_name("dory2_q4_k_mm_32x128_down_tiled_sg8")]] kernel Dory2KProject dory2_k_project<Dory2Q4K, 64, 128, false, true, true, true>;
template [[host_name("dory2_q6_k_mm_32x128_tiled_sg8")]] kernel Dory2KProject dory2_k_project<Dory2Q6K, 64, 128, false, true, true, true>;
#endif

// One dispatch covers the six GDP projections. The first matrix may be Q4_K
// or Q6_K. The other five are Q4_K. Offsets are in floats, pitches in
// elements. A packed group holds either Q6_K V alone or all six Q4_K matrices.
template<Dory2KFormat VFormat, uint C, uint T, bool Tiled = false, bool Sg8 = false>
kernel void dory2_gdp_k_project(
    device const uchar* wv [[buffer(0)]], device const uchar* wk [[buffer(1)]],
    device const uchar* wq [[buffer(2)]], device const uchar* wz [[buffer(3)]],
    device const uchar* wa [[buffer(4)]], device const uchar* wb [[buffer(5)]],
    device const float* input [[buffer(6)]], device float* mixed [[buffer(7)]],
    device float* z [[buffer(8)]], device float* alpha [[buffer(9)]],
    device float* beta [[buffer(10)]], constant uint& tokens [[buffer(11)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], ushort simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint k = 9216u / C, q = 10752u / C, gate = 11264u / C;
    constexpr uint a = 14336u / C, b = a + (96u + C - 1u) / C;
    constexpr bool Tall = T == 128u;
    constexpr uint raw_tokens = Tall ? 64u : T;
    threadgroup float scratch[Tall && !DORY2_PP_STAGE ? (Sg8 ? 32u : C) * 128u : (C + T) * 32u];
    // Route in the original 64-channel units so beta starts after the
    // padded alpha tile. Carry the 32-channel half in z.
    if (Sg8) group = uint3(group.x / 2u, group.y, group.x % 2u);
    device const uchar* weights;
    device float* output;
    uint rows, stride;
    const uint global_x = group.x;
    const bool is_v = group.x < k;
    if (is_v) {
        weights = wv; output = mixed; rows = 9216u; stride = 11264u;
    } else if (group.x < q) {
        group.x -= k;
        weights = wk; output = mixed + 9216u; rows = 1536u; stride = 11264u;
    } else if (group.x < gate) {
        group.x -= q;
        weights = wq; output = mixed + 10752u; rows = 512u; stride = 11264u;
    } else if (group.x < a) {
        group.x -= gate;
        weights = wz; output = z; rows = 3072u; stride = 3072u;
    } else if (group.x < b) {
        group.x -= a;
        weights = wa; output = alpha; rows = 96u; stride = 96u;
    } else {
        group.x -= b;
        weights = wb; output = beta; rows = 288u; stride = 288u;
    }
    static_assert(!Sg8 || (C == 64u && Tall && Tiled), "Invalid SG8 packed GDP tile");
    static_assert(!Tiled || (C == 64u && (T == 64u || Tall)), "Invalid packed GDP tile");
    static_assert(!Tall || Tiled, "Invalid tall GDP tile");
    if (Tiled || (C == 64u && T == 64u && (group.y + 1u) * T <= tokens)) {
        if (VFormat == Dory2Q6K && is_v) {
            dory2_k_tile<Dory2Q6K, 64, Tall ? 128 : 64, false, true, Tiled, Sg8>(wv, input, mixed, 3072u, 9216u,
                                                        tokens, 11264u, group, tid, simd, scratch);
        } else {
            constexpr bool packed_q4 = Tiled && VFormat == Dory2Q4K;
            if (packed_q4) {
                // group.x is now local to the destination matrix.
                weights = wv + (global_x - group.x) * (3072u / 64u) * sizeof(Dory2Q4Tile);
            }
            dory2_k_tile<Dory2Q4K, 64, Tall ? 128 : 64, false, true, packed_q4, Sg8>(weights, input, output, 3072u, rows,
                                                        tokens, stride, group, tid, simd, scratch);
        }
    } else if (is_v) {
        dory2_k_tile<VFormat, C, raw_tokens>(weights, input, output, 3072u, rows,
                                   tokens, stride, group, tid, simd, scratch);
    } else {
        dory2_k_tile<Dory2Q4K, C, raw_tokens>(weights, input, output, 3072u, rows,
                                    tokens, stride, group, tid, simd, scratch);
    }
}

using Dory2GDPKProject = void(device const uchar*, device const uchar*,
    device const uchar*, device const uchar*, device const uchar*, device const uchar*,
    device const float*, device float*, device float*, device float*, device float*,
    constant uint&, uint3, uint, ushort);
template [[host_name("dory2_gdp_q4_k_mm_16x8")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q4K, 16, 8>;
template [[host_name("dory2_gdp_q4_k_mm_16x16")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q4K, 16, 16>;
template [[host_name("dory2_gdp_q4_k_mm_64x32")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q4K, 64, 32>;
template [[host_name("dory2_gdp_q4_k_mm_64x64")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q4K, 64, 64>;
template [[host_name("dory2_gdp_q4_k_mm_64x64_tiled")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q4K, 64, 64, true>;
template [[host_name(DORY2_TALL("dory2_gdp_q4_k_mm_64x128_tiled"))]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q4K, 64, 128, true>;
template [[host_name("dory2_gdp_q6_k_mm_16x8")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q6K, 16, 8>;
template [[host_name("dory2_gdp_q6_k_mm_16x16")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q6K, 16, 16>;
template [[host_name("dory2_gdp_q6_k_mm_64x32")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q6K, 64, 32>;
template [[host_name("dory2_gdp_q6_k_mm_64x64")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q6K, 64, 64>;
template [[host_name("dory2_gdp_q6_k_mm_64x64_tiled")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q6K, 64, 64, true>;
template [[host_name(DORY2_TALL("dory2_gdp_q6_k_mm_64x128_tiled"))]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q6K, 64, 128, true>;

#ifdef DORY2_PP_SG8
template [[host_name("dory2_gdp_q4_k_mm_32x128_tiled_sg8")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q4K, 64, 128, true, true>;
template [[host_name("dory2_gdp_q6_k_mm_32x128_tiled_sg8")]] kernel Dory2GDPKProject dory2_gdp_k_project<Dory2Q6K, 64, 128, true, true>;
#endif
