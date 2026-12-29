require "../view"
require "../lut8_bundle"
require "../inspector"
require "./gdp_compact"
require "./gdp_slim"
require "./gdp_plane"
require "./q4_wave"
require "./q4_zip"
require "./q4_short"
require "./q4_direct"
require "./q4_fixed"
require "./q4_column"
require "./q4_prefix"

{% if flag?(:dory2_producer_sparse) && !flag?(:dory2_packed_q6) %}
  {% raise "Sparse producer requires the packed Q6_K layout" %}
{% end %}
{% if flag?(:dory2_prefix_q4) && (!flag?(:dory2_direct_up) && !flag?(:dory2_direct_gdp)) %}
  {% raise "Prefix Q4_K requires a direct projection" %}
{% end %}
{% if flag?(:dory2_prefix_q4) && (flag?(:dory2_fixed_q4) || flag?(:dory2_column_q4)) %}
  {% raise "Choose one direct Q4_K layout: prefix, fixed or column" %}
{% end %}

{% if flag?(:dory2_column_q4) && (!flag?(:dory2_direct_up) && !flag?(:dory2_direct_gdp)) %}
  {% raise "Column Q4_K requires a direct projection" %}
{% end %}
{% if flag?(:dory2_column_q4) && flag?(:dory2_fixed_q4) %}
  {% raise "Choose one direct Q4_K layout: fixed or column" %}
{% end %}

{% if flag?(:dory2_fixed_q4) && !flag?(:dory2_direct_up) && !flag?(:dory2_direct_gdp) %}
  {% raise "Fixed Q4_K requires a direct projection" %}
{% end %}
{% if flag?(:dory2_direct_up) && (flag?(:dory2_short_up) || flag?(:dory2_zip_up) || flag?(:dory2_wave_up) || flag?(:dory2_pair_up) || flag?(:dory2_q4_up1) || flag?(:dory2_q4_up4)) %}
  {% raise "Direct FFN up requires two Q4_K rows without another up layout" %}
{% end %}
{% if flag?(:dory2_direct_gdp) && (flag?(:dory2_short_gdp) || flag?(:dory2_zip_gdp) || flag?(:dory2_wave_gdp) || flag?(:dory2_pair_gdp) || flag?(:dory2_gdp_compact) || flag?(:dory2_q4_gdp1) || flag?(:dory2_q4_gdp4) || flag?(:dory2_gdp_q4_header_bcast) || flag?(:dory2_gdp_q4_uniform)) %}
  {% raise "Direct GDP input requires two Q4_K rows without another GDP layout" %}
{% end %}
{% if (flag?(:dory2_direct_up) || flag?(:dory2_direct_gdp)) && (flag?(:dory2_packed_q4) || flag?(:dory2_byte_q4) || flag?(:dory2_dot_q4) || flag?(:dory2_reuse_q4)) %}
  {% raise "Direct Q4_K uses the original packed dot" %}
{% end %}

{% if flag?(:dory2_short_up) && (flag?(:dory2_zip_up) || flag?(:dory2_wave_up) || flag?(:dory2_pair_up) || flag?(:dory2_q4_up1) || flag?(:dory2_q4_up4)) %}
  {% raise "Short FFN up requires two Q4_K rows without another up layout" %}
{% end %}
{% if flag?(:dory2_short_gdp) && (flag?(:dory2_zip_gdp) || flag?(:dory2_wave_gdp) || flag?(:dory2_pair_gdp) || flag?(:dory2_gdp_compact) || flag?(:dory2_q4_gdp1) || flag?(:dory2_q4_gdp4) || flag?(:dory2_gdp_q4_header_bcast) || flag?(:dory2_gdp_q4_uniform)) %}
  {% raise "Short GDP input requires two Q4_K rows without another GDP layout" %}
{% end %}
{% if (flag?(:dory2_short_up) || flag?(:dory2_short_gdp)) && (flag?(:dory2_packed_q4) || flag?(:dory2_byte_q4) || flag?(:dory2_dot_q4) || flag?(:dory2_reuse_q4)) %}
  {% raise "Short Q4_K uses the original packed dot" %}
{% end %}

{% if flag?(:dory2_wave_gdp) && flag?(:dory2_gdp_compact) %}
  {% raise "Choose one Q4_K GDP decode layout: wave or compact" %}
{% end %}
{% if flag?(:dory2_wave_broadcast) && !flag?(:dory2_wave_up) && !flag?(:dory2_wave_gdp) %}
  {% raise "Wave header broadcast requires a wave projection" %}
{% end %}

{% if flag?(:dory2_zip_up) && (flag?(:dory2_wave_up) || flag?(:dory2_pair_up) || flag?(:dory2_q4_up1) || flag?(:dory2_q4_up4)) %}
  {% raise "Interleaved FFN up requires two Q4_K rows without wave or paired loads" %}
{% end %}
{% if flag?(:dory2_zip_gdp) && (flag?(:dory2_wave_gdp) || flag?(:dory2_pair_gdp) || flag?(:dory2_gdp_compact) || flag?(:dory2_q4_gdp1) || flag?(:dory2_q4_gdp4)) %}
  {% raise "Interleaved GDP input requires two Q4_K rows without wave, compact or paired loads" %}
{% end %}
{% if (flag?(:dory2_zip_up) || flag?(:dory2_zip_gdp)) && (flag?(:dory2_byte_q4) || flag?(:dory2_dot_q4) || flag?(:dory2_reuse_q4)) %}
  {% raise "Interleaved Q4_K uses the original packed dot" %}
{% end %}

{% if flag?(:dory2_q4_up1) && flag?(:dory2_q4_up4) %}
  {% raise "Choose one FFN up Q4_K row count per SIMD group" %}
{% end %}
{% if flag?(:dory2_q4_gdp1) && flag?(:dory2_q4_gdp4) %}
  {% raise "Choose one GDP input Q4_K row count per SIMD group" %}
{% end %}
{% if flag?(:dory2_dot_q4) && (flag?(:dory2_byte_q4) || flag?(:dory2_reuse_q4)) %}
  {% raise "Choose one Q4_K dot path: half-widened dot or byte/streaming decode" %}
{% end %}

{% if flag?(:dory2_pair_up) && (flag?(:dory2_wave_up) || flag?(:dory2_q4_up1) || flag?(:dory2_q4_up4)) %}
  {% raise "Paired FFN up requires native two-row Q4_K" %}
{% end %}
{% if flag?(:dory2_pair_gdp) && (flag?(:dory2_wave_gdp) || flag?(:dory2_gdp_compact) || flag?(:dory2_q4_gdp1) || flag?(:dory2_q4_gdp4)) %}
  {% raise "Paired GDP input requires native two-row Q4_K" %}
{% end %}

{% if flag?(:dory2_gdp_q4_uniform) && (flag?(:dory2_wave_gdp) || flag?(:dory2_zip_gdp) || flag?(:dory2_pair_gdp) || flag?(:dory2_gdp_compact) || flag?(:dory2_gdp_q4_header_bcast) || flag?(:dory2_q4_gdp1) || flag?(:dory2_q4_gdp4)) %}
  {% raise "Uniform GDP requires native two-row Q4_K with direct header loads" %}
{% end %}
{% if flag?(:dory2_gdp_q4_header_bcast) && (flag?(:dory2_wave_gdp) || flag?(:dory2_zip_gdp) || flag?(:dory2_pair_gdp) || flag?(:dory2_gdp_compact) || flag?(:dory2_q4_gdp1) || flag?(:dory2_q4_gdp4)) %}
  {% raise "GDP header broadcast requires native two-row Q4_K without paired loads" %}
{% end %}
{% if flag?(:dory2_gdp_slim_simd) && !flag?(:dory2_gdp_slim) %}
  {% raise "SIMD GDP metadata requires the slim Q6_K V layout" %}
{% end %}
{% if flag?(:dory2_packet_sparse6) && (!flag?(:dory2_first_sparse6) || !flag?(:dory2_plane_sparse6) || !flag?(:dory2_compact_sparse6) || flag?(:dory2_gather_sparse6) || flag?(:dory2_bundle_sparse6) || flag?(:dory2_serial_sparse6) || flag?(:dory2_shared_sparse_d) || flag?(:dory2_plane_base_sparse6) || flag?(:dory2_residual_fast6)) %}
  {% raise "Packet Q6_K requires first-active compact four-way stripes and 32 SIMD groups" %}
{% end %}
{% if flag?(:dory2_plane_base_sparse6) && (!flag?(:dory2_plane_sparse6) || flag?(:dory2_compact_sparse6) || flag?(:dory2_gather_sparse6) || flag?(:dory2_bundle_sparse6)) %}
  {% raise "Sparse Q6_K window bases require expanded four-way stripes" %}
{% end %}

{% if flag?(:dory2_gdp_mixed_fast) && (flag?(:dory2_gdp_slim) || flag?(:dory2_gdp_plane)) %}
  {% raise "Mixed GDP needs native Q6_K V weights" %}
{% end %}
{% if flag?(:dory2_residual_fast6) && (!flag?(:dory2_first_sparse6) || !flag?(:dory2_plane_sparse6) || flag?(:dory2_compact_sparse6) || flag?(:dory2_gather_sparse6) || flag?(:dory2_bundle_sparse6) || flag?(:dory2_serial_sparse6) || flag?(:dory2_shared_sparse_d) || flag?(:dory2_plane_base_sparse6)) %}
  {% raise "Sparse residual requires first-active expanded Q6_K stripes and 32 SIMD groups" %}
{% end %}

{% if flag?(:dory2_gdp_slim) && flag?(:dory2_gdp_plane) %}
  {% raise "Choose one Q6_K GDP decode layout: slim or plane" %}
{% end %}
{% if flag?(:dory2_up_trio) && flag?(:dory2_up_quad) %}
  {% raise "Choose one FFN up threadgroup size" %}
{% end %}
{% if (flag?(:dory2_up_trio) || flag?(:dory2_up_quad)) && (flag?(:dory2_solo_up) || flag?(:dory2_q4_up1) || flag?(:dory2_q4_up4) || flag?(:dory2_wave_up) || flag?(:dory2_zip_up) || flag?(:dory2_short_up) || flag?(:dory2_direct_up)) %}
  {% raise "Three or four FFN up SIMD groups require native two-row Q4_K" %}
{% end %}
{% if (flag?(:dory2_gdp_weave) || flag?(:dory2_gdp_weave_pair)) && (flag?(:dory2_solo_gdp) || flag?(:dory2_gdp_quad) || flag?(:dory2_gdp_tile) || flag?(:dory2_q4_gdp1) || flag?(:dory2_q4_gdp4)) %}
  {% raise "GDP weave requires two-row Q4_K and its own tile schedule" %}
{% end %}
{% if flag?(:dory2_solo_gdp) && flag?(:dory2_gdp_quad) %}
  {% raise "Solo GDP decode and quad GDP decode are mutually exclusive" %}
{% end %}

{% if flag?(:dory2_packed_q4) && (flag?(:dory2_byte_q4) || flag?(:dory2_dot_q4) || flag?(:dory2_reuse_q4) || flag?(:dory2_fast_sparse4)) %}
  {% raise "Packed Q4_K dot conflicts with another dot specialization" %}
{% end %}
{% if (flag?(:dory2_q6_head) || flag?(:dory2_q6_head4)) && !flag?(:dory2_packed_q6) %}
  {% raise "The Q6_K output head requires packed Q6_K" %}
{% end %}
{% if flag?(:dory2_q6_head) && flag?(:dory2_q6_head4) %}
  {% raise "Choose one Q6_K output head geometry" %}
{% end %}
{% if flag?(:dory2_packed_q6) && (!flag?(:dory2_first_sparse6) || !flag?(:dory2_plane_sparse6) || flag?(:dory2_compact_sparse6) || flag?(:dory2_gather_sparse6) || flag?(:dory2_bundle_sparse6) || flag?(:dory2_fast_q6) || flag?(:dory2_residual_fast6) || flag?(:dory2_signed_sparse6) || flag?(:dory2_serial_sparse6) || flag?(:dory2_shared_sparse_d) || flag?(:dory2_plane_base_sparse6) || flag?(:dory2_packet_sparse6)) %}
  {% raise "Packed Q6_K dot requires first-active expanded unsigned stripes and the standard Q6_K decoder" %}
{% end %}

module ML::Dory2::Metal
  # Keep the switches independent for isolated full-graph measurements.
  # Only Dory sources get these prefixes, including the shared Q6 GEMV.
  module DecodeUnpack
    Q4      = {{ flag?(:dory2_fast_q4) }}
    Q6      = {{ flag?(:dory2_fast_q6) }}
    SPARSE4 = {{ flag?(:dory2_fast_sparse4) }}
    SIGNED6 = {{ flag?(:dory2_signed_sparse6) }}
    # A bundle changes packet addresses. Both cooperative readers require
    # the compact stride, even when their switch is used on its own.
    BUNDLE6        = {{ flag?(:dory2_bundle_sparse6) }}
    GATHER6        = BUNDLE6 || {{ flag?(:dory2_gather_sparse6) }}
    COMPACT6       = GATHER6 || {{ flag?(:dory2_compact_sparse6) }}
    SHARED_D       = {{ flag?(:dory2_shared_sparse_d) }}
    FIRST6         = {{ flag?(:dory2_first_sparse6) }}
    SERIAL6        = {{ flag?(:dory2_serial_sparse6) }}
    PLANE6         = GATHER6 || {{ flag?(:dory2_plane_sparse6) }}
    PLANE_BASE6    = {{ flag?(:dory2_plane_base_sparse6) }}
    RESIDUAL_FAST6 = {{ flag?(:dory2_residual_fast6) }}
    PACKET6        = {{ flag?(:dory2_packet_sparse6) }}
    GDP_SLIM_SIMD  = {{ flag?(:dory2_gdp_slim_simd) }}
    GDP_MIXED_FAST = {{ flag?(:dory2_gdp_mixed_fast) }}
    GDP_Q4_UNIFORM = {{ flag?(:dory2_gdp_q4_uniform) }}
    GDP_HDR_BCAST  = {{ flag?(:dory2_gdp_q4_header_bcast) }}
    GDP_PLANE      = {{ flag?(:dory2_gdp_plane) }}
    GDP_VECX       = {{ flag?(:dory2_gdp_vecx) }}
    GDP_TILE       = {{ flag?(:dory2_gdp_tile) }}
    GDP_WEAVE      = {{ flag?(:dory2_gdp_weave) || flag?(:dory2_gdp_weave_pair) }}
    GDP_WEAVE_PAIR = {{ flag?(:dory2_gdp_weave_pair) }}
    SOLO_UP        = {{ flag?(:dory2_solo_up) }}
    SOLO_GDP       = {{ flag?(:dory2_solo_gdp) }}
    UP_ROWS        = {{ flag?(:dory2_q4_up1) ? 1 : (flag?(:dory2_q4_up4) ? 4 : 2) }}
    GDP_ROWS       = {{ flag?(:dory2_q4_gdp1) ? 1 : (flag?(:dory2_q4_gdp4) ? 4 : 2) }}
    WAVE_UP        = {{ flag?(:dory2_wave_up) }}
    WAVE_GDP       = {{ flag?(:dory2_wave_gdp) }}
    WAVE_BROADCAST = {{ flag?(:dory2_wave_broadcast) }}
    DIRECT_UP      = {{ flag?(:dory2_direct_up) }}
    DIRECT_GDP     = {{ flag?(:dory2_direct_gdp) }}
    FIXED_Q4       = {{ flag?(:dory2_fixed_q4) }}
    PREFIX_Q4      = {{ flag?(:dory2_prefix_q4) }}
    COLUMN_Q4      = {{ flag?(:dory2_column_q4) }}
    SHORT_UP       = {{ flag?(:dory2_short_up) }}
    SHORT_GDP      = {{ flag?(:dory2_short_gdp) }}
    ZIP_UP         = {{ flag?(:dory2_zip_up) }}
    ZIP_GDP        = {{ flag?(:dory2_zip_gdp) }}
    PAIR_UP        = {{ flag?(:dory2_pair_up) }}
    PAIR_GDP       = {{ flag?(:dory2_pair_gdp) }}
    PACKED_Q4      = {{ flag?(:dory2_packed_q4) }}
    HEAD_ROWS      = {{ flag?(:dory2_q6_head4) ? 4 : (flag?(:dory2_q6_head) ? 2 : 0) }}
    PACKED_Q6      = {{ flag?(:dory2_packed_q6) }}
    DOT_Q4         = {{ flag?(:dory2_dot_q4) }}
    BYTE_Q4        = {{ flag?(:dory2_byte_q4) }}
    REUSE_Q4       = {{ flag?(:dory2_reuse_q4) }}
    RMS_ADAPTER    = {{ flag?(:dory2_rms_adapter) ? (flag?(:dory2_rms_adapter4) ? 4 : (flag?(:dory2_rms_adapter2) ? 2 : 1)) : 0 }}
    RESIDUAL_NORM  = {{ flag?(:dory2_residual_norm) }}

    PRODUCER_RESIDUAL = {{ flag?(:dory2_producer_residual) }}
    PRODUCER_SPARSE   = {{ flag?(:dory2_producer_sparse) }}

    MODES = {q4: Q4, q6: Q6, packed_q4: PACKED_Q4, packed_q6: PACKED_Q6, sparse4: SPARSE4, signed6: SIGNED6, compact6: COMPACT6, shared_d: SHARED_D, first6: FIRST6, gdp_tile: GDP_TILE, gdp_weave: GDP_WEAVE, gdp_weave_pair: GDP_WEAVE_PAIR, serial6: SERIAL6, plane6: PLANE6, plane_base6: PLANE_BASE6, residual_fast6: RESIDUAL_FAST6, gdp_mixed_fast: GDP_MIXED_FAST, gdp_slim_simd: GDP_SLIM_SIMD, packet6: PACKET6, gather6: GATHER6, bundle6: BUNDLE6, gdp_plane: GDP_PLANE, gdp_vecx: GDP_VECX, gdp_q4_header_bcast: GDP_HDR_BCAST, gdp_q4_uniform: GDP_Q4_UNIFORM, up_rows: UP_ROWS, gdp_rows: GDP_ROWS, wave_up: WAVE_UP, wave_gdp: WAVE_GDP, wave_broadcast: WAVE_BROADCAST, pair_up: PAIR_UP, pair_gdp: PAIR_GDP, solo_up: SOLO_UP, solo_gdp: SOLO_GDP, byte_q4: BYTE_Q4, reuse_q4: REUSE_Q4, dot_q4: DOT_Q4, zip_up: ZIP_UP, zip_gdp: ZIP_GDP, short_up: SHORT_UP, short_gdp: SHORT_GDP, direct_up: DIRECT_UP, direct_gdp: DIRECT_GDP, fixed_q4: FIXED_Q4, column_q4: COLUMN_Q4, prefix_q4: PREFIX_Q4, head_rows: HEAD_ROWS, rms_adapter: RMS_ADAPTER, residual_norm: RESIDUAL_NORM, producer_residual: PRODUCER_RESIDUAL, producer_sparse: PRODUCER_SPARSE}

    PACKED_Q4_PREFIX = PACKED_Q4 ? "#define DORY2_PACKED_Q4 1\n" : ""
    PACKED_Q6_PREFIX = PACKED_Q6 ? "#define DORY2_PACKED_Q6 1\n" : ""
    Q6_MV            = Q6 || PACKED_Q6 ? "dory2_mv_q6_k_packed" : "simd_mv_q6k_f32_packed"
  end

  private lib WeightPlatform
    fun gs_max_buffer_length : Int64
  end

  # Pages stay borrowed through the last synchronous command. Adjacent windows
  # may share a read-only page, but every tensor has a strict logical extent.
  class Weights
    getter inspector : Inspector
    @base = Pointer(UInt8).null
    @bytes = 0_i64
    @sessions = 0
    @windows = [] of ML::MetalBuffer
    @views = {} of String => View
    {% if flag?(:dory2_wave_up) || flag?(:dory2_wave_gdp) %}
      @q4_wave = {} of String => View
    {% end %}
    {% if flag?(:dory2_zip_up) || flag?(:dory2_zip_gdp) %}
      @q4_zip = {} of String => View
    {% end %}
    {% if flag?(:dory2_direct_up) || flag?(:dory2_direct_gdp) %}
      {% if flag?(:dory2_prefix_q4) %}
        alias DirectRow = Q4Prefix
      {% elsif flag?(:dory2_column_q4) %}
        alias DirectRow = Q4Column
      {% elsif flag?(:dory2_fixed_q4) %}
        alias DirectRow = Q4Fixed
      {% else %}
        alias DirectRow = Q4Direct
      {% end %}
      # A variable-size matrix has a wave directory instead of a row pitch.
      DIRECT_ROW_BYTES = {% if flag?(:dory2_prefix_q4) %} nil {% else %} DirectRow::ROW_BYTES {% end %}
      @q4_direct = {} of String => View
    {% end %}
    {% if flag?(:dory2_short_up) || flag?(:dory2_short_gdp) %}
      @q4_short = {} of String => View
    {% end %}
    @compact_gdp = {} of String => View
    {% if flag?(:dory2_gdp_slim) || flag?(:dory2_gdp_plane) %}
      @packed_gdp_v = {} of String => View
      {% if flag?(:dory2_gdp_plane) %}
        private alias PackedGDPV = GDPPlane
      {% else %}
        private alias PackedGDPV = GDPSlim
      {% end %}
    {% end %}
    GDP_INPUTS = {"attn_v", "attn_k", "attn_q", "attn_gate", "ssm_alpha", "ssm_beta"}
    @lut8 = {} of String => View
    @sparse_down = {} of String => View

    private SIGNED6_PREFIX   = DecodeUnpack::SIGNED6 ? "#define DORY2_SIGNED_SPARSE6 1\n" : ""
    private COMPACT6_PREFIX  = DecodeUnpack::COMPACT6 ? "#define DORY2_COMPACT_SPARSE6 1\n" : ""
    private FIRST6_PREFIX    = DecodeUnpack::FIRST6 ? "#define DORY2_FIRST_SPARSE6 1\n" : ""
    private SERIAL6_PREFIX   = DecodeUnpack::SERIAL6 ? "#define DORY2_SERIAL_SPARSE6 1\n" : ""
    private PLANE6_PREFIX    = DecodeUnpack::PLANE6 ? "#define DORY2_PLANE_SPARSE6 1\n" : ""
    private PACKET6_PREFIX   = DecodeUnpack::PACKET6 ? "#define DORY2_PACKET_SPARSE6 1\n" : ""
    private RESIDUAL6_PREFIX = DecodeUnpack::RESIDUAL_FAST6 ? "#define DORY2_RESIDUAL_FAST6 1\n" : ""
    private BASE6_PREFIX     = DecodeUnpack::PLANE_BASE6 ? "#define DORY2_PLANE_BASE_SPARSE6 1\n" : ""
    private GATHER6_PREFIX   = DecodeUnpack::GATHER6 ? "#define DORY2_GATHER_SPARSE6 1\n" : ""
    private BUNDLE6_PREFIX   = DecodeUnpack::BUNDLE6 ? "#define DORY2_BUNDLE_SPARSE6 1\n" : ""
    private SHARED_D_PREFIX  = DecodeUnpack::SHARED_D ? "#define DORY2_SHARED_SPARSE_D 1\n" : ""
    private SPARSE4_PREFIX   = DecodeUnpack::SPARSE4 ? "#define DORY2_FAST_SPARSE 1\n" : ""
    SPARSE_DOWN      = DecodeUnpack::PACKED_Q6_PREFIX + SIGNED6_PREFIX + COMPACT6_PREFIX + SHARED_D_PREFIX + FIRST6_PREFIX + SERIAL6_PREFIX + PLANE6_PREFIX + PACKET6_PREFIX + RESIDUAL6_PREFIX + BASE6_PREFIX + GATHER6_PREFIX + BUNDLE6_PREFIX + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/sparse_down.metal") }}
    SPARSE_Q4_DOWN   = DecodeUnpack::PACKED_Q4_PREFIX + SPARSE4_PREFIX + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/sparse_q4_down.metal") }}
    # Q4_K retains 128 code bytes, four half-scale bytes and 16 expanded
    # scale/minimum bytes per block, plus four flags per 32-row tile.
    private PACKED_Q4_BYTES = 3072_i64 * 48 * 148 + (3072 // 32) * 16
    # Both layouts retain 192 code bytes and half d. The compact layout
    # keeps each signed scale once, the original stores it four times.
    # Each 32-row tile also has two masks for nonfinite d values.
    private Q6_BLOCK_BYTES  = DecodeUnpack::COMPACT6 ? 210 : 258
    private PACKED_Q6_BYTES = 3072_i64 * 48 * Q6_BLOCK_BYTES + (3072 // 32) * 8

    def initialize(path : String, *, lut8_path : String? = nil)
      @inspector = Inspector.new(path)
      begin
        @inspector.config.validate_4b!
        raise "Metal is unavailable" unless ML::Metal::Device.init!
        gguf = @inspector.gguf
        page = LibC.sysconf(LibC::SC_PAGESIZE).to_i64
        raise IO::Error.new("Invalid mapping page size") unless page > 0
        limit = Math.min(WeightPlatform.gs_max_buffer_length, 1_i64 << 30)
        File.open(path) do |f|
          info = gguf.file_info
          unless f.info.same_file?(info) && f.size == info.size
            raise IO::Error.new("Dory2 file changed before mapping")
          end
          @bytes = (f.size + page - 1) // page * page
          device = ML::Metal::Device.instance
          if @bytes > device.recommended_working_set_size - device.current_allocated_size
            raise IO::Error.new("Insufficient Metal working set for Dory2")
          end
          ptr = LibC.mmap(Pointer(Void).null, @bytes.to_u64, LibC::PROT_READ,
            LibC::MAP_PRIVATE, f.fd, 0_i64)
          raise IO::Error.from_errno("Cannot map Dory2 weights") if ptr == LibC::MAP_FAILED
          @base = ptr.as(UInt8*)
        end
        sorted = gguf.tensors.sort_by(&.offset)
        i = 0
        while i < sorted.size
          start = (gguf.data_offset + sorted[i].offset.to_i64) // page * page
          finish = start
          j = i
          while j < sorted.size
            t = sorted[j]
            last = gguf.data_offset + t.offset.to_i64 + t.data_bytes
            stop = (last + page - 1) // page * page
            break if stop - start > limit
            finish = stop
            j += 1
          end
          raise IO::Error.new("Cannot fit Dory2 weight window") if j == i || finish > @bytes
          buffer = ML::MetalBuffer.wrap_no_copy((@base + start).as(Void*), finish - start)
          @windows << buffer
          while i < j
            t = sorted[i]
            @views[t.name] = View.new(buffer, gguf.data_offset + t.offset.to_i64 - start, t.data_bytes)
            i += 1
          end
        end
        load_lut8(lut8_path) if lut8_path
        {% if flag?(:dory2_gdp_compact) %}
          prepare_compact_gdp if @inspector.quantized?
        {% end %}
        {% if flag?(:dory2_gdp_slim) || flag?(:dory2_gdp_plane) %}
          prepare_packed_gdp_v if @inspector.quantized?
        {% end %}
      rescue ex
        close
        raise ex
      end
    end

    def [](name : String) : View
      @views[name]
    end

    {% if flag?(:dory2_wave_up) || flag?(:dory2_wave_gdp) || flag?(:dory2_zip_up) || flag?(:dory2_zip_gdp) || flag?(:dory2_short_up) || flag?(:dory2_short_gdp) || flag?(:dory2_direct_up) || flag?(:dory2_direct_gdp) %}
      # Build once per physical tensor on the single-threaded owner. Read the
      # active view (including a V overlay) and skip matrices served by G32.
      private def packed_q4_weight(name : String, cache : Hash(String, View), row_bytes : Int32? = Q4Wave::ROW_BYTES, & : Bytes, Bytes -> Nil) : View
        if cached = cache[name]?
          return cached
        end
        raw = @views[name]
        tensor = @inspector.tensor(name)
        unless tensor.type.q4_k? && tensor.dims.size == 2 && tensor.dims[0] == 3072 &&
               raw.size == tensor.data_bytes && raw.size == tensor.dims[1] * Q4Wave::ROW_BYTES &&
               raw.buffer.storage_mode == ML::StorageMode::Shared
          raise ArgumentError.new("Invalid Dory2 packed Q4 matrix #{name}")
        end
        device = ML::Metal::Device.instance
        source = Bytes.new(raw.buffer.contents.as(UInt8*) + raw.offset, raw.size.to_i, read_only: true)
        bytes = row_bytes ? tensor.dims[1].to_i64 * row_bytes : Q4Prefix.packed_bytes(source).to_i64
        if bytes > Math.min(WeightPlatform.gs_max_buffer_length,
             device.recommended_working_set_size - device.current_allocated_size)
          raise IO::Error.new("Insufficient Metal working set for packed Q4 matrix #{name}")
        end
        buffer = ML::MetalBuffer.new(bytes)
        begin
          target = Bytes.new(buffer.contents.as(UInt8*), bytes.to_i)
          yield source, target
          @windows << buffer
          cache[name] = View.new(buffer)
        rescue ex
          @windows.pop if @windows.last? == buffer
          buffer.release
          raise ex
        end
      end
    {% end %}

    {% if flag?(:dory2_wave_up) || flag?(:dory2_zip_up) || flag?(:dory2_short_up) || flag?(:dory2_direct_up) %}
      def ffn_up_decode_weight(name : String) : View
        {% if flag?(:dory2_direct_up) %}
          packed_q4_weight(name, @q4_direct, DIRECT_ROW_BYTES) { |src, dst| DirectRow.pack!(src, dst) }
        {% elsif flag?(:dory2_short_up) %}
          packed_q4_weight(name, @q4_short, Q4Short::ROW_BYTES) { |src, dst| Q4Short.pack!(src, dst) }
        {% elsif flag?(:dory2_zip_up) %}
          packed_q4_weight(name, @q4_zip) { |src, dst| Q4Zip.pack!(src, dst) }
        {% else %}
          packed_q4_weight(name, @q4_wave) { |src, dst| Q4Wave.pack!(src, dst) }
        {% end %}
      end
    {% end %}

    # The grouped decode shader and binding must agree on the row stride.
    # Keep the original views for prefill, standalone projections and fallbacks.
    def gdp_decode_weight(name : String, *, prepare : Bool = true) : View
      {% if flag?(:dory2_gdp_slim) || flag?(:dory2_gdp_plane) %}
        if packed = @packed_gdp_v[name]?
          return packed
        end
      {% end %}
      {% if flag?(:dory2_gdp_compact) %}
        return @compact_gdp[name] if @inspector.tensor(name).type.q4_k?
      {% elsif flag?(:dory2_wave_gdp) || flag?(:dory2_zip_gdp) || flag?(:dory2_short_gdp) || flag?(:dory2_direct_gdp) %}
        # Profiling the current storage must never materialize a new view.
        if @inspector.tensor(name).type.q4_k?
          {% if flag?(:dory2_direct_gdp) %}
            return @q4_direct[name]? || @views[name] unless prepare
            return packed_q4_weight(name, @q4_direct, DIRECT_ROW_BYTES) { |src, dst| DirectRow.pack!(src, dst) }
          {% elsif flag?(:dory2_short_gdp) %}
            return @q4_short[name]? || @views[name] unless prepare
            return packed_q4_weight(name, @q4_short, Q4Short::ROW_BYTES) { |src, dst| Q4Short.pack!(src, dst) }
          {% elsif flag?(:dory2_zip_gdp) %}
            return @q4_zip[name]? || @views[name] unless prepare
            return packed_q4_weight(name, @q4_zip) { |src, dst| Q4Zip.pack!(src, dst) }
          {% else %}
            return @q4_wave[name]? || @views[name] unless prepare
            return packed_q4_weight(name, @q4_wave) { |src, dst| Q4Wave.pack!(src, dst) }
          {% end %}
        end
      {% end %}
      @views[name]
    end

    def gdp_q6_decode_kernel(name : String) : String
      {% if flag?(:dory2_gdp_plane) %}
        raise "Missing Q6_K GDP plane for #{name}" unless @packed_gdp_v.has_key?(name)
        "dory2_gdp_q6_k_decode_plane"
      {% elsif flag?(:dory2_gdp_slim) %}
        @packed_gdp_v.has_key?(name) ? "dory2_gdp_q6_k_decode_slim" : "dory2_gdp_q6_k_decode"
      {% else %}
        "dory2_gdp_q6_k_decode"
      {% end %}
    end

    private def prepare_compact_gdp : Nil
      layers = @inspector.config.layout(2, CacheMode::PerLoop).layers.select(&.kind.gdp?)
      tensors = layers.map(&.physical).uniq.flat_map do |id|
        GDP_INPUTS.map { |key| @inspector.tensor("blk.#{id}.#{key}.weight") }.to_a
      end.select(&.type.q4_k?)
      return if tensors.empty?
      size = tensors.sum { |t| t.dims[1] * GDPCompact::Q4_ROW_BYTES }
      device = ML::Metal::Device.instance
      if size > Math.min(WeightPlatform.gs_max_buffer_length,
           device.recommended_working_set_size - device.current_allocated_size)
        raise IO::Error.new("Insufficient Metal working set for compact GDP")
      end
      buffer = ML::MetalBuffer.new(size)
      @windows << buffer
      offset = 0_i64
      tensors.each do |t|
        rows = t.dims[1].to_i
        bytes = rows.to_i64 * GDPCompact::Q4_ROW_BYTES
        source = Bytes.new(@base + @inspector.gguf.data_offset + t.offset.to_i64, t.data_bytes.to_i)
        dest = Bytes.new(buffer.contents.as(UInt8*) + offset, bytes.to_i)
        GDPCompact.pack_q4_k_matrix!(source, rows, dest)
        @compact_gdp[t.name] = View.new(buffer, offset, bytes)
        offset += bytes
      end
    end

    private def prepare_packed_gdp_v : Nil
      layers = @inspector.config.layout(2, CacheMode::PerLoop).layers.select(&.kind.gdp?)
      tensors = layers.map(&.physical).uniq.map do |id|
        @inspector.tensor("blk.#{id}.attn_v.weight")
      end.select(&.type.q6_k?)
      return if tensors.empty?
      size = tensors.sum { |t| t.dims[1] * PackedGDPV::Q6_ROW_BYTES }
      device = ML::Metal::Device.instance
      if size > Math.min(WeightPlatform.gs_max_buffer_length,
           device.recommended_working_set_size - device.current_allocated_size)
        raise IO::Error.new("Insufficient Metal working set for packed GDP V")
      end
      buffer = ML::MetalBuffer.new(size)
      @windows << buffer
      offset = 0_i64
      tensors.each do |t|
        rows = t.dims[1].to_i
        {% if flag?(:dory2_gdp_plane) %}
          # The shader locates the metadata after all 9,216 code rows.
          unless rows == GDPPlane::Q6_ROWS && t.dims[0] == 3072 && offset % 128 == 0
            raise ArgumentError.new("Invalid GDP V plane geometry for #{t.name}")
          end
        {% end %}
        bytes = rows.to_i64 * PackedGDPV::Q6_ROW_BYTES
        source = Bytes.new(@base + @inspector.gguf.data_offset + t.offset.to_i64, t.data_bytes.to_i)
        dest = Bytes.new(buffer.contents.as(UInt8*) + offset, bytes.to_i)
        begin
          PackedGDPV.pack_q6_k_matrix!(source, rows, dest)
          @packed_gdp_v[t.name] = View.new(buffer, offset, bytes)
        rescue GDPSlim::NeedsWide
          # The grouped decoder selects the native stride for this tensor.
        end
        offset += bytes
      end
    end

    # All layouts transpose 32x32 partial sums. Paired Q6_K assigns two
    # columns to each SIMD group while Q4_K always uses the full group.
    SPARSE_THREADS    = 32 * 32
    SPARSE_Q6_THREADS = DecodeUnpack::SERIAL6 ? 16 * 32 : SPARSE_THREADS

    def self.sparse_threads(q4 : Bool) : Int32
      q4 ? SPARSE_THREADS : SPARSE_Q6_THREADS
    end

    # Pack selected physical FFNs once, including both uses in the loop.
    # The original GGUF remains available for prefill and strict projection.
    # Queued sessions sharing this owner also share the immutable packed views.
    def prepare_sparse_down : Nil
      raise IO::Error.new("Closed Dory2 weights") if @base.null?
      return unless @sparse_down.empty? && @inspector.quantized?
      # Keep the sparsest windows first when the optional cache is capped.
      priority = [1, 3, 6, 8, 10, 13, 40, 47, 15, 34]
      prepare_sparse_group(priority | Inspector::Q6_K_FFN_DOWN, q4: false)
      # Only these Q4_K layers repaid the mask pass in the decode replay.
      # Reserve space for Q6_K first when the working set is limited.
      prepare_sparse_group([36, 38, 43, 45], q4: true)
    end

    private def prepare_sparse_group(layers : Array(Int32), *, q4 : Bool) : Nil
      packed_bytes = q4 ? PACKED_Q4_BYTES : PACKED_Q6_BYTES
      source_bytes = 3072_i64 * 48 * (q4 ? 144 : 210)
      names = layers.map { |i| "blk.#{i}.ffn_down.weight" }.select do |name|
        tensor = @inspector.tensor(name)
        (q4 ? tensor.type.q4_k? : tensor.type.q6_k?) && tensor.dims == [12288_i64, 3072_i64] &&
          @views[name].size == source_bytes && @views[name].offset % 16 == 0
      end
      return if names.empty?
      device = ML::Metal::Device.instance
      available = Math.min(WeightPlatform.gs_max_buffer_length,
        device.recommended_working_set_size - device.current_allocated_size)
      return if available < packed_bytes
      names = names.first(Math.min(names.size, available // packed_bytes).to_i32)
      size = packed_bytes * names.size
      # A working-set estimate does not guarantee allocation. Keep the
      # original dense path if optional Metal resources are unavailable.
      # Once encoding starts, propagate command failures to the session.
      begin
        source = q4 ? SPARSE_Q4_DOWN : SPARSE_DOWN
        pack = ML::Metal::PipelineCache.get_or_compile(q4 ? "dory2_pack_sparse_q4_down" : "dory2_pack_sparse_down", source)
        mask = ML::Metal::PipelineCache.get_or_compile(q4 ? "dory2_sparse_q4_down_mask" : "dory2_sparse_down_mask", source)
        gated = ML::Metal::PipelineCache.get_or_compile(q4 ? "dory2_sparse_q4_down_residual" : "dory2_sparse_down_residual", source)
        return unless {pack, mask}.all? { |p| p.thread_execution_width == 32 && p.max_total_threads_per_threadgroup >= 32 } &&
                      gated.thread_execution_width == 32 && gated.max_total_threads_per_threadgroup >= Weights.sparse_threads(q4)
        unless q4
          {% if flag?(:dory2_producer_sparse) %}
            add = ML::Metal::PipelineCache.get_or_compile("dory2_sparse_down_add", source)
            return unless add.thread_execution_width == 32 && add.max_total_threads_per_threadgroup >= SPARSE_Q6_THREADS
          {% end %}
          down = ML::Metal::PipelineCache.get_or_compile("dory2_sparse_down", source)
          return unless down.thread_execution_width == 32 && down.max_total_threads_per_threadgroup >= SPARSE_Q6_THREADS
        end
        buffer = ML::MetalBuffer.new(size, ML::StorageMode::Private)
      rescue
        return
      end
      begin
        packed = {} of String => View
        ML::Metal::Dispatch.execute(pack) do |enc|
          names.each_with_index do |name, i|
            dst = View.new(buffer, i * packed_bytes, packed_bytes)
            @views[name].bind(enc, 0)
            dst.bind(enc, 1, ML::Metal::BufferAccess::Write)
            enc.dispatch_threadgroups({3072 // 32, 48, 1}, {32, 1, 1})
            packed[name] = dst
          end
        end
        @windows << buffer
        @sparse_down.merge!(packed)
      rescue ex
        buffer.release
        raise ex
      end
    end

    private def load_lut8(path : String) : Nil
      raise ArgumentError.new("LUT8 requires Q4_K_M weights") unless @inspector.quantized?
      layers = @inspector.config.layout(2, CacheMode::PerLoop).layers
      allowed = layers.select(&.kind.mlp?).map(&.physical).uniq
      # Hash the same mapping that feeds the GPU, excluding page padding.
      hash = Digest::SHA256.new
      offset = 0_i64
      size = @inspector.gguf.file_info.size
      while offset < size
        n = Math.min(size - offset, 1_i64 << 26).to_i32
        hash.update(Bytes.new(@base + offset, n))
        offset += n
      end
      device = ML::Metal::Device.instance
      File.open(path, "rb") do |file|
        LUT8Bundle.read_pairs(file, hash.final, allowed) do |id, bytes, patch|
          name = "blk.#{id}.ffn_up.weight"
          tensor = @inspector.tensor(name)
          unless tensor.type.q4_k? && tensor.dims == [3072_i64, 12288_i64]
            raise ArgumentError.new("Unexpected LUT8 target #{name}")
          end
          if bytes.size.to_i64 + (patch.try(&.size) || 0) > device.recommended_working_set_size - device.current_allocated_size
            raise IO::Error.new("Insufficient Metal working set for LUT8")
          end
          buffer = ML::MetalBuffer.new(bytes.size.to_i64)
          @windows << buffer
          Bytes.new(buffer.contents.as(UInt8*), bytes.size).copy_from(bytes)
          @lut8[name] = View.new(buffer)
          if patch
            # Install the paired native matrix before any sparse repacking.
            # Keep the original read-only GGUF mapping unchanged.
            down = "blk.#{id}.ffn_down.weight"
            tensor = @inspector.tensor(down)
            unless (tensor.type.q4_k? || tensor.type.q6_k?) &&
                   tensor.dims == [12288_i64, 3072_i64] && tensor.data_bytes == patch.size
              raise ArgumentError.new("Unexpected LUT8 down target #{down}")
            end
            original = @base + @inspector.gguf.data_offset + tensor.offset.to_i64
            adjusted = ML::MetalBuffer.new(tensor.data_bytes)
            @windows << adjusted
            data = Bytes.new(adjusted.contents.as(UInt8*), patch.size)
            data.copy_from(Bytes.new(original, patch.size))
            patch.apply(data)
            @views[down] = View.new(adjusted)
          end
        end
      end
    end

    def lut8?(name : String) : View?
      return if @lut8.empty?
      @lut8[name]?
    end

    def sparse_down?(name : String) : View?
      @sparse_down[name]?
    end

    # Like Session, the owner is single-threaded. Keep the mmap alive even
    # when multiple independent sessions are interleaved on the same thread.
    def acquire_session : Nil
      raise IO::Error.new("Closed Dory2 weights") if @base.null?
      @sessions += 1
    end

    def release_session : Nil
      @sessions -= 1
    end

    def close : Nil
      raise IO::Error.new("Close Dory2 sessions before weights") unless @sessions == 0
      @lut8.clear
      @compact_gdp.clear
      {% if flag?(:dory2_wave_up) || flag?(:dory2_wave_gdp) %}
        @q4_wave.clear
      {% end %}
      {% if flag?(:dory2_gdp_slim) || flag?(:dory2_gdp_plane) %}
        @packed_gdp_v.clear
      {% end %}
      {% if flag?(:dory2_zip_up) || flag?(:dory2_zip_gdp) %}
        @q4_zip.clear
      {% end %}
      {% if flag?(:dory2_short_up) || flag?(:dory2_short_gdp) %}
        @q4_short.clear
      {% end %}
      {% if flag?(:dory2_direct_up) || flag?(:dory2_direct_gdp) %}
        @q4_direct.clear
      {% end %}
      @sparse_down.clear
      @views.clear
      @windows.each(&.release)
      @windows.clear
      unless @base.null?
        LibC.munmap(@base.as(Void*), @bytes.to_u64)
        @base = Pointer(UInt8).null
      end
      @inspector.close
    end
  end
end
