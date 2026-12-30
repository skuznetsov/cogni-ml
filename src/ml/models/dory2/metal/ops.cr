require "./weights"
require "./gdp_prefill"
require "../../qwen4/metal/expert_projection"
require "../../qwen4/metal/strict_argmax"

module ML::Dory2::Metal
  # A column range shared by every token in a bounded, row-major scratch
  # matrix. Packed GDP and attention projections write disjoint columns.
  struct Rows
    MAX_COUNT = GDPBlock::MAX_PREFILL
    getter storage : View
    getter count : Int32
    getter width : Int32
    getter stride : Int32

    def initialize(@storage, @count, @width, @stride)
      unless @count.in?(1..MAX_COUNT) && @storage.offset % 4 == 0 && @width > 0 && @width <= @stride &&
             @storage.size <= Int32::MAX.to_i64 * 4 &&
             ((@count - 1).to_i64 * @stride + @width) * 4 == @storage.size
        raise ArgumentError.new("Invalid Dory2 scratch rows")
      end
    end

    def [](index : Int32) : View
      raise IndexError.new unless 0 <= index < @count
      @storage.slice(index * @stride, @width)
    end

    def slice(first : Int32, width : Int32) : Rows
      raise ArgumentError.new("Columns outside Dory2 row") unless first >= 0 && width > 0 && first <= @width - width
      Rows.new(@storage.slice(first, (@count - 1) * @stride + width), @count, width, @stride)
    end
  end

  # All dispatches are serial within the caller's command buffer.
  struct Ops
    UP_DECODE_THREADS  = {{ flag?(:dory2_up_trio) ? 96 : (flag?(:dory2_up_quad) ? 128 : (flag?(:dory2_solo_up) ? 32 : 64)) }}
    GDP_DECODE_THREADS = {{ flag?(:dory2_gdp_quad) ? 128 : (flag?(:dory2_solo_gdp) ? 32 : 64) }}
    GDP_MIXED_THREADS  = DecodeUnpack::GDP_WEAVE_PAIR ? 128 : GDP_DECODE_THREADS
    private ROWS_PREFIX        = "#define DORY2_UP_Q4_ROWS #{DecodeUnpack::UP_ROWS}\n#define DORY2_GDP_Q4_ROWS #{DecodeUnpack::GDP_ROWS}\n"
    private GDP_PREFIX         = (GDP_DECODE_THREADS == 128 ? "#define DORY2_GDP_QUAD 1\n" : "") +
                                 (UP_DECODE_THREADS == 96 ? "#define DORY2_UP_TRIO 1\n" : "") +
                                 (UP_DECODE_THREADS == 128 ? "#define DORY2_UP_QUAD 1\n" : "") +
                                 (DecodeUnpack::GDP_WEAVE ? "#define DORY2_GDP_WEAVE 1\n" : "") +
                                 (DecodeUnpack::GDP_WEAVE_PAIR ? "#define DORY2_GDP_WEAVE_PAIR 1\n" : "") +
                                 (DecodeUnpack::SOLO_UP ? "#define DORY2_SOLO_UP 1\n" : "") +
                                 (DecodeUnpack::SOLO_GDP ? "#define DORY2_SOLO_GDP 1\n" : "")
    private GDP_MIXED_PREFIX   = DecodeUnpack::GDP_MIXED_FAST ? "#define DORY2_GDP_MIXED_FAST 1\n" : ""
    private GDP_UNIFORM_PREFIX = DecodeUnpack::GDP_Q4_UNIFORM ? "#define DORY2_GDP_Q4_UNIFORM 1\n" : ""
    private GDP_HDR_PREFIX     = DecodeUnpack::GDP_HDR_BCAST ? "#define DORY2_GDP_Q4_HEADER_BCAST 1\n" : ""
    private GDP_VECX_PREFIX    = DecodeUnpack::GDP_VECX ? "#define DORY2_GDP_VECX 1\n" : ""
    private GDP_TILE_PREFIX    = DecodeUnpack::GDP_TILE ? "#define DORY2_GDP_TILE 1\n" : ""
    private Q4_PREFIX          = DecodeUnpack::Q4 ? "#define DORY2_FAST_Q4 1\n" : ""
    private Q6_PREFIX          = DecodeUnpack::Q6 ? "#define DORY2_FAST_Q6 1\n" : ""

    private SOURCE       = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/decoder.metal") }} + "\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/attention_gqa.metal") }}
    private BF16         = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/projection.metal") }}
    private Q4_MV        = {{ read_file("#{__DIR__}/../../../metal/kernels/shared/gemm_q4k.metal") }}
    private Q6_MV        = {{ read_file("#{__DIR__}/../../../metal/kernels/shared/gemm_q56k.metal") }}
    private Q6_DECODE_MV = DecodeUnpack::PACKED_Q6_PREFIX + Q6_PREFIX + Q6_MV
    {% if flag?(:dory2_q6_head) || flag?(:dory2_q6_head4) %}
      private HEAD_MV = Q6_DECODE_MV + "\n#define DORY2_Q6_HEAD_ROWS #{DecodeUnpack::HEAD_ROWS}\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/q6_head.metal") }}
    {% end %}
    private LUT8_MV = Q4_MV + "\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/lut8_up.metal") }}
    {% if flag?(:dory2_gdp_compact) %}
      private GDP_FORMAT = "#define DORY2_GDP_COMPACT 1\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/gdp_compact.metal") }} + "\n"
    {% else %}
      private GDP_FORMAT = ""
    {% end %}
    {% if flag?(:dory2_gdp_slim) %}
      private SLIM_SIMD_PREFIX = DecodeUnpack::GDP_SLIM_SIMD ? "#define DORY2_GDP_SLIM_SIMD 1\n" : ""
      private GDP_V_FORMAT = "#define DORY2_GDP_SLIM 1\n" + SLIM_SIMD_PREFIX + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/gdp_slim.metal") }} + "\n"
    {% elsif flag?(:dory2_gdp_plane) %}
      private GDP_V_FORMAT = "#define DORY2_GDP_PLANE 1\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/gdp_plane.metal") }} + "\n"
    {% else %}
      private GDP_V_FORMAT = ""
    {% end %}
    private WAVE_PREFIX = (DecodeUnpack::WAVE_UP ? "#define DORY2_WAVE_UP 1\n" : "") +
                          (DecodeUnpack::WAVE_GDP ? "#define DORY2_WAVE_GDP 1\n" : "") +
                          (DecodeUnpack::WAVE_BROADCAST ? "#define DORY2_WAVE_BROADCAST 1\n" : "")
    {% if flag?(:dory2_direct_up) || flag?(:dory2_direct_gdp) %}
      {% if flag?(:dory2_prefix_q4) %}
        private DIRECT_SOURCE = "#define DORY2_PREFIX_Q4 1\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/q4_prefix.metal") }} + "\n#define DORY2_DIRECT_LOAD dory2_q4_prefix_load\n"
      {% elsif flag?(:dory2_column_q4) %}
        private DIRECT_SOURCE = "#define DORY2_COLUMN_Q4 1\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/q4_column.metal") }} + "\n#define DORY2_DIRECT_LOAD dory2_q4_column_load\n"
      {% elsif flag?(:dory2_fixed_q4) %}
        private DIRECT_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/q4_fixed.metal") }} + "\n#define DORY2_DIRECT_LOAD dory2_q4_fixed_load\n"
      {% else %}
        private DIRECT_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/q4_direct.metal") }} + "\n#define DORY2_DIRECT_LOAD dory2_q4_direct_load\n"
      {% end %}
      private DIRECT_STRIDE = Weights::DIRECT_ROW_BYTES.try { |pitch| "#define DORY2_DIRECT_ROW_BYTES #{pitch}u\n" } || ""
      private DIRECT_PREFIX = (DecodeUnpack::DIRECT_UP ? "#define DORY2_DIRECT_UP 1\n" : "") +
                              (DecodeUnpack::DIRECT_GDP ? "#define DORY2_DIRECT_GDP 1\n" : "") +
                              DIRECT_STRIDE + DIRECT_SOURCE
    {% else %}
      private DIRECT_PREFIX = ""
    {% end %}
    private SHORT_PREFIX = (DecodeUnpack::SHORT_UP ? "#define DORY2_SHORT_UP 1\n" : "") +
                           (DecodeUnpack::SHORT_GDP ? "#define DORY2_SHORT_GDP 1\n" : "")
    private ZIP_PREFIX = (DecodeUnpack::ZIP_UP ? "#define DORY2_ZIP_UP 1\n" : "") +
                         (DecodeUnpack::ZIP_GDP ? "#define DORY2_ZIP_GDP 1\n" : "")
    private PAIR_PREFIX = (DecodeUnpack::PAIR_UP ? "#define DORY2_PAIR_UP 1\n" : "") +
                          (DecodeUnpack::PAIR_GDP ? "#define DORY2_PAIR_GDP 1\n" : "")
    {% if flag?(:dory2_pp_stage) && flag?(:dory2_pp_sg8) %}
      {% raise "Dory2 staged prefill requires both SIMD columns in one threadgroup" %}
    {% end %}
    {% if flag?(:dory2_pp_k8) && (flag?(:dory2_pp_stage) || flag?(:dory2_pp_sg8)) %}
      {% raise "Dory2 K8 scheduling requires the direct 64x128 prefill tile" %}
    {% end %}
    private PP_K8        = {{ flag?(:dory2_pp_k8) }}
    private PP_STAGE     = {{ flag?(:dory2_pp_stage) }}
    private PP_SG8       = {{ flag?(:dory2_pp_sg8) }}
    private TALL_THREADS = PP_SG8 ? 256 : 512

    private DOT_PREFIX = (DecodeUnpack::DOT_Q4 ? "#define DORY2_DOT_Q4 1\n" : "") +
                         (DecodeUnpack::BYTE_Q4 ? "#define DORY2_BYTE_Q4 1\n" : "") +
                         (DecodeUnpack::REUSE_Q4 ? "#define DORY2_REUSE_Q4 1\n" : "")
    private EPILOGUE  = DecodeUnpack::PRODUCER_RESIDUAL ? "#define DORY2_PRODUCER_RESIDUAL 1\n" : ""
    private GDP_MV    = EPILOGUE + DecodeUnpack::PACKED_Q4_PREFIX + Q4_PREFIX + Q4_MV + "\n" + Q6_DECODE_MV + "\n" + GDP_PREFIX + GDP_MIXED_PREFIX + GDP_UNIFORM_PREFIX + GDP_HDR_PREFIX + GDP_VECX_PREFIX + GDP_TILE_PREFIX + GDP_FORMAT + GDP_V_FORMAT + ROWS_PREFIX + WAVE_PREFIX + ZIP_PREFIX + DIRECT_PREFIX + SHORT_PREFIX + PAIR_PREFIX + DOT_PREFIX + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/gdp_q4_decode.metal") }}
    private PP_PREFIX = (PP_K8 ? "#define DORY2_PP_K8 1\n" : "") +
                        (PP_SG8 ? "#define DORY2_PP_SG8 1\n" : "") +
                        (PP_STAGE ? "#define DORY2_PP_STAGE 1\n" : "")
    private QUANT_MM  = PP_PREFIX + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/quant_prefill.metal") }}
    private FLASH     = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/attention_prefill.metal") }}
    private FLASH_GQA = "#define DORY2_GQA_PREFILL 1\n" + FLASH
    private MATRIX    = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/prefill.metal") }}
    getter encoder : ML::Metal::ComputeEncoder
    getter? decode_rows : Bool

    {% if flag?(:dory2_rms_adapter) && flag?(:dory2_residual_norm) %}
      {% raise "Dory2 RMS fusion variants consume the same normalization" %}
    {% end %}
    {% if (flag?(:dory2_rms_adapter2) || flag?(:dory2_rms_adapter4)) && (!flag?(:dory2_rms_adapter) || (flag?(:dory2_rms_adapter2) && flag?(:dory2_rms_adapter4))) %}
      {% raise "Select one row count with -Ddory2_rms_adapter" %}
    {% end %}

    def initialize(@encoder, @weights : Weights, @strict_prefill : Bool = false, *, @tile_scratch : View? = nil,
                   @decode_rows : Bool = false)
    end

    def kernel(name : String, *views : View) : Nil
      @encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, SOURCE))
      views.each_with_index { |view, i| view.bind(@encoder, i) }
    end

    def map(name : String, dst : View, *inputs) : Nil
      raise ArgumentError.new("Dory2 vector length mismatch") unless inputs.all? { |v| v.size == dst.size }
      kernel(name, dst, *inputs)
      @encoder.dispatch_1d((dst.size // 4).to_i32)
    end

    def map(name : String, dst : Rows, *inputs) : Nil
      raise ArgumentError.new("Expected packed Dory2 rows") unless dst.stride == dst.width
      args = inputs.map do |value|
        if value.is_a?(Rows)
          unless value.width == dst.width && value.stride == dst.width && value.count == dst.count
            raise ArgumentError.new("Dory2 vector shape mismatch")
          end
          value.storage
        else
          width = name == "dory2_mul" ? 256 : 3072
          unless name.in?({"dory2_mul", "dory2_add_bias", "dory2_modulate", "dory2_mix", "dory2_residual"}) &&
                 dst.width == width && value.size == width * 4
            raise ArgumentError.new("Dory2 broadcast shape mismatch")
          end
          value
        end
      end
      kernel(name, dst.storage, *args)
      @encoder.dispatch_1d(dst.count * dst.width)
    end

    private def rms_kernel(count : Int32) : String
      count == 1 && !@strict_prefill && @weights.inspector.quantized? ? "dory2_rms_decode" : "dory2_rms"
    end

    def norm(x : Rows, weight : String, dst : Rows, modulation : Tuple(View, View)? = nil) : Nil
      unless x.count == dst.count && x.width == 3072 && x.stride == 3072 &&
             dst.width == 3072 && dst.stride == 3072 && @weights[weight].size == 3072 * 4
        raise ArgumentError.new("Invalid Dory2 RMSNorm rows")
      end
      if modulation
        unless modulation.all? { |v| v.size == 3072 * 4 && v.buffer != dst.storage.buffer }
          raise ArgumentError.new("Invalid Dory2 RMSNorm modulation")
        end
        if !@strict_prefill && @weights.inspector.quantized?
          kernel(x.count == 1 ? "dory2_rms_mod_decode" : "dory2_rms_mod", x.storage, @weights[weight], dst.storage, *modulation)
          @encoder.dispatch_threadgroups({x.count, 1, 1}, {256, 1, 1})
          return
        end
      end
      kernel(rms_kernel(x.count), x.storage, @weights[weight], dst.storage)
      @encoder.dispatch_threadgroups({x.count, 1, 1}, {256, 1, 1})
      map("dory2_modulate", dst, *modulation) if modulation
    end

    def norm(x : View, weight : String, dst : View) : Nil
      unless x.size == 3072 * 4 && dst.size == x.size && @weights[weight].size == x.size
        raise ArgumentError.new("Invalid Dory2 RMSNorm shape")
      end
      kernel(rms_kernel(1), x, @weights[weight], dst)
      @encoder.dispatch_threadgroups({1, 1, 1}, {256, 1, 1})
    end

    # Each setBytes binding has a 4096-byte limit, independent of the number
    # of embedding dispatches in the command.
    private INLINE_IDS = 4096 // sizeof(Int32)

    def embed(tokens : Array(Int32), hidden : Rows) : Nil
      unless hidden.count == tokens.size && hidden.width == 3072 && hidden.stride == 3072 &&
             hidden.storage.offset % 16 == 0 && tokens.all? { |id| 0 <= id < 131072 }
        raise ArgumentError.new("Invalid Dory2 embedding rows")
      end
      table = @weights["token_embd.weight"]
      start = 0
      while start < tokens.size
        count = Math.min(INLINE_IDS, tokens.size - start)
        dst = hidden.storage.slice(start * 3072, count * 3072)
        embed_batch(table, count, dst) do |index|
          @encoder.set_bytes((tokens.to_unsafe + start).as(Void*), count * sizeof(Int32), index)
        end
        start += count
      end
    end

    # The producing command is earlier on this queue. The Q4_K embedding
    # bounds-checks even an invalid ID before the host has read the flag.
    def embed(head : ML::GGUF::Qwen4::Metal::StrictArgmax, hidden : Rows) : Nil
      unless @weights.inspector.quantized? && hidden.count == 1 && hidden.width == 3072 &&
             hidden.stride == 3072 && hidden.storage.offset % 16 == 0
        raise ArgumentError.new("Invalid Dory2 feedback embedding")
      end
      embed_batch(@weights["token_embd.weight"], 1, hidden.storage) { |index| head.bind_id(@encoder, index) }
    end

    private def embed_batch(table : View, count : Int32, dst : View, & : Int32 ->) : Nil
      if @weights.inspector.quantized?
        set_simd_pipeline("embed_q4k_f32_from_token_ids", Q4_MV, 256)
        table.bind(@encoder, 0)
        yield 1
        dst.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
        @encoder.set_value(3072_u32, 3)
        @encoder.set_value(131072_u32, 4)
        @encoder.set_value(count.to_u32, 5)
      else
        kernel("dory2_embedding", table, dst)
        yield 2
      end
      @encoder.dispatch_1d(3072 * count)
    end

    def project(name : String, input : View, output : View) : Nil
      project_rows(name, input, output, 1, (output.size // 4).to_i32)
    end

    # Only provisional guesses may use a vocabulary prefix. Validate the
    # full backing views as usual, then launch fewer complete Q6_K groups.
    DRAFT_VOCAB = 65536

    def draft_logits(input : View, output : View) : View
      project_rows("output.weight", input, output, 1, 131072, draft: true)
      output.slice(0, DRAFT_VOCAB)
    end

    def project(name : String, input : Rows, output : Rows) : Nil
      unless input.count == output.count && input.stride == input.width
        raise ArgumentError.new("Expected contiguous Dory2 projection inputs")
      end
      project_rows(name, input.storage, output.storage, input.count, output.stride)
    end

    # Each output row owns one hidden channel after the SIMD reduction.
    # Other layouts still materialize delta for the ordinary residual pass.
    def ffn_down_residual?(name : String, input : Rows, hidden : Rows, gate : View) : Bool
      return false if @strict_prefill || input.count != 1
      tensor = @weights.inspector.tensor(name)
      q4 = tensor.type.q4_k?
      return false unless tensor.type.q6_k? || (q4 && @weights.sparse_down?(name))
      weight = @weights[name]
      unless input.width == 12288 && input.stride == input.width && hidden.width == 3072 &&
             hidden.stride == hidden.width && hidden.count == 1 && gate.size == 3072 * 4 &&
             tensor.dims.size == 2 && tensor.dims[0] == 12288 && tensor.dims[1] == 3072 &&
             weight.size == tensor.data_bytes && weight.offset % 16 == 0 && input.storage.offset % 16 == 0 &&
             gate.offset % 4 == 0 && hidden.storage.buffer != input.storage.buffer &&
             hidden.storage.buffer != gate.buffer && hidden.storage.buffer != weight.buffer
        raise ArgumentError.new("Invalid Dory2 FFN down residual")
      end
      return true if sparse_down?(name, input.storage, hidden.storage, gate, q4: q4)
      return false if q4
      set_simd_pipeline("dory2_q6_k_down_residual", GDP_MV, 128)
      weight.bind(@encoder, 0)
      input.storage.bind(@encoder, 1)
      hidden.storage.bind(@encoder, 2, ML::Metal::BufferAccess::ReadWrite)
      gate.bind(@encoder, 3)
      @encoder.dispatch_threadgroups({3072 // 4, 1, 1}, {128, 1, 1})
      true
    end

    # For one token the 256-channel bottleneck fits one Q4_K block per
    # output row. Fuse the gate and the update to x into their projections.
    def adapter(prefix : String, x : Rows, down : Rows, gate : View, delta : Rows) : Nil
      dn = prefix + "loop_adapter_down.weight"
      up = prefix + "loop_adapter_up.weight"
      {% if flag?(:dory2_pp_adapter) %}
        # Only full tiles use the matrix epilogue. A verifier keeps the
        # single-row reduction, including when it encodes several rows.
        if !@strict_prefill && !@decode_rows && x.count % 64 == 0 && @weights.inspector.quantized? &&
           x.storage.offset % 32 == 0 && down.storage.offset % 32 == 0 && gate.offset % 32 == 0 &&
           @weights.inspector.tensor(dn).type.q4_k? && @weights.inspector.tensor(up).type.q4_k?
          wdn, wup = adapter_weights(dn, up, x, down, gate, x.count)
          adapter_tile("dory2_adapter_down_mm", wdn, x, down, gate, ML::Metal::BufferAccess::Write)
          adapter_tile("dory2_adapter_up_mm", wup, down, x, gate, ML::Metal::BufferAccess::ReadWrite)
          return
        end
      {% end %}
      if @strict_prefill || x.count != 1 || !@weights.inspector.quantized?
        project(dn, x, down)
        map("dory2_mul", down, gate)
        project(up, down, delta)
        map("dory2_add", x, delta)
        return
      end

      wdn, wup = adapter_weights(dn, up, x, down, gate)
      set_simd_pipeline("dory2_adapter_down", GDP_MV, 64)
      wdn.bind(@encoder, 0)
      x.storage.bind(@encoder, 1)
      down.storage.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
      gate.bind(@encoder, 3)
      @encoder.dispatch_threadgroups({256 // 2, 1, 1}, {64, 1, 1})

      adapter_up(wup, down, x)
    end

    private def adapter_tile(name : String, weight : View, input : Rows, output : Rows, gate : View,
                             access : ML::Metal::BufferAccess) : Nil
      set_simd_pipeline(name, QUANT_MM, 256)
      weight.bind(@encoder, 0)
      input.storage.bind(@encoder, 1)
      output.storage.bind(@encoder, 2, access)
      gate.bind(@encoder, 3)
      @encoder.set_value(input.count.to_u32, 4)
      @encoder.dispatch_threadgroups({output.width // 64, input.count // 64, 1}, {256, 1, 1})
    end

    private def adapter_weights(dn : String, up : String, x : Rows, down : Rows, gate : View, count : Int32 = 1) : Tuple(View, View)
      wdn, wup = @weights[dn], @weights[up]
      unless x.count == count && down.count == count && x.width == 3072 && x.stride == x.width && down.width == 256 &&
             down.stride == down.width && gate.size == 256 * 4 && gate.offset % 4 == 0 &&
             x.storage.offset % 16 == 0 && down.storage.offset % 16 == 0 &&
             x.storage.buffer != down.storage.buffer && gate.buffer != down.storage.buffer && gate.buffer != x.storage.buffer
        raise ArgumentError.new("Invalid Dory2 adapter views")
      end
      {wdn, wup}.each do |weight|
        unless weight.offset % 16 == 0 && weight.size == 3072 * 144 &&
               weight.buffer != down.storage.buffer && weight.buffer != x.storage.buffer
          raise ArgumentError.new("Invalid Dory2 adapter weights")
        end
      end
      {wdn, wup}
    end

    private def adapter_up(wup : View, down : Rows, x : Rows) : Nil
      set_simd_pipeline("dory2_adapter_up", GDP_MV, 64)
      wup.bind(@encoder, 0)
      down.storage.bind(@encoder, 1)
      x.storage.bind(@encoder, 2, ML::Metal::BufferAccess::ReadWrite)
      @encoder.dispatch_threadgroups({3072 // 8, 1, 1}, {64, 1, 1})
    end

    def ffn_up(name : String, input : Rows, output : Rows) : Nil
      unless input.count == output.count && input.width == 3072 && input.stride == input.width &&
             output.width == 12288 && output.stride == output.width && input.storage.buffer != output.storage.buffer
        raise ArgumentError.new("Invalid Dory2 FFN rows")
      end
      # A sidecar selects physical FFN up matrices for every visit. Strict
      # and verifier calls keep the decode reduction for every token.
      if (lut = @weights.lut8?(name))
        tensor = @weights.inspector.tensor(name)
        unless tensor.type.q4_k? && tensor.dims == [3072_i64, 12288_i64] &&
               lut.size == LUT8Bundle::MATRIX_BYTES && lut.offset % 8 == 0 &&
               input.storage.offset % 16 == 0 && output.storage.offset % 4 == 0 &&
               lut.buffer != input.storage.buffer && lut.buffer != output.storage.buffer
          raise ArgumentError.new("Invalid Dory2 LUT8 FFN views")
        end
        if !@strict_prefill && !@decode_rows && input.count >= 64
          set_simd_pipeline("dory2_lut8_mm_64x64_relu2", QUANT_MM, 256)
          lut.bind(@encoder, 0)
          input.storage.bind(@encoder, 1)
          output.storage.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
          @encoder.set_value(3072_u32, 3)
          @encoder.set_value(12288_u32, 4)
          @encoder.set_value(input.count.to_u32, 5)
          @encoder.set_value(output.stride.to_u32, 6)
          @encoder.dispatch_threadgroups({12288 // 64, (input.count + 63) // 64, 1}, {256, 1, 1})
        else
          set_simd_pipeline("dory2_lut8_up_relu2", LUT8_MV, 64)
          lut.bind(@encoder, 0)
          input.storage.bind(@encoder, 1)
          output.storage.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
          @encoder.dispatch_threadgroups({input.count, 12288 // 4, 1}, {64, 1, 1})
        end
        return
      end
      if !@strict_prefill && (input.count == 1 || input.count >= 64) && @weights.inspector.tensor(name).type.q4_k?
        project_rows(name, input.storage, output.storage, input.count, output.stride, relu2: true)
      else
        project(name, input, output)
        map("dory2_relu2", output)
      end
    end

    # On M2 Max a narrow grid underfills the GPU. Small tiles improve
    # occupancy on short prompts, while wide tiles amortize activation loads.
    private def tile_shape(count : Int32, rows : Int32)
      if count <= 8
        {16, 8}
      elsif count <= 16
        {16, 16}
      elsif count >= 96 || (count >= 49 && rows >= 3072) || rows >= 9216
        {64, 32}
      else
        {32, 32}
      end
    end

    private def set_simd_pipeline(name : String, source : String, threads : Int32) : Nil
      pipeline = ML::Metal::PipelineCache.get_or_compile(name, source)
      unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= threads
        raise "Unsupported SIMD layout for #{name}"
      end
      @encoder.set_pipeline(pipeline)
    end

    # SG8 takes two adjacent 32-channel groups per 64-channel packed
    # tile. Only the selected tall pipeline uses this physical grid.
    private def dispatch_projection(groups : Int32, count : Int32, tile_tokens : Int32) : Nil
      tall = tile_tokens == 128
      groups *= 2 if PP_SG8 && tall
      threads = tall ? TALL_THREADS : tile_tokens * 4
      @encoder.dispatch_threadgroups({groups, (count + tile_tokens - 1) // tile_tokens, 1}, {threads, 1, 1})
    end

    private def set_packed_projection(count : Int32, standard : String, tall : String) : Int32
      if count % 128 == 0
        tall = tall.sub("64x128", "32x128") + "_sg8" if PP_SG8
        tall += "_stage" if PP_STAGE
        tall += "_k8" if PP_K8
        # Cache the choice so a rejected optional pipeline is tried only
        # once. The standard pipeline still reports any compilation error.
        pipeline = ML::Metal::PipelineCache.get("#{tall}_selected") do
          candidate = begin
            ML::Metal::PipelineCache.get_or_compile(tall, QUANT_MM)
          rescue
            nil
          end
          if candidate && candidate.thread_execution_width == 32 && candidate.max_total_threads_per_threadgroup >= TALL_THREADS
            candidate
          else
            ML::Metal::PipelineCache.get_or_compile(standard, QUANT_MM)
          end
        end
        if pipeline.name == tall
          @encoder.set_pipeline(pipeline)
          return 128
        end
      end
      set_simd_pipeline(standard, QUANT_MM, 256)
      64
    end

    # Borrow the idle GDP workspace for one projection. A serial encoder
    # consumes every tile before another projection or the GDP core reuses it.
    # Each 64x64 tile holds 1024 bytes of metadata and 4096 byte codes.
    private PACK_THREADS       =  128 # Two workers per row of a 64-channel tile
    private Q4_PACK_MIN_TOKENS = 1024
    private GDP_Q4_GROUPS      = 14336 // 64 + 2 + 5 # alpha and beta round up separately

    private def tile_workspace(count : Int32, tiles : Int32, *live : View) : View?
      scratch = @tile_scratch
      return unless scratch && count % 64 == 0 && scratch.size >= tiles * 5120_i64
      return if scratch.offset % 16 != 0 || scratch.buffer.storage_mode != ML::StorageMode::Private
      return if live.any? { |view| view.buffer == scratch.buffer }
      scratch
    end

    private def pack_k(weight : View, width : Int32, rows : Int32, count : Int32, *live : View, q4 : Bool = false) : View?
      return unless count >= (q4 ? Q4_PACK_MIN_TOKENS : 768) && width % 256 == 0 && rows % 64 == 0
      scratch = tile_workspace(count, (width // 64) * (rows // 64), weight, *live)
      return unless scratch
      unless weight.offset % 16 == 0 && weight.size == (width // 256) * rows * (q4 ? 144_i64 : 210_i64)
        raise ArgumentError.new("Invalid Dory2 K tile source")
      end
      set_simd_pipeline(q4 ? "dory2_q4_k_pack" : "dory2_q6_k_pack", QUANT_MM, PACK_THREADS)
      weight.bind(@encoder, 0)
      scratch.bind(@encoder, 1, ML::Metal::BufferAccess::Write)
      @encoder.set_value(width.to_u32, 2)
      @encoder.dispatch_threadgroups({rows // 64, width // 64, 1}, {PACK_THREADS, 1, 1})
      scratch
    end

    # The serial encoder consumes all 32 sets of masks before GDP scratch
    # can be reused. Leave unrelated or overlapping views on the dense path.
    private def sparse_down?(name : String, input : View, output : View, gate : View? = nil, *, q4 : Bool = false, add : Bool = false) : Bool
      return false if q4 && !gate
      return false if add && (q4 || !gate.nil?)
      packed = @weights.sparse_down?(name)
      scratch = @tile_scratch
      # Q4_K also reuses four input sums per lane and wave across all rows.
      bytes = 32 * 16 + (q4 ? 32 * 12 * 16 : 0)
      return false unless packed && scratch && scratch.size >= bytes && scratch.offset % 16 == 0 &&
                          scratch.buffer.storage_mode == ML::StorageMode::Private
      return false if {input, output, packed, @weights[name]}.any? { |v| v.buffer == scratch.buffer }
      return false if gate && gate.buffer == scratch.buffer
      return false if output.buffer == input.buffer || output.buffer == packed.buffer
      source = q4 ? Weights::SPARSE_Q4_DOWN : Weights::SPARSE_DOWN
      set_simd_pipeline(q4 ? "dory2_sparse_q4_down_mask" : "dory2_sparse_down_mask", source, 32)
      input.bind(@encoder, 0)
      scratch.bind(@encoder, 1, ML::Metal::BufferAccess::Write)
      @encoder.dispatch_threadgroups({32, 1, 1}, {32, 1, 1})
      kernel = gate ? "dory2_sparse_down_residual" : (add ? "dory2_sparse_down_add" : "dory2_sparse_down")
      kernel = "dory2_sparse_q4_down_residual" if q4
      threads = Weights.sparse_threads(q4)
      set_simd_pipeline(kernel, source, threads)
      packed.bind(@encoder, 0)
      input.bind(@encoder, 1)
      output.bind(@encoder, 2, (gate || add) ? ML::Metal::BufferAccess::ReadWrite : ML::Metal::BufferAccess::Write)
      scratch.bind(@encoder, 3)
      gate.try &.bind(@encoder, 4)
      @encoder.dispatch_threadgroups({3072 // 32, 1, 1}, {threads, 1, 1})
      true
    end

    private def project_rows(name : String, input : View, output : View, count : Int32, stride : Int32, *,
                             relu2 : Bool = false, draft : Bool = false) : Nil
      tensor = @weights.inspector.tensor(name)
      quant = tensor.type.q4_k? || tensor.type.q6_k?
      unless (tensor.type.bf16? || quant) && tensor.dims.size == 2 &&
             tensor.dims[0] * count * 4 == input.size && tensor.dims[1] <= stride &&
             (tensor.dims[1] + (count - 1).to_i64 * stride) * 4 == output.size
        raise ArgumentError.new("Dory2 projection shape mismatch for #{name}")
      end
      width, rows = tensor.dims[0].to_i32, tensor.dims[1].to_i32
      weight = @weights[name]
      unless width % (quant ? 256 : 128) == 0 && rows % 4 == 0 && weight.offset % 16 == 0 &&
             input.offset % 16 == 0 && output.offset % 4 == 0 && weight.size == tensor.data_bytes
        raise ArgumentError.new("Unaligned Dory2 projection #{name}")
      end
      if draft
        unless !@strict_prefill && !@decode_rows && name == "output.weight" && tensor.type.q6_k? &&
               count == 1 && width == 3072 && rows == 131072
          raise ArgumentError.new("Invalid Dory2 draft projection")
        end
        rows = DRAFT_VOCAB
      end
      {% if flag?(:dory2_q6_head) || flag?(:dory2_q6_head4) %}
        # A truncated draft and the strict oracle keep their own pipelines.
        if !draft && !@strict_prefill && count == 1 && name == "output.weight" && tensor.type.q6_k? &&
           width == 3072 && rows == 131072 && stride == rows
          set_simd_pipeline("dory2_q6_head", HEAD_MV, 64)
          weight.bind(@encoder, 0)
          input.bind(@encoder, 1)
          output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
          @encoder.set_value(width.to_u32, 3)
          @encoder.set_value(rows.to_u32, 4)
          @encoder.set_value(count.to_u32, 5)
          @encoder.dispatch_threadgroups({rows // (2 * DecodeUnpack::HEAD_ROWS), 1, 1}, {64, 1, 1})
          return
        end
      {% end %}
      # A verifier must predict the same IDs as consecutive decode steps.
      # Keep each row's GEMV reduction even when several rows share a launch.
      mm = !@strict_prefill && !@decode_rows && count > 1 && (quant || rows >= 1024 || count >= 96)
      c, t = tile_shape(count, rows)
      if quant
        if mm
          t = 64 if c == 64 && count >= 64
          if relu2
            raise ArgumentError.new("Unsupported Dory2 ReLU squared tile") unless c == 64 && t == 64 && tensor.type.q4_k?
            if width == 3072 && rows == 12288 && stride == rows &&
               (tiles = pack_k(weight, width, rows, count, input, output, q4: true))
              weight = tiles
              t = set_packed_projection(count, "dory2_q4_k_mm_64x64_relu2_tiled", "dory2_q4_k_mm_64x128_relu2_tiled")
            else
              set_simd_pipeline("dory2_q4_k_mm_64x64_relu2", QUANT_MM, t * 4)
            end
          elsif tensor.type.q4_k? && count % 128 == 0 && stride % 8 == 0 && output.offset % 32 == 0 &&
                ((width == 12288 && rows == 3072) || (width == 3072 && rows.in?(1024, 3072))) &&
                (tiles = pack_k(weight, width, rows, count, input, output, q4: true))
            # Full tiles store aligned rows directly, including K/V views in a wider attention buffer.
            weight = tiles
            t = if width == 12288
                  set_packed_projection(count, "dory2_q4_k_mm_64x64_down_tiled", "dory2_q4_k_mm_64x128_down_tiled")
                else
                  set_packed_projection(count, "dory2_q4_k_mm_64x64_tiled", "dory2_q4_k_mm_64x128_tiled")
                end
          elsif c == 64 && t == 64 && width == 12288 && rows == 3072 && tensor.type.q4_k?
            set_simd_pipeline("dory2_q4_k_mm_64x64_down", QUANT_MM, t * 4)
          elsif tensor.type.q6_k? && width == 12288 && rows == 3072 &&
                (tiles = pack_k(weight, width, rows, count, input, output))
            weight = tiles
            if stride == rows && output.offset % 32 == 0
              t = set_packed_projection(count, "dory2_q6_k_mm_64x64_tiled", "dory2_q6_k_mm_64x128_tiled")
            else
              set_simd_pipeline("dory2_q6_k_mm_64x64_tiled", QUANT_MM, 256)
            end
          else
            dtype = tensor.type.q4_k? ? "q4_k" : "q6_k"
            set_simd_pipeline("dory2_#{dtype}_mm_#{c}x#{t}", QUANT_MM, t * 4)
          end
        else
          # The shared kernels use out_dim as the output pitch and a row
          # ceiling. Dispatch exactly the physical rows, all full groups.
          # This also supports disjoint columns of GDP and attention scratch.
          q4 = tensor.type.q4_k?
          fixed_up = q4 && relu2 && count == 1 && width == 3072 && rows == 12288 && stride == 12288
          threads = fixed_up ? UP_DECODE_THREADS : 64
          if q4 && !@strict_prefill
            {% if flag?(:dory2_wave_up) || flag?(:dory2_zip_up) || flag?(:dory2_short_up) || flag?(:dory2_direct_up) %}
              weight = @weights.ffn_up_decode_weight(name) if fixed_up
            {% end %}
            set_simd_pipeline(relu2 ? "dory2_mv_q4_k_relu2" : "dory2_mv_q4_k_decode",
              GDP_MV, threads)
          elsif q4
            set_simd_pipeline("simd_mv_q4k_f32", Q4_MV, 64)
          elsif !@strict_prefill && count == 1 && width == 12288 && rows == 3072 &&
                stride == rows && sparse_down?(name, input, output)
            return
          elsif !@strict_prefill && ((DecodeUnpack::Q6 && count == 1) || (width == 12288 && rows == 3072) ||
                (count == 1 && width == 3072 && rows == 131072))
            set_simd_pipeline(DecodeUnpack::Q6_MV, Q6_DECODE_MV, 64)
          elsif DecodeUnpack::PACKED_Q6 && !@strict_prefill && count == 1
            # Cache entries are keyed by name. Keep the strict projection separate.
            set_simd_pipeline("dory2_mv_q6_k_plain", Q6_DECODE_MV, 64)
          else
            set_simd_pipeline("simd_mv_q6k_f32", Q6_MV, 64)
          end
          weight.bind(@encoder, 0)
          input.bind(@encoder, 1)
          output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
          @encoder.set_value(width.to_u32, 3)
          @encoder.set_value(stride.to_u32, 4)
          @encoder.set_value(count.to_u32, 5)
          if q4 && !@strict_prefill
            # Only the fixed single-token FFN up path consumes this tile.
            per_simd = fixed_up ? DecodeUnpack::UP_ROWS : 2
            groups = rows // (per_simd * (threads // 32))
            @encoder.dispatch_threadgroups({count, groups, 1}, {threads, 1, 1})
          else
            @encoder.dispatch_threadgroups({rows // (q4 ? 4 : 2), count, 1}, {64, 1, 1})
          end
          return
        end
      elsif mm
        set_simd_pipeline("dory2_mm_#{c}x#{t}", MATRIX, t * 4)
      else
        kernel_name = count == 1 ? "dory2_bf16_gemv" : "dory2_bf16_prefill"
        @encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(kernel_name, BF16))
      end
      weight.bind(@encoder, 0)
      input.bind(@encoder, 1)
      output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
      @encoder.set_value(width.to_u32, 3)
      @encoder.set_value(rows.to_u32, 4)
      if count > 1
        @encoder.set_value(count.to_u32, 5)
        @encoder.set_value(stride.to_u32, 6)
      end
      if mm
        dispatch_projection((rows + c - 1) // c, count, t)
      elsif count == 1
        @encoder.dispatch_threadgroups({rows // 4, count, 1}, {64, 1, 1})
      else
        @encoder.dispatch_threadgroups({rows // 2, (count + 7) // 8, 1}, {64, 1, 1})
      end
    end

    # Only V can be promoted to Q6_K. Each logical pair of SIMD groups owns
    # six Q6_K rows or four Q4_K rows at the default row count.
    def gdp_projections(prefix : String, input : Rows, mixed : Rows, z : Rows, alpha : Rows, beta : Rows) : Nil
      quant = @weights.inspector.quantized?
      # A verifier can finish the last single-token draft prefix on the
      # same encoder as the multirow target. Keep its projections grouped.
      small_decode = @decode_rows && quant && input.count.in?(1..8)
      if @strict_prefill || (@decode_rows && !small_decode) || (input.count == 1 && !quant)
        project(prefix + "attn_v.weight", input, mixed.slice(0, 9216))
        project(prefix + "attn_k.weight", input, mixed.slice(9216, 1536))
        project(prefix + "attn_q.weight", input, mixed.slice(10752, 512))
        project(prefix + "attn_gate.weight", input, z)
        project(prefix + "ssm_alpha.weight", input, alpha)
        project(prefix + "ssm_beta.weight", input, beta)
        return
      end
      n = input.count
      {input, mixed, z, alpha, beta}.each_with_index do |matrix, i|
        width = {3072, 11264, 3072, 96, 288}[i]
        unless matrix.width == width && matrix.stride == width && matrix.count == n && matrix.storage.offset % 16 == 0
          raise ArgumentError.new("Invalid Dory2 GDP projection rows")
        end
      end
      c, t = tile_shape(n, 14336)
      v_name = prefix + "attn_v.weight"
      v_q6 = quant && @weights.inspector.tensor(v_name).type.q6_k?
      decode_threads = v_q6 ? GDP_MIXED_THREADS : GDP_DECODE_THREADS
      if v_q6 && n >= 768
        tiles = pack_k(@weights[v_name], 3072, 9216, n,
          input.storage, mixed.storage, z.storage, alpha.storage, beta.storage)
      elsif quant && n >= Q4_PACK_MIN_TOKENS
        # Only homogeneous groups benefit from packing all six matrices.
        group_tiles = tile_workspace(n, GDP_Q4_GROUPS * (3072 // 64),
          input.storage, mixed.storage, z.storage, alpha.storage, beta.storage)
      end
      if n == 1 || small_decode
        decode_name = v_q6 ? @weights.gdp_q6_decode_kernel(v_name) : "dory2_gdp_q4_k_decode"
        set_simd_pipeline(decode_name, GDP_MV, decode_threads)
      elsif group_tiles
        t = 64
        set_simd_pipeline("dory2_gdp_q4_k_pack", QUANT_MM, PACK_THREADS)
      elsif tiles
        t = set_packed_projection(n, "dory2_gdp_q6_k_mm_64x64_tiled", "dory2_gdp_q6_k_mm_64x128_tiled")
      elsif quant
        t = 64 if c == 64 && n >= 64
        dtype = v_q6 ? "q6_k" : "q4_k"
        set_simd_pipeline("dory2_gdp_#{dtype}_mm_#{c}x#{t}", QUANT_MM, t * 4)
      else
        set_simd_pipeline("dory2_gdp_mm_#{c}x#{t}", MATRIX, t * 4)
      end
      Weights::GDP_INPUTS.each_with_index do |key, i|
        name = prefix + key + ".weight"
        w = @weights[name]
        tensor = @weights.inspector.tensor(name)
        valid_type = quant ? tensor.type.q4_k? || (i == 0 && tensor.type.q6_k?) : tensor.type.bf16?
        unless valid_type && tensor.dims.size == 2 && tensor.dims[0] == 3072 &&
               tensor.dims[1] == {9216, 1536, 512, 3072, 96, 288}[i] &&
               w.offset % 16 == 0 && w.size == tensor.data_bytes
          raise ArgumentError.new("Invalid Dory2 GDP projection weights")
        end
        {% if flag?(:dory2_gdp_compact) || flag?(:dory2_gdp_slim) || flag?(:dory2_gdp_plane) || flag?(:dory2_wave_gdp) || flag?(:dory2_zip_gdp) || flag?(:dory2_short_gdp) || flag?(:dory2_direct_gdp) %}
          w = @weights.gdp_decode_weight(name) if n == 1 || small_decode
        {% end %}
        (i == 0 && tiles ? tiles : w).bind(@encoder, i)
      end
      if group_tiles
        group_tiles.bind(@encoder, 6, ML::Metal::BufferAccess::Write)
        @encoder.dispatch_threadgroups({GDP_Q4_GROUPS, 3072 // 64, 1}, {PACK_THREADS, 1, 1})
        t = set_packed_projection(n, "dory2_gdp_q4_k_mm_64x64_tiled", "dory2_gdp_q4_k_mm_64x128_tiled")
        group_tiles.bind(@encoder, 0)
      end
      input.storage.bind(@encoder, 6)
      {mixed, z, alpha, beta}.each_with_index do |matrix, i|
        matrix.storage.bind(@encoder, 7 + i, ML::Metal::BufferAccess::Write)
      end
      if n == 1 || small_decode
        # Count logical two-SIMD tiles before converting to threadgroups.
        # Only V can have a six-row Q6_K tile.
        q4_tile = 2 * DecodeUnpack::GDP_ROWS
        pairs = (v_q6 ? 9216 // 6 : 9216 // q4_tile) + (1536 + 512 + 3072 + 96 + 288) // q4_tile
        groups = pairs * 64 // decode_threads
        @encoder.dispatch_threadgroups({n, groups, 1}, {decode_threads, 1, 1})
      else
        @encoder.set_value(n.to_u32, 11)
        groups = 14336 // c + (96 + c - 1) // c + (288 + c - 1) // c
        dispatch_projection(groups, n, t)
      end
    end

    def linear(name : String, input : View | Rows, output : View | Rows) : Nil
      project("#{name}.weight", input, output)
      map(output.is_a?(Rows) ? "dory2_add_bias" : "dory2_add", output, @weights["#{name}.bias"])
    end

    # Sixteen parts, each containing 32 float4 numerators and one float4 of
    # FP32 softmax statistics. The caller supplies independent scratch.
    ATTENTION_PARTIAL_FLOATS = 24 * 16 * 33 * 4
    ATTENTION_SPLIT_MIN_POS  = 128
    # Eight heads of 128 FP16 values each for K and V.
    KV_BYTES_PER_TOKEN = 2 * 8 * 128 * 2

    # Long flash attention reuses a single query tile across 16 key spans.
    # The strict serial kernel has its own per-dispatch pair budget.
    FLASH_PARTIAL_ROWS = 32
    private SERIAL_PAIRS       = 1 * 1024 * 1024

    # Split each of the 16 parts into independent 256-key blocks only
    # when a single query supplies enough parallel work for grouped decode.
    def self.gqa_block_planes(keys : Int32) : Int32
      keys >= 16384 ? (keys + 4095) // 4096 : 0
    end

    # The same workspace holds either a flash tile or one GQA decode.
    # Plane zero receives the fold. Each remaining plane holds one block
    # from every partition and query head, at most 64 planes at 256K.
    def self.attention_scratch_rows(context : Int32, rows : Int32) : Int32
      Math.max(Math.min(rows, FLASH_PARTIAL_ROWS), 1 + gqa_block_planes(context))
    end

    private def set_attention_pipeline(name : String, source : String = SOURCE) : Nil
      pipeline = ML::Metal::PipelineCache.get_or_compile(name, source)
      unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 32
        raise "Unsupported SIMD layout for #{name}"
      end
      @encoder.set_pipeline(pipeline)
    end

    private def serial_attention(q : Rows, cache : View, pos : Int32, output : Rows, count : Int32) : Nil
      short = !@strict_prefill && (q.count == 1 || @decode_rows) && @weights.inspector.quantized?
      set_attention_pipeline(short ? "dory2_attention_short" : "dory2_attention")
      cache.bind(@encoder, 1)
      limit = pos + count <= 4096 ? count : SERIAL_PAIRS // (pos + count)
      first = 0
      while first < count
        rows = Math.min(limit, count - first)
        q[first].bind(@encoder, 0)
        output[first].bind(@encoder, 2, ML::Metal::BufferAccess::Write)
        @encoder.set_value((pos + first).to_u32, 3)
        @encoder.dispatch_threadgroups({24, rows, 1}, {32, 1, 1})
        first += rows
      end
    end

    private def validate_attention(q : Rows, k : Rows, v : Rows, cache : View, pos : Int32, output : Rows) : Nil
      n = q.count
      unless k.count == n && v.count == n && output.count == n &&
             q.width == 3072 && k.width == 1024 && v.width == 1024 &&
             q.stride == 11264 && k.stride == 11264 && v.stride == 11264 &&
             output.width == 3072 && output.stride == 3072 &&
             q.storage.offset % 16 == 0 && output.storage.offset % 16 == 0 && cache.offset % 8 == 0
        raise ArgumentError.new("Invalid Dory2 attention views")
      end
      capacity = Math.min(cache.size // KV_BYTES_PER_TOKEN, Config::CONTEXT_4B)
      raise ArgumentError.new("KV position out of bounds") unless 0 <= pos <= capacity - n
    end

    private def fold_attention(blocks : View, partials : View, pos : Int32) : Nil
      set_attention_pipeline("dory2_attention_gqa_fold")
      blocks.bind(@encoder, 0)
      partials.bind(@encoder, 1, ML::Metal::BufferAccess::Write)
      @encoder.set_value(pos.to_u32, 2)
      @encoder.dispatch_threadgroups({24, 16, 1}, {32, 1, 1})
    end

    private def merge_attention(partials : View, output : View, count : Int32) : Nil
      set_attention_pipeline("dory2_attention_merge")
      partials.bind(@encoder, 0)
      output.bind(@encoder, 1, ML::Metal::BufferAccess::Write)
      @encoder.dispatch_threadgroups({24 * count, 1, 1}, {32, 1, 1})
    end

    def attention(q : Rows, k : Rows, v : Rows, cache : View, pos : Int32, output : Rows, scratch : View) : Nil
      validate_attention(q, k, v, cache, pos, output)
      n = q.count
      # Verification can straddle the switch from serial to split attention.
      # Use exactly the same reduction as a single append at each position.
      split_decode = !@strict_prefill && (n == 1 || @decode_rows || (n < 32 && pos >= 4096))
      serial = split_decode ? (ATTENTION_SPLIT_MIN_POS - pos).clamp(0, n) : n
      split = n - serial
      flash_split = !@strict_prefill && split == 0 && n >= 32 && pos >= 4096
      planes = n == 1 && split == 1 ? Ops.gqa_block_planes(pos + 1) : 0
      work_rows = flash_split ? FLASH_PARTIAL_ROWS : split + planes
      if work_rows > 0
        live = {q.storage, k.storage, v.storage, cache, output.storage}
        unless scratch.offset % 16 == 0 && scratch.size >= ATTENTION_PARTIAL_FLOATS * work_rows * 4 &&
               live.none? { |view| view.buffer.same?(scratch.buffer) }
          raise ArgumentError.new("Invalid Dory2 attention partial scratch")
        end
      end
      kernel("dory2_kv_append", k.storage, v.storage, cache)
      @encoder.set_value(pos.to_u32, 3)
      @encoder.dispatch_1d(1024 * n)
      if split > 0
        serial_attention(q, cache, pos, output, serial) if serial > 0
        partials = scratch.slice(0, ATTENTION_PARTIAL_FLOATS * split)
        if planes > 0
          blocks = scratch.slice(ATTENTION_PARTIAL_FLOATS, ATTENTION_PARTIAL_FLOATS * planes)
          set_attention_pipeline("dory2_attention_gqa_split")
          q[0].bind(@encoder, 0)
          cache.bind(@encoder, 1)
          blocks.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
          @encoder.set_value(pos.to_u32, 3)
          @encoder.dispatch_threadgroups({8, 16, planes}, {32, 1, 1})
          fold_attention(blocks, partials, pos)
        else
          set_attention_pipeline("dory2_attention_split")
          q[serial].bind(@encoder, 0)
          cache.bind(@encoder, 1)
          partials.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
          @encoder.set_value((pos + serial).to_u32, 3)
          @encoder.dispatch_threadgroups({24, 16, split}, {32, 1, 1})
        end
        merge_attention(partials, output[serial], split)
      elsif !@strict_prefill && n >= 32
        # Sharing a tile requires twelve SIMD groups. Smaller pipelines
        # retain the four-group path with the same key boundaries.
        grouped = flash_split && pos >= 32768
        pipeline = if grouped
                     ML::Metal::PipelineCache.get_or_compile("dory2_attention_prefill_gqa", FLASH_GQA)
                   else
                     ML::Metal::PipelineCache.get_or_compile("dory2_attention_prefill", FLASH)
                   end
        if grouped && (pipeline.thread_execution_width != 32 || pipeline.max_total_threads_per_threadgroup < 384)
          grouped = false
          pipeline = ML::Metal::PipelineCache.get_or_compile("dory2_attention_prefill", FLASH)
        end
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 128
          raise "Unsupported SIMD layout for dory2_attention_prefill"
        end
        # At long positions, divide the key axis across 16 groups and
        # reuse a single tile of scratch after each serial merge.
        first = 0
        while first < n
          rows = flash_split ? Math.min(FLASH_PARTIAL_ROWS, n - first) : n
          @encoder.set_pipeline(pipeline)
          q[first].bind(@encoder, 0)
          cache.bind(@encoder, 1)
          (flash_split ? scratch : output[first]).bind(@encoder, 2, ML::Metal::BufferAccess::Write)
          @encoder.set_value((pos + first).to_u32, 3)
          @encoder.set_value(rows.to_u32, 4)
          @encoder.dispatch_threadgroups({grouped ? 8 : 24, (rows + 31) // 32, flash_split ? 16 : 1},
            {grouped ? 384 : 128, 1, 1})
          if flash_split
            set_attention_pipeline("dory2_attention_merge")
            scratch.bind(@encoder, 0)
            output[first].bind(@encoder, 1, ML::Metal::BufferAccess::Write)
            @encoder.dispatch_threadgroups({24 * rows, 1, 1}, {32, 1, 1})
          end
          first += rows
        end
      else
        serial_attention(q, cache, pos, output, n)
      end
    end
  end
end

{% if flag?(:dory2_rms_adapter) || flag?(:dory2_residual_norm) %}
  require "./adapter_fusion"
{% end %}

{% if flag?(:dory2_producer_residual) %}
  require "./producer_residual"
{% end %}
{% if flag?(:dory2_producer_sparse) %}
  require "./producer_sparse"
{% end %}
