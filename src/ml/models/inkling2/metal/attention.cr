require "../weights"
require "./scratch"

{% if flag?(:darwin) && !flag?(:cpu_only) %}
  require "./linear"
  require "../../../formats/gguf/dequant"
  require "../../../metal/device"
  require "../../../metal/dispatch"
  require "../../../core/buffer"
  require "./cold_p4_cache"
{% end %}

module ML::GGUF
  {% if flag?(:darwin) && !flag?(:cpu_only) %}
    # Batched causal channelwise convolution for K/V preparation and the
    # post-Wo/FFN convolutions. History contains the raw convolution inputs,
    # matching Inkling2Convolution's per-channel state.
    class Inkling2ResidentConvolution
      SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_resident_attention.metal") }}

      private Q8_PROJECTION_CONV_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/shared/gemm_q56k.metal") }} + "\n" +
                                   {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_resident_post_conv.metal") }}

      @history : ML::MetalBuffer? = nil
      @last_end_position : Int32? = nil
      @last_encoded_start_position : Int32? = nil
      @last_encoded_end_position : Int32? = nil
      @speculation_start_position : Int32? = nil
      @history_slots : Int32
      @closed = false

      getter channels : Int32
      getter taps : Int32
      getter rollback_rows : Int32

      def initialize(@channels : Int32, @taps : Int32, *, @rollback_rows : Int32 = 0)
        raise ArgumentError.new("Inkling 2 resident convolution width must be positive") unless @channels > 0
        raise ArgumentError.new("Inkling 2 resident convolution needs at least one tap") unless @taps > 0
        raise ArgumentError.new("Inkling 2 resident convolution rollback rows must be non-negative") if @rollback_rows < 0
        history_slots = @taps > 1 ? (@taps - 1).to_i64 + @rollback_rows : 0_i64
        raise ArgumentError.new("Inkling 2 resident convolution history slots exceed Int32") if history_slots > Int32::MAX
        @history_slots = history_slots.to_i32
      end

      # Encode a row-major [rows, channels] causal convolution. Static taps
      # are channel-major and oldest-to-current. Dynamic taps are
      # [rows, head, tap], with tap zero multiplying the current input.
      def encode(
        encoder : ML::Metal::ComputeEncoder,
        scratch : Inkling2ResidentScratch,
        start : Int32,
        rows : Int32,
        input : Inkling2View,
        taps_weights : Inkling2View,
        dynamic : Inkling2View? = nil,
        *,
        dynamic_heads : Int32 = 0,
      ) : Inkling2View
        total = validate_encode!(start, rows, input, taps_weights, dynamic, dynamic_heads)
        dynamic_view = dynamic || input
        output = scratch.take(total)
        history_slots = @history_slots
        history_count = checked_elements(history_slots, @channels, "convolution history dispatch")
        history_buffer = history_for_encode || input.buffer

        encoder.set_pipeline(pipeline("inkling2_resident_convolution"))
        encoder.set_buffer(input.buffer, 0, offset: input.offset)
        encoder.set_buffer(taps_weights.buffer, 1, offset: taps_weights.offset)
        encoder.set_buffer(dynamic_view.buffer, 2, offset: dynamic_view.offset)
        encoder.set_buffer(history_buffer, 3)
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(@channels.to_u32, 5)
        encoder.set_value(@taps.to_u32, 6)
        encoder.set_value(rows.to_u32, 7)
        encoder.set_value(start.to_u32, 8)
        encoder.set_value(dynamic_heads.to_u32, 9)
        encoder.set_value(history_slots.to_u32, 10)
        encoder.dispatch_1d(total)

        if history_slots > 0
          encoder.set_pipeline(pipeline("inkling2_resident_convolution_commit"))
          encoder.set_buffer(input.buffer, 0, offset: input.offset)
          encoder.set_buffer(history_buffer, 1, ML::Metal::BufferAccess::Write)
          encoder.set_value(@channels.to_u32, 2)
          encoder.set_value(rows.to_u32, 3)
          encoder.set_value(start.to_u32, 4)
          encoder.set_value(history_slots.to_u32, 5)
          encoder.dispatch_1d(history_count)
        end

        record_encoded_tile(start, rows)
        output
      end

      # The output may alias either input at the same row offset. The
      # history ring always receives the raw convolution input.
      def encode_residual(
        encoder : ML::Metal::ComputeEncoder,
        start : Int32,
        input : Inkling2View,
        taps_weights : Inkling2View,
        output : Inkling2View,
        residual : Inkling2View? = nil,
        *, rows : Int32 = 1,
      ) : Nil
        raise ArgumentError.new("Inkling 2 fused residual convolution needs one or two rows") unless rows.in?(1..2)
        total = validate_encode!(start, rows, input, taps_weights, nil, 0)
        validate_view!(output, total, "convolution output")
        validate_view!(residual, total, "convolution residual") if residual

        history = history_for_encode || input.buffer
        addend = residual || input
        params = LibInkling2Attention::ScalarConvolutionResidualParams.new(
          channels: @channels.to_u32, taps: @taps.to_u32, start: start.to_u32,
          history_slots: @history_slots.to_u32, add_residual: residual ? 1_u32 : 0_u32)
        name = rows == 1 ? "inkling2_resident_scalar_convolution_residual" : "inkling2_resident_pair_convolution_residual"
        encoder.set_pipeline(pipeline(name))
        encoder.set_buffer(input.buffer, 0, offset: input.offset)
        encoder.set_buffer(taps_weights.buffer, 1, offset: taps_weights.offset)
        encoder.set_buffer(history, 2, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_buffer(addend.buffer, 3, offset: addend.offset)
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_bytes(pointerof(params).as(Void*), sizeof(LibInkling2Attention::ScalarConvolutionResidualParams), 5)
        encoder.dispatch_1d(@channels, scalar_residual_threads)
        record_encoded_tile(start, rows)
      end

      # Override for same-binary geometry measurements.
      private def scalar_residual_threads : Int32
        128
      end

      # Each thread owns one channel of one history ring. It reads the old
      # taps before replacing the current slot with the raw projection.
      def encode_kv_pair(
        encoder : ML::Metal::ComputeEncoder,
        scratch : Inkling2ResidentScratch,
        start : Int32,
        value_convolution : Inkling2ResidentConvolution,
        inputs : {Inkling2View, Inkling2View},
        weights : {Inkling2View, Inkling2View},
        dynamic : {Inkling2View?, Inkling2View?},
        dynamic_heads : Int32,
        *, rows : Int32 = 1,
      ) : {Inkling2View, Inkling2View}
        unless rows.in?(1..2) && !same?(value_convolution) && @taps > 1 && @taps == value_convolution.taps &&
               @channels == value_convolution.channels && @rollback_rows == value_convolution.rollback_rows
          raise ArgumentError.new("Inkling 2 resident paired K/V convolution needs two matching history rings")
        end

        key_heads = dynamic[0] ? dynamic_heads : 0
        value_heads = dynamic[1] ? dynamic_heads : 0
        total = validate_encode!(start, rows, inputs[0], weights[0], dynamic[0], key_heads)
        value_convolution.validate_encode!(start, rows, inputs[1], weights[1], dynamic[1], value_heads)

        histories = {history_for_encode.not_nil!, value_convolution.history_for_encode.not_nil!}
        outputs = {scratch.take(total), scratch.take(total)}
        params = LibInkling2Attention::ScalarConvolutionPairParams.new(
          channels: @channels.to_u32, taps: @taps.to_u32, start: start.to_u32,
          history_slots: @history_slots.to_u32, key_dynamic_heads: key_heads.to_u32,
          value_dynamic_heads: value_heads.to_u32)
        name = rows == 1 ? "inkling2_resident_scalar_kv_convolution" : "inkling2_resident_paired_kv_convolution"
        encoder.set_pipeline(pipeline(name))
        inputs.each_with_index do |input, side|
          base = side * 5
          taps_weights = weights[side]
          dynamic_view = dynamic[side] || input
          output = outputs[side]
          encoder.set_buffer(input.buffer, base, offset: input.offset)
          encoder.set_buffer(taps_weights.buffer, base + 1, offset: taps_weights.offset)
          encoder.set_buffer(dynamic_view.buffer, base + 2, offset: dynamic_view.offset)
          encoder.set_buffer(histories[side], base + 3, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_buffer(output.buffer, base + 4, ML::Metal::BufferAccess::Write, offset: output.offset)
        end
        encoder.set_bytes(pointerof(params).as(Void*), sizeof(LibInkling2Attention::ScalarConvolutionPairParams), 10)
        encoder.dispatch_threadgroups({(@channels - 1) // 128 + 1, 2, 1}, {128, 1, 1})
        record_encoded_tile(start, rows)
        value_convolution.record_encoded_tile(start, rows)
        outputs
      end

      # Fuse two or four Q8_0 verifier rows with the static causal convolution.
      # The ring stores raw projected inputs, before the convolution.
      def encode_q8_block(
        encoder : ML::Metal::ComputeEncoder,
        scratch : Inkling2ResidentScratch,
        start : Int32,
        rows : Int32,
        linear : Inkling2ResidentLinear,
        weight : QuantWeight,
        input : Inkling2View,
        taps_weights : Inkling2View,
      ) : Inkling2View?
        ensure_open!
        return unless (rows == 2 || rows == 4) && @history_slots > 0 && weight.out_dim == @channels &&
                      weight.type.q8_0? && Inkling2ResidentLinear.projection_supported?(weight)

        input_width = weight.in_dim
        validate_speculation_tile!(start, rows)
        validate_tile!(start, rows)
        validate_view!(input, checked_elements(rows, input_width, "projection input"), "projection input")
        validate_view!(taps_weights, checked_elements(@channels, @taps, "convolution taps"), "convolution weights")
        weights = linear.view(weight)
        output = scratch.take(checked_elements(rows, @channels, "convolution output"))
        history = history_for_encode.not_nil!
        paired_channels = rows == 4 && @channels.even?
        name = if paired_channels
                 "inkling2_resident_q8_post_conv_batch_nr2"
               elsif rows == 2
                 "inkling2_resident_q8_post_conv_pair"
               else
                 "inkling2_resident_q8_post_conv_batch"
               end
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, Q8_PROJECTION_CONV_SOURCE))
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset)
        encoder.set_buffer(input.buffer, 1, offset: input.offset)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_buffer(history, 3, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_buffer(taps_weights.buffer, 4, offset: taps_weights.offset)
        encoder.set_value(input_width.to_u32, 5)
        encoder.set_value(@channels.to_u32, 6)
        encoder.set_value(rows.to_u32, 7)
        encoder.set_value(start.to_u32, 8)
        encoder.set_value(@taps.to_u32, 9)
        encoder.set_value(@history_slots.to_u32, 10)
        channels_per_group = paired_channels ? 8 : 4
        encoder.dispatch_threadgroups({(@channels + channels_per_group - 1) // channels_per_group, 1, 1}, {128, 1, 1})
        record_encoded_tile(start, rows)
        output
      end

      protected def validate_encode!(
        start : Int32,
        rows : Int32,
        input : Inkling2View,
        taps_weights : Inkling2View,
        dynamic : Inkling2View?,
        dynamic_heads : Int32,
      ) : Int32
        ensure_open!
        validate_speculation_tile!(start, rows)
        validate_tile!(start, rows)
        total = checked_elements(rows, @channels, "convolution output")
        validate_view!(input, total, "convolution input")
        validate_view!(taps_weights, checked_elements(@channels, @taps, "convolution taps"), "convolution weights")
        if dynamic
          unless dynamic_heads > 0 && @channels % dynamic_heads == 0
            raise ArgumentError.new("Inkling 2 resident dynamic convolution heads must divide channel width")
          end
          validate_view!(dynamic, checked_elements(checked_elements(rows, dynamic_heads, "dynamic tap rows"), @taps, "dynamic taps"), "dynamic convolution taps")
        elsif dynamic_heads != 0
          raise ArgumentError.new("Inkling 2 resident dynamic head count requires dynamic taps")
        end
        total
      end

      protected def history_for_encode : ML::MetalBuffer?
        return nil if @history_slots == 0
        @history ||= begin
          elements = checked_elements(@history_slots, @channels, "convolution history")
          ML::MetalBuffer.new(elements.to_i64 * sizeof(Float32), ML::StorageMode::Shared)
        end
      end

      protected def record_encoded_tile(start : Int32, rows : Int32) : Nil
        @last_end_position = start + rows
        @last_encoded_start_position = start
        @last_encoded_end_position = start + rows
      end

      def append_prefix_buffers(buffers : Array(ML::MetalBuffer)) : Nil
        if history = @history
          buffers << history
        end
      end

      # Physical ring contents stay untouched. For a fresh visit, negative
      # history indices are masked in the convolution.
      def reset(end_position : Int32? = nil) : Nil
        @last_end_position = end_position
        @last_encoded_start_position = nil
        @last_encoded_end_position = nil
        @speculation_start_position = nil
      end

      # Rewind only the logical end. The enlarged history ring preserves the
      # prefix while the caller overwrites the speculative suffix.
      def rewind(end_position : Int32) : Nil
        ensure_open!
        raise ArgumentError.new("Inkling 2 resident convolution cannot rewind during active speculation") if @speculation_start_position
        last_end = @last_end_position || raise IndexError.new("Inkling 2 resident convolution history is empty")
        encoded_start = @last_encoded_start_position || raise IndexError.new("Inkling 2 resident convolution has no encoded tile")
        unless encoded_start <= end_position <= last_end
          raise ArgumentError.new("Inkling 2 resident convolution rewind must stay within its latest encoded tile")
        end
        encoded_end = @last_encoded_end_position || raise IndexError.new("Inkling 2 resident convolution has no encoded tile")
        if encoded_end.to_i64 - end_position > @rollback_rows
          raise ArgumentError.new("Inkling 2 resident convolution rewind exceeds #{@rollback_rows} reserved rows")
        end
        @last_end_position = end_position
      end

      # Open one bounded append span. It may be filled by several consecutive
      # scalar encodes; finish_speculation chooses the retained exclusive end.
      def begin_speculation(start : Int32) : Nil
        ensure_open!
        raise ArgumentError.new("Inkling 2 resident convolution speculation requires a positive rollback reserve") unless @rollback_rows > 0
        raise ArgumentError.new("Inkling 2 resident convolution speculation is already active") if @speculation_start_position
        frontier = @last_end_position || 0_i32
        unless start == frontier
          raise ArgumentError.new("Inkling 2 resident convolution speculation must begin at frontier #{frontier}")
        end
        @speculation_start_position = start
      end

      # Keep the prefix ending at end_position and make it the append frontier.
      def finish_speculation(end_position : Int32) : Nil
        ensure_open!
        span_start = @speculation_start_position || raise ArgumentError.new("Inkling 2 resident convolution speculation is not active")
        last_end = @last_end_position || span_start
        unless span_start <= end_position <= last_end
          raise ArgumentError.new("Inkling 2 resident convolution speculation finish must stay within its encoded span")
        end
        if last_end.to_i64 - span_start > @rollback_rows
          raise ArgumentError.new("Inkling 2 resident convolution speculation exceeds #{@rollback_rows} reserved rows")
        end
        @last_end_position = end_position
        @speculation_start_position = nil
      end

      def close : Nil
        return if @closed
        @closed = true
        @history.try(&.release)
        @history = nil
      end

      private def validate_tile!(start : Int32, rows : Int32) : Nil
        raise ArgumentError.new("Inkling 2 resident convolution rows must be positive") unless rows > 0
        raise ArgumentError.new("Inkling 2 resident convolution start must be non-negative") if start < 0
        raise ArgumentError.new("Inkling 2 resident convolution end exceeds Int32") if start.to_i64 + rows > Int32::MAX
        if start == 0
          @last_end_position = nil
          @last_encoded_start_position = nil
          @last_encoded_end_position = nil
        elsif @last_end_position != start
          raise ArgumentError.new("Inkling 2 resident convolution tiles must be contiguous from position zero")
        end
      end

      private def validate_speculation_tile!(start : Int32, rows : Int32) : Nil
        span_start = @speculation_start_position
        return unless span_start
        raise ArgumentError.new("Inkling 2 resident convolution rows must be positive") unless rows > 0
        frontier = @last_end_position || span_start
        unless start == frontier
          raise ArgumentError.new("Inkling 2 resident convolution speculative tiles must be contiguous from position #{frontier}")
        end
        end_position = start.to_i64 + rows
        span_end = span_start.to_i64 + @rollback_rows
        if end_position > span_end
          raise ArgumentError.new("Inkling 2 resident convolution speculation exceeds #{@rollback_rows} reserved rows")
        end
      end

      private def validate_view!(view : Inkling2View, elements : Int32, name : String) : Nil
        bytes = elements.to_i64 * sizeof(Float32)
        raise ArgumentError.new("Inkling 2 resident #{name} view exceeds its Metal buffer") if view.offset < 0 || view.offset + bytes > view.buffer.size
      end

      private def checked_elements(rows : Int32, width : Int32, name : String) : Int32
        product = rows.to_i64 * width
        raise ArgumentError.new("Inkling 2 resident #{name} exceeds Int32 elements") unless rows >= 0 && width >= 0 && product <= Int32::MAX
        product.to_i32
      end

      private def ensure_open! : Nil
        raise "Inkling 2 resident convolution is closed" if @closed
      end

      private def pipeline(name : String) : ML::Metal::ComputePipeline
        ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
      end
    end

    private lib LibInkling2Attention
      # Matches Inkling2ScalarConvolutionResidualParams in inkling2_resident_attention.metal.
      struct ScalarConvolutionResidualParams
        channels : UInt32
        taps : UInt32
        start : UInt32
        history_slots : UInt32
        add_residual : UInt32
      end

      # Matches Inkling2ScalarConvolutionPairParams in inkling2_resident_attention.metal.
      struct ScalarConvolutionPairParams
        channels : UInt32
        taps : UInt32
        start : UInt32
        history_slots : UInt32
        key_dynamic_heads : UInt32
        value_dynamic_heads : UInt32
      end

      # Matches Inkling2FlashParams in inkling2_prefill_flash.metal.
      struct FlashParams
        start : UInt32
        rows : UInt32
        query_heads : UInt32
        kv_heads : UInt32
        relative_extent : UInt32
        sliding_window : UInt32
        cache_capacity : UInt32
        relative_stride : UInt32
      end

      # Matches Inkling2PrefillOrderedParams in inkling2_prefill_ordered.metal.
      struct PrefillOrderedParams
        start : UInt32
        rows : UInt32
        query_heads : UInt32
        kv_heads : UInt32
        relative_extent : UInt32
        key_origin : UInt32
        packed_keys : UInt32
        score_stride : UInt32
        sliding_window : UInt32
        cache_capacity : UInt32
        source_start : UInt32
      end

      # Matches Inkling2PrepareQKVRParams in inkling2_resident_attention.metal.
      struct PrepareQKVRParams
        n_head : UInt32
        n_head_kv : UInt32
        head_dim : UInt32
        relative_dim : UInt32
        start : UInt32
        sliding : UInt32
        log_scale_floor : UInt32
        qk_clip : Float32
        rel_clip : Float32
        rms_eps : Float32
        log_scale_alpha : Float32
      end
    end

    # Encode-only per-visit Inkling 2 attention. It prepares Q/K/V and
    # relative queries, performs causal attention, then commits K/V for later
    # tiles. The caller owns submission, synchronization, and scratch lifetime.
    class Inkling2ResidentAttention
      SOURCE = Inkling2ResidentConvolution::SOURCE
      private ORDERED_PREFILL_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_prefill_ordered.metal") }}
      private FLASH_PREFILL_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_prefill_flash.metal") }}
      private MAX_GRID_ELEMENTS = 16_777_216_i32
      private INITIAL_CACHE_ROWS = 256_i32
      private SPLIT_KEY_THRESHOLD = 64_i32
      private SPLIT_KEY_PARTITIONS = 4_i32
      private SPLIT_SCORE_CACHE_LIMIT = 256_i32
      private SPLIT_PARALLEL_SCORE_LIMIT = 512_i32
      private FAST_SPLIT_PARALLEL_SCORE_LIMIT = 4096_i32
      private SPLIT_PARALLEL_THREADS = 128_i32
      private SPLIT_WIDE_QK_MIN_PARTITION = 128_i32
      private GLOBAL_SHARED_DECODE_MIN_KEYS = 32_768_i32
      private PREFILL_SCORE_LIMIT = 1024_i32
      private MAX_PREFILL_ATTENTION_ROWS = 512_i32
      private MAX_GLOBAL_BULK_ROWS = 256_i32
      # Full FP16 spans use shared K/V through the validated 64K context.
      private GLOBAL_BULK_PREFILL_KEYS = 16_384..65_536
      private GLOBAL_ORDERED_PANEL_ROWS = 32_i32
      private GLOBAL_ORDERED_KEY_LIMIT  = PREFILL_SCORE_LIMIT * MAX_PREFILL_ATTENTION_ROWS // GLOBAL_ORDERED_PANEL_ROWS
      private PREFILL_THREADS = 128_i32
      MAX_HEAD_DIM = 256_i32
      MIN_COLD_SUFFIX_ROWS = 5_i32
      MAX_COLD_SUFFIX_ROWS = 64_i32

      enum PrefillMode
        Regular
        Scores
        SharedKV
        Ordered
        Fast

        def self.from_env : self
          case ENV["INKLING2_PREFILL_ATTENTION"]?
          when nil, "regular" then Regular
          when "scores"       then Scores
          when "shared_kv"    then SharedKV
          when "ordered"      then Ordered
          else
            raise ArgumentError.new("INKLING2_PREFILL_ATTENTION must be regular, scores, shared_kv, or ordered")
          end
        end
      end

      enum KVStorage
        F32
        RoundedF32
        F16
      end

      getter sliding : Bool
      getter max_seq : Int32
      getter kv_width : Int32
      getter capacity : Int32
      getter rollback_rows : Int32

      @key_convolution : Inkling2ResidentConvolution
      @value_convolution : Inkling2ResidentConvolution
      @k_cache : ML::MetalBuffer? = nil
      @v_cache : ML::MetalBuffer? = nil
      @cache_capacity = 0_i32
      @physical_cache_capacity : Int32
      @kv_element_bytes : Int32
      @retired_caches = [] of ML::MetalBuffer
      @last_end_position : Int32? = nil
      @last_encoded_start_position : Int32? = nil
      @last_encoded_end_position : Int32? = nil
      @speculation_start_position : Int32? = nil
      @closed = false
      @probe_affine_cold_p4 = false
      @probe_global_partition_limit : Int32? = nil

      def initialize(@config : Inkling2Config, @sliding : Bool, @max_seq : Int32, *,
                     @rollback_rows : Int32 = 0, @prefill_mode : PrefillMode = PrefillMode::Regular,
                     @kv_storage : KVStorage = KVStorage::F32)
        raise ArgumentError.new("Inkling 2 resident max_seq must be positive") unless @max_seq > 0
        raise ArgumentError.new("Inkling 2 resident attention rollback rows must be non-negative") if @rollback_rows < 0
        if @kv_storage.f16? && @prefill_mode.ordered?
          raise ArgumentError.new("Inkling 2 ordered attention requires FP32 KV storage")
        end
        @kv_element_bytes = @kv_storage.f16? ? sizeof(UInt16) : sizeof(Float32)
        @kv_width = @config.n_head_kv * @config.head_dim
        @capacity = @sliding ? Math.min(@max_seq, @config.sliding_window) : @max_seq
        @physical_cache_capacity = if @sliding
                                     Math.min(@max_seq.to_i64, @capacity.to_i64 + @rollback_rows).to_i32
                                   else
                                     @capacity
                                   end
        @key_convolution = Inkling2ResidentConvolution.new(@kv_width, @config.conv_size, rollback_rows: @rollback_rows)
        @value_convolution = Inkling2ResidentConvolution.new(@kv_width, @config.conv_size, rollback_rows: @rollback_rows)
      end

      # Q, K, V, relative-Q, gate, and sink are row-major projection tiles.
      # The clipping, tap, and relative-bias arguments are resident F32 views.
      # The result is gated attended context [rows, n_head*head_dim], before Wo.
      def encode(
        encoder : ML::Metal::ComputeEncoder,
        scratch : Inkling2ResidentScratch,
        start : Int32,
        rows : Int32,
        q : Inkling2View,
        k : Inkling2View,
        v : Inkling2View,
        q_rel : Inkling2View,
        gate : Inkling2View,
        sink : Inkling2View,
        q_clip : Inkling2View,
        rel_clip : Inkling2View,
        relative_bias : Inkling2View,
        k_taps : Inkling2View,
        v_taps : Inkling2View,
        dynamic_k : Inkling2View? = nil,
        dynamic_v : Inkling2View? = nil,
        *,
        decode_block : Bool = false,
        cold_suffix : Bool = false,
        long_qbit_prefill : Bool = false,
      ) : Inkling2View
        ensure_open!
        if cache = @cold_p4
          supported_rows = rows == 1 || (cold_suffix && rows.in?(MIN_COLD_SUFFIX_ROWS..MAX_COLD_SUFFIX_ROWS))
          unless supported_rows && !decode_block && cache.prefix_end <= start && start.to_i64 + rows <= cache.limit
            raise ArgumentError.new("Cold P4 supports appends within its reserved continuation")
          end
        end
        validate_speculation_tile!(start, rows)
        validate_tile!(start, rows)

        n_head = @config.n_head
        n_head_kv = @config.n_head_kv
        head_dim = @config.head_dim
        rel_dim = @config.rel_dim
        q_width = n_head * head_dim
        rel_width = n_head * rel_dim
        relative_extent = @sliding ? @config.sliding_window : @config.rel_extent
        unless head_dim <= MAX_HEAD_DIM && rel_dim <= MAX_HEAD_DIM
          raise ArgumentError.new("Inkling 2 resident attention supports head and relative dimensions through 256")
        end

        validate_view!(q, checked_elements(rows, q_width, "Q tile"), "Q")
        validate_view!(k, checked_elements(rows, @kv_width, "K tile"), "K")
        validate_view!(v, checked_elements(rows, @kv_width, "V tile"), "V")
        validate_view!(q_rel, checked_elements(rows, rel_width, "relative Q tile"), "relative Q")
        validate_view!(gate, checked_elements(rows, q_width, "gate tile"), "gate")
        validate_view!(sink, checked_elements(rows, n_head, "sink tile"), "sink")
        validate_view!(q_clip, checked_elements(n_head, head_dim, "Q clip"), "Q clip")
        validate_view!(rel_clip, checked_elements(n_head, rel_dim, "relative clip"), "relative clip")
        validate_view!(relative_bias, checked_elements(relative_extent, rel_dim, "relative bias"), "relative bias")
        validate_view!(k_taps, checked_elements(@kv_width, @config.conv_size, "K convolution weights"), "K convolution weights")
        validate_view!(v_taps, checked_elements(@kv_width, @config.conv_size, "V convolution weights"), "V convolution weights")
        dynamic_k.try { |view| validate_view!(view, checked_elements(checked_elements(rows, n_head_kv, "dynamic K rows"), @config.conv_size, "dynamic K taps"), "dynamic K") }
        dynamic_v.try { |view| validate_view!(view, checked_elements(checked_elements(rows, n_head_kv, "dynamic V rows"), @config.conv_size, "dynamic V taps"), "dynamic V") }

        required_capacity = @sliding ? @capacity : start + rows
        discard_pending_cold_p4 if start == 0
        ensure_cache_capacity(encoder, required_capacity, start)

        paired_convolution = if decode_block
                               rows == 2
                             else
                               rows == 1 && scalar_kv_convolution_pair?
                             end
        key, value = if paired_convolution && @config.conv_size > 1
                       @key_convolution.encode_kv_pair(encoder, scratch, start, @value_convolution,
                         {k, v}, {k_taps, v_taps}, {dynamic_k, dynamic_v}, n_head_kv, rows: rows)
                     else
                       {@key_convolution.encode(encoder, scratch, start, rows, k, k_taps, dynamic_k, dynamic_heads: dynamic_k ? n_head_kv : 0),
                        @value_convolution.encode(encoder, scratch, start, rows, v, v_taps, dynamic_v, dynamic_heads: dynamic_v ? n_head_kv : 0)}
                     end

        # Convolution keeps the raw FP32 inputs in its history. Both local
        # attention reads and cache commits use the prepared representation.
        keys, values = if @kv_storage.f16?
                         bytes = rows.to_i64 * @kv_width * @kv_element_bytes
                         {scratch.take_bytes(bytes), scratch.take_bytes(bytes)}
                       else
                         {key, value}
                       end
        encode_prepare_qkvr(encoder, q, key, value, keys, values, q_rel, q_clip, rel_clip, start, rows)

        attended = scratch.take(checked_elements(rows, q_width, "attention output"))
        # Each span reads its local K/V directly. Commit it before the next
        # span reads that prefix from the cache. The row cap bounds ordered
        # attention scratch while the projections and convolutions stay wide.
        bulk_compatible = !@sliding && @kv_storage.f16? && !@cold_p4 && !decode_block && @prefill_mode.fast?
        bounded_bulk = long_qbit_prefill && bulk_compatible
        row_limit = if decode_block
                      rows
                    elsif bounded_bulk
                      MAX_GLOBAL_BULK_ROWS
                    else
                      MAX_PREFILL_ATTENTION_ROWS
                    end
        row_offset = 0
        while row_offset < rows
          span_start = start + row_offset
          span_rows = Math.min(rows - row_offset, row_limit)
          global_bulk = bounded_bulk || (bulk_compatible && span_rows == MAX_PREFILL_ATTENTION_ROWS &&
                                        (span_start + span_rows).in?(GLOBAL_BULK_PREFILL_KEYS))
          kv_offset = row_offset.to_i64 * @kv_width * @kv_element_bytes
          span_key = keys.slice_bytes(kv_offset)
          span_value = values.slice_bytes(kv_offset)
          encode_attention(encoder, scratch, q.slice(row_offset * q_width), span_key, span_value,
            q_rel.slice(row_offset * rel_width), gate.slice(row_offset * q_width), sink.slice(row_offset * n_head),
            relative_bias, attended.slice(row_offset * q_width), span_start, span_rows, relative_extent, decode_block,
            cold_suffix: cold_suffix, global_bulk: global_bulk)
          encode_cache_commit(encoder, span_key, span_value, span_start, span_rows)
          row_offset += span_rows
        end
        @last_end_position = start + rows
        @last_encoded_start_position = start
        @last_encoded_end_position = start + rows
        attended
      end

      private def scalar_kv_convolution_pair? : Bool
        {{ flag?(:aarch64) }}
      end

      # Move the logical end back within the most recently encoded tile. K/V
      # bytes stay in place; reserved physical ring rows keep the accepted
      # prefix available for the next append.
      def rewind(end_position : Int32) : Nil
        ensure_open!
        raise ArgumentError.new("Inkling 2 resident attention cannot rewind during active speculation") if @speculation_start_position
        if cache = @cold_p4
          raise ArgumentError.new("Cold P4 cannot rewind below its sealed prefix") if end_position < cache.prefix_end
        end
        last_end = @last_end_position || raise IndexError.new("Inkling 2 resident cache is empty")
        encoded_start = @last_encoded_start_position || raise IndexError.new("Inkling 2 resident attention has no encoded tile")
        unless encoded_start <= end_position <= last_end
          raise ArgumentError.new("Inkling 2 resident attention rewind must stay within its latest encoded tile")
        end
        encoded_end = @last_encoded_end_position || raise IndexError.new("Inkling 2 resident attention has no encoded tile")
        if encoded_end.to_i64 - end_position > @rollback_rows
          raise ArgumentError.new("Inkling 2 resident attention rewind exceeds #{@rollback_rows} reserved rows")
        end
        @key_convolution.rewind(end_position)
        @value_convolution.rewind(end_position)
        if cache = @pending_cold_p4
          discard_pending_cold_p4 if end_position < cache.prefix_end
        end
        @last_end_position = end_position
      end

      # Open one bounded append span. It may be filled by several consecutive
      # scalar encodes; finish_speculation chooses the retained exclusive end.
      def begin_speculation(start : Int32) : Nil
        ensure_open!
        raise ArgumentError.new("Cold P4 does not support speculative appends") if @cold_p4
        raise ArgumentError.new("Inkling 2 resident attention speculation requires a positive rollback reserve") unless @rollback_rows > 0
        raise ArgumentError.new("Inkling 2 resident attention speculation is already active") if @speculation_start_position
        frontier = @last_end_position || 0_i32
        unless start == frontier
          raise ArgumentError.new("Inkling 2 resident attention speculation must begin at frontier #{frontier}")
        end
        @key_convolution.begin_speculation(start)
        @value_convolution.begin_speculation(start)
        @speculation_start_position = start
      end

      # Keep the prefix ending at end_position and make it the append frontier.
      def finish_speculation(end_position : Int32) : Nil
        ensure_open!
        span_start = @speculation_start_position || raise ArgumentError.new("Inkling 2 resident attention speculation is not active")
        last_end = @last_end_position || span_start
        unless span_start <= end_position <= last_end
          raise ArgumentError.new("Inkling 2 resident attention speculation finish must stay within its encoded span")
        end
        if last_end.to_i64 - span_start > @rollback_rows
          raise ArgumentError.new("Inkling 2 resident attention speculation exceeds #{@rollback_rows} reserved rows")
        end
        @key_convolution.finish_speculation(end_position)
        @value_convolution.finish_speculation(end_position)
        if cache = @pending_cold_p4
          discard_pending_cold_p4 if end_position < cache.prefix_end
        end
        @last_end_position = end_position
        @speculation_start_position = nil
      end

      # Key/value indices and end_position are absolute token positions;
      # end_position is exclusive, as in the resident engine.
      def key_value_at(index : Int32, end_position : Int32) : Tuple(Array(Float32), Array(Float32), Int32)
        ensure_open!
        last_end = @last_end_position || raise IndexError.new("Inkling 2 resident cache is empty")
        unless 0 <= index < end_position && end_position <= last_end
          raise IndexError.new("Inkling 2 resident cache position is outside the requested prefix")
        end
        if @sliding && end_position != last_end
          raise IndexError.new("Inkling 2 resident sliding cache snapshots require the current end position")
        end
        # Retention follows the actual ring head, even if a caller supplies an
        # older prefix boundary. The requested boundary cannot make an
        # overwritten physical slot valid again.
        earliest = @sliding ? Math.max(0, last_end - @capacity) : 0
        raise IndexError.new("Inkling 2 resident cache position has been evicted") if index < earliest
        key_cache = @k_cache || raise IndexError.new("Inkling 2 resident cache has no keys")
        value_cache = @v_cache || raise IndexError.new("Inkling 2 resident cache has no values")
        if cache = @cold_p4
          if index < cache.cold_rows
            affine = cache.gqa3? || @probe_affine_cold_p4
            return {read_cold_p4_row(key_cache, index, affine: affine),
                    read_cold_p4_row(value_cache, index, affine: affine), index}
          end
          slot = index - cache.cold_rows
          return {read_cache_row(key_cache, slot, cache.cold_bytes), read_cache_row(value_cache, slot, cache.cold_bytes), index}
        end
        slot = @sliding ? index % @cache_capacity : index
        {read_cache_row(key_cache, slot), read_cache_row(value_cache, slot), index}
      end

      def cache_bytes : Int64
        (@k_cache.try(&.size) || 0_i64) + (@v_cache.try(&.size) || 0_i64)
      end

      # The resident engine stages all global cache pairs before installing
      # any of them, so a failed reserve leaves every visit unchanged.
      def prepare_cold_global_kv(rows : Int32) : {ML::MetalBuffer, ML::MetalBuffer}?
        ensure_open!
        return if rows <= INITIAL_CACHE_ROWS || rows <= @cache_capacity || @sliding || !@kv_storage.f16?
        return unless @last_end_position.nil? && @retired_caches.empty? && @speculation_start_position.nil?
        raise ArgumentError.new("Inkling 2 cold KV reservation exceeds the context of #{@max_seq} tokens") if rows > @max_seq

        allocate_empty_cache_pair(rows)
      end

      def install_prepared_cold_global_kv(rows : Int32, pair : {ML::MetalBuffer, ML::MetalBuffer}) : Nil
        @k_cache.try(&.release)
        @v_cache.try(&.release)
        @k_cache, @v_cache = pair
        @cache_capacity = rows
      end

      # Benchmark both readers and geometries over a single sealed prefix.
      def set_probe_split_attention(affine_cold_p4 : Bool = false, global_partition_limit : Int32? = nil) : Nil
        if global_partition_limit && !global_partition_limit.in?(128..FAST_SPLIT_PARALLEL_SCORE_LIMIT)
          raise ArgumentError.new("Split attention probe limit must be between 128 and 4096 scores")
        end
        @probe_affine_cold_p4 = affine_cold_p4
        @probe_global_partition_limit = global_partition_limit
      end

      private def read_cache_row(cache : ML::MetalBuffer, slot : Int32, byte_offset = 0_i64) : Array(Float32)
        cache.sync
        offset = slot.to_i64 * @kv_width
        if @kv_storage.f16?
          ptr = (cache.contents.as(UInt8*) + byte_offset).as(UInt16*) + offset
          Array(Float32).new(@kv_width) { |channel| Dequant.fp16_to_f32(ptr[channel]) }
        else
          ptr = cache.contents.as(Pointer(Float32)) + offset
          Array(Float32).new(@kv_width) { |channel| ptr[channel] }
        end
      end

      # Call after the command buffer completes (or is discarded). Growth
      # copies are encoded in the active command, so old buffers must remain
      # alive until then.
      def finish : Nil
        @retired_caches.each(&.release)
        @retired_caches.clear
      end

      def append_prefix_buffers(buffers : Array(ML::MetalBuffer)) : Nil
        if @sliding
          buffers << @k_cache.not_nil! << @v_cache.not_nil!
        end
        @key_convolution.append_prefix_buffers(buffers)
        @value_convolution.append_prefix_buffers(buffers)
      end

      def reset(end_position : Int32? = nil) : Nil
        ensure_open!
        reset_cold_p4(end_position)
        @last_end_position = end_position
        @last_encoded_start_position = nil
        @last_encoded_end_position = nil
        @speculation_start_position = nil
        @key_convolution.reset(end_position)
        @value_convolution.reset(end_position)
      end

      def close : Nil
        return if @closed
        @closed = true
        finish
        discard_pending_cold_p4
        @k_cache.try(&.release)
        @v_cache.try(&.release)
        @k_cache = nil
        @v_cache = nil
        @cache_capacity = 0
        @cold_p4 = nil
        @key_convolution.close
        @value_convolution.close
      end

      private def ensure_cache_capacity(encoder : ML::Metal::ComputeEncoder, required : Int32, start : Int32) : Nil
        if @sliding
          return if @k_cache && @v_cache
          allocate_caches(encoder, @physical_cache_capacity, 0)
          return
        end
        return if required <= @cache_capacity

        target = @cache_capacity
        target = Math.min(INITIAL_CACHE_ROWS, @max_seq) if target == 0
        while target < required
          target = Math.min(@max_seq, target.to_i64 * 2).to_i32
        end
        raise ArgumentError.new("Inkling 2 resident cache growth cannot copy an incomplete prefix") if start > @cache_capacity && @cache_capacity > 0
        allocate_caches(encoder, target, start)
      end

      private def allocate_caches(encoder : ML::Metal::ComputeEncoder, target : Int32, copy_count : Int32) : Nil
        new_keys, new_values = allocate_empty_cache_pair(target)
        begin
          old_keys = @k_cache
          old_values = @v_cache
          if copy_count > 0
            if previous_keys = old_keys
              if previous_values = old_values
                encode_cache_copy(encoder, previous_keys, previous_values, new_keys, new_values, copy_count)
              end
            end
          end
          @k_cache = new_keys
          @v_cache = new_values
          @cache_capacity = target
          @retired_caches << old_keys if old_keys
          @retired_caches << old_values if old_values
        rescue ex
          new_keys.release
          new_values.release
          raise ex
        end
      end

      private def allocate_empty_cache_pair(rows : Int32) : {ML::MetalBuffer, ML::MetalBuffer}
        bytes = checked_bytes(rows, @kv_width, "attention cache")
        keys = ML::MetalBuffer.new(bytes, ML::StorageMode::Shared)
        begin
          values = ML::MetalBuffer.new(bytes, ML::StorageMode::Shared)
          {keys, values}
        rescue ex
          keys.release
          raise ex
        end
      end

      private def encode_prepare_qkvr(
        encoder : ML::Metal::ComputeEncoder,
        q : Inkling2View,
        keys : Inkling2View,
        values : Inkling2View,
        prepared_keys : Inkling2View,
        prepared_values : Inkling2View,
        q_rel : Inkling2View,
        q_clip : Inkling2View,
        rel_clip : Inkling2View,
        start : Int32,
        rows : Int32,
      ) : Nil
        params = LibInkling2Attention::PrepareQKVRParams.new(
          n_head: @config.n_head.to_u32,
          n_head_kv: @config.n_head_kv.to_u32,
          head_dim: @config.head_dim.to_u32,
          relative_dim: @config.rel_dim.to_u32,
          start: start.to_u32,
          sliding: @sliding ? 1_u32 : 0_u32,
          log_scale_floor: @config.log_scale_floor.to_u32,
          qk_clip: @config.qk_clip,
          rel_clip: @config.rel_clip,
          rms_eps: @config.rms_eps,
          log_scale_alpha: @config.log_scale_alpha,
        )
        name = case @kv_storage
               in .f32?         then "inkling2_resident_prepare_qkvr"
               in .rounded_f32? then "inkling2_resident_prepare_qkvr_rounded_f32"
               in .f16?         then "inkling2_resident_prepare_qkvr_f16"
               end
        encoder.set_pipeline(pipeline(name))
        encoder.set_buffer(q.buffer, 0, ML::Metal::BufferAccess::ReadWrite, offset: q.offset)
        encoder.set_buffer(keys.buffer, 1, offset: keys.offset)
        encoder.set_buffer(values.buffer, 2, offset: values.offset)
        encoder.set_buffer(q_rel.buffer, 3, ML::Metal::BufferAccess::ReadWrite, offset: q_rel.offset)
        encoder.set_buffer(q_clip.buffer, 4, offset: q_clip.offset)
        encoder.set_buffer(rel_clip.buffer, 5, offset: rel_clip.offset)
        encoder.set_bytes(pointerof(params).as(Void*), sizeof(LibInkling2Attention::PrepareQKVRParams), 6)
        encoder.set_buffer(prepared_keys.buffer, 7, ML::Metal::BufferAccess::Write, offset: prepared_keys.offset)
        encoder.set_buffer(prepared_values.buffer, 8, ML::Metal::BufferAccess::Write, offset: prepared_values.offset)
        encoder.dispatch({32, rows, 2 * @config.n_head + @config.n_head_kv}, {32, 1, 1})
      end

      private def encode_attention(
        encoder : ML::Metal::ComputeEncoder,
        scratch : Inkling2ResidentScratch,
        q : Inkling2View,
        k : Inkling2View,
        v : Inkling2View,
        q_rel : Inkling2View,
        gate : Inkling2View,
        sink : Inkling2View,
        relative_bias : Inkling2View,
        output : Inkling2View,
        start : Int32,
        rows : Int32,
        relative_extent : Int32,
        decode_block : Bool,
        *,
        cold_suffix : Bool = false,
        global_bulk : Bool = false,
      ) : Nil
        if (cache = @cold_p4) && rows == 1 && !decode_block && !cold_suffix && !global_bulk &&
           start >= (cache.progressive_p4_decode_start || cache.prefix_end) &&
           3 * (start + 1 - cache.cold_rows) <= MAX_PROGRESSIVE_HOT_SCORES &&
           (affine = cache.progressive_p4_affine)
          encode_progressive_p4(encoder, scratch, q, k, v, q_rel, gate, sink, relative_bias, output,
            start, relative_extent, cache, affine)
          cache.progressive_p4_calls += 1
          return
        end

        # A short continuation of a long global prefix cannot use the shared
        # score cache. Use Flash's masked partial query tiles in that case.
        short_global_tail = !@sliding && rows.in?(2..63) && start + rows > PREFILL_SCORE_LIMIT
        fp32_sliding_flash = cold_suffix && @sliding && @kv_storage.f16? && rows >= 16
        if !@cold_p4 && @prefill_mode.fast? && !decode_block &&
           (rows.in?(64..MAX_PREFILL_ATTENTION_ROWS) || short_global_tail || fp32_sliding_flash) &&
           @config.head_dim == 128 && @config.rel_dim == 16 && @config.n_head == 3 * @config.n_head_kv
          encode_prefill_flash(encoder, q, k, v, q_rel, gate, sink, relative_bias, output,
            start, rows, relative_extent, fp32_operands: fp32_sliding_flash, global_bulk: global_bulk)
          return
        end

        visible_keys = @sliding ? Math.min(start + rows, @config.sliding_window) : start + rows
        # The packed path bounds scores by the visible window; the global
        # path bounds them by the query panel size.
        if !@cold_p4 && @prefill_mode.ordered? && !decode_block &&
           @config.head_dim == 128 && @config.rel_dim == 16 && @config.n_head <= 24 && @config.n_head_kv <= 8 &&
           gate.offset % (4 * sizeof(Float32)) == 0
          if rows >= 64 && visible_keys <= PREFILL_SCORE_LIMIT
            encode_prefill_ordered(encoder, scratch, q, k, v, q_rel, gate, sink, relative_bias, output,
              start, rows, relative_extent, visible_keys)
            return
          elsif !@sliding && visible_keys > PREFILL_SCORE_LIMIT && visible_keys <= GLOBAL_ORDERED_KEY_LIMIT &&
                rows >= GLOBAL_ORDERED_PANEL_ROWS && @config.n_head == 3 * @config.n_head_kv
            encode_prefill_global(encoder, scratch, q, k, v, q_rel, gate, sink, relative_bias, output,
              start, rows, relative_extent)
            return
          end
        end

        key_count = @sliding ? Math.min(start + 1, @config.sliding_window) : start + 1
        split_begin = if @cold_p4
                        0
                      elsif decode_block
                        first_split_row(start, rows)
                      elsif rows == 1 && key_count > SPLIT_KEY_THRESHOLD
                        0
                      else
                        rows
                      end
        regular_rows = split_begin
        if regular_rows > 0
          encode_attention_regular(encoder, q, k, v, q_rel, gate, sink, relative_bias,
            output, start, regular_rows, relative_extent, prefill: !decode_block && rows > 1)
        end

        split_rows = rows - split_begin
        if split_rows > 0
          first_keys = start + split_begin + 1
          last_keys = start + rows
          verification_rows = decode_block ? rows : 0_i32
          first_partitions = fast_global_split_partition_count(first_keys, verification_rows)
          last_partitions = fast_global_split_partition_count(last_keys, verification_rows)

          if split_rows > 1 && first_partitions != last_partitions
            # A verifier tile crossing a partition boundary must keep each
            # row's partition count. Query views are sliced,
            # while K/V retain the original tile base and row offset.
            row_offset = split_begin
            while row_offset < rows
              partitions = fast_global_split_partition_count(start + row_offset + 1, verification_rows)
              partition_rows = 1_i32
              while row_offset + partition_rows < rows &&
                    fast_global_split_partition_count(start + row_offset + partition_rows + 1, verification_rows) == partitions
                partition_rows += 1
              end

              encode_attention_split_rows(encoder, scratch, q, k, v, q_rel, gate, sink,
                relative_bias, output, start, row_offset, partition_rows, relative_extent,
                partitions, decode_block: decode_block)
              row_offset += partition_rows
            end
          else
            # Preserve the existing whole-suffix dispatch when every row has
            # the same partition count, including all paths through 16,384.
            encode_attention_split_rows(encoder, scratch, q, k, v, q_rel, gate, sink,
              relative_bias, output, start, split_begin, split_rows, relative_extent,
              last_partitions, decode_block: decode_block)
          end
        end
      end

      private def encode_prefill_flash(
        encoder : ML::Metal::ComputeEncoder,
        q : Inkling2View,
        k : Inkling2View,
        v : Inkling2View,
        q_rel : Inkling2View,
        gate : Inkling2View,
        sink : Inkling2View,
        relative_bias : Inkling2View,
        output : Inkling2View,
        start : Int32,
        rows : Int32,
        relative_extent : Int32,
        *,
        fp32_operands : Bool = false,
        global_bulk : Bool = false,
      ) : Nil
        if k.offset % 16 != 0 || v.offset % 16 != 0
          raise "vector Flash requires aligned K and V"
        end

        params = LibInkling2Attention::FlashParams.new(
          start: start.to_u32,
          rows: rows.to_u32,
          query_heads: @config.n_head.to_u32,
          kv_heads: @config.n_head_kv.to_u32,
          relative_extent: relative_extent.to_u32,
          sliding_window: @sliding ? @config.sliding_window.to_u32 : 0_u32,
          cache_capacity: @cache_capacity.to_u32,
          relative_stride: 0_u32,
        )
        name, groups, threads = if global_bulk
                                  {"inkling2_flash_f16_vec_gqa3_f16", @config.n_head_kv, 384}
                                elsif fp32_operands
                                  {"inkling2_flash_f32_vec_f16", @config.n_head, 128}
                                else
                                  {kv_pipeline_name("inkling2_flash_f16_vec"), @config.n_head, 128}
                                end
        pipeline = ML::Metal::PipelineCache.get_or_compile(name, FLASH_PREFILL_SOURCE)
        raise "incompatible Flash SIMD width" unless pipeline.thread_execution_width == 32
        encoder.set_pipeline(pipeline)
        {q, k, v, q_rel, relative_bias, gate, sink}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(@k_cache.not_nil!, 7)
        encoder.set_buffer(@v_cache.not_nil!, 8)
        encoder.set_buffer(output.buffer, 9, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_bytes(pointerof(params).as(Void*), sizeof(LibInkling2Attention::FlashParams), 10)
        encoder.set_buffer(relative_bias.buffer, 11, offset: relative_bias.offset)
        encoder.dispatch_threadgroups({(rows + 31) // 32, groups, 1}, {threads, 1, 1})
      end

      private def encode_prefill_ordered(
        encoder : ML::Metal::ComputeEncoder,
        scratch : Inkling2ResidentScratch,
        q : Inkling2View,
        k : Inkling2View,
        v : Inkling2View,
        q_rel : Inkling2View,
        gate : Inkling2View,
        sink : Inkling2View,
        relative_bias : Inkling2View,
        output : Inkling2View,
        start : Int32,
        rows : Int32,
        relative_extent : Int32,
        score_stride : Int32,
      ) : Nil
        mark = scratch.mark
        window = @sliding && score_stride < start + rows ? @config.sliding_window : 0
        key_origin = window > 0 ? Math.max(0, start + 1 - window) : 0
        packed_keys = start + rows - key_origin
        heads = @config.n_head
        kv_heads = @config.n_head_kv
        kv_size = checked_elements(packed_keys, @kv_width, "ordered prefill KV")
        query_count = checked_elements(rows, heads, "ordered prefill queries")
        packed_k = scratch.take(kv_size)
        packed_v = scratch.take(kv_size)
        scores = scratch.take(checked_elements(query_count, score_stride, "ordered prefill scores"))

        params = LibInkling2Attention::PrefillOrderedParams.new(
          start: start.to_u32,
          rows: rows.to_u32,
          query_heads: heads.to_u32,
          kv_heads: kv_heads.to_u32,
          relative_extent: relative_extent.to_u32,
          key_origin: key_origin.to_u32,
          packed_keys: packed_keys.to_u32,
          score_stride: score_stride.to_u32,
          sliding_window: window.to_u32,
          cache_capacity: @cache_capacity.to_u32,
          source_start: start.to_u32,
        )
        params_bytes = pointerof(params).as(Void*)
        params_size = sizeof(LibInkling2Attention::PrefillOrderedParams)
        query_groups = (rows + 3) // 4

        encoder.set_pipeline(ordered_prefill_pipeline("inkling2_prefill_ordered_pack"))
        key_cache = Inkling2View.new(@k_cache.not_nil!)
        value_cache = Inkling2View.new(@v_cache.not_nil!)
        {k, v, key_cache, value_cache}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(packed_k.buffer, 4, ML::Metal::BufferAccess::Write, offset: packed_k.offset)
        encoder.set_buffer(packed_v.buffer, 5, ML::Metal::BufferAccess::Write, offset: packed_v.offset)
        encoder.set_bytes(params_bytes, params_size, 6)
        encoder.dispatch_threadgroups({1, (packed_keys + 3) // 4, kv_heads}, {32, 4, 1})

        grouped_qk = heads == 3 * kv_heads
        qk_pipeline = grouped_qk ? "inkling2_prefill_ordered_qk_gqa3" : "inkling2_prefill_ordered_qk"
        encoder.set_pipeline(ordered_prefill_pipeline(qk_pipeline))
        {q, q_rel, relative_bias, sink, packed_k}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(scores.buffer, 5, ML::Metal::BufferAccess::Write, offset: scores.offset)
        encoder.set_bytes(params_bytes, params_size, 6)
        # Each query group starts at its first visible key. Later queries can
        # extend that union by at most one key per additional row.
        if grouped_qk
          key_columns = Math.min(packed_keys, score_stride + 1)
          encoder.dispatch_threadgroups({(key_columns + 31) // 32, (rows + 1) // 2, kv_heads}, {64, 1, 1})
        else
          key_columns = Math.min(packed_keys, score_stride + 3)
          encoder.dispatch_threadgroups({(key_columns + 63) // 64, query_groups, heads}, {128, 1, 1})
        end

        encoder.set_pipeline(ordered_prefill_pipeline("inkling2_prefill_ordered_softmax_pv"))
        {packed_v, scores, gate}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_bytes(params_bytes, params_size, 4)
        encoder.dispatch_threadgroups({1, query_groups, heads}, {32, 1, 1})
      ensure
        scratch.rewind(mark) if mark
      end

      private def encode_prefill_global(
        encoder : ML::Metal::ComputeEncoder,
        scratch : Inkling2ResidentScratch,
        q : Inkling2View,
        k : Inkling2View,
        v : Inkling2View,
        q_rel : Inkling2View,
        gate : Inkling2View,
        sink : Inkling2View,
        relative_bias : Inkling2View,
        output : Inkling2View,
        start : Int32,
        rows : Int32,
        relative_extent : Int32,
      ) : Nil
        mark = scratch.mark
        heads = @config.n_head
        kv_heads = @config.n_head_kv
        width = heads * @config.head_dim
        relative_width = heads * @config.rel_dim
        scores = scratch.take(checked_elements(GLOBAL_ORDERED_PANEL_ROWS * heads, start + rows, "global prefill scores"))
        key_cache = @k_cache.not_nil!
        value_cache = @v_cache.not_nil!
        qk_pipeline = ordered_prefill_pipeline("inkling2_prefill_global_qk_gqa3")
        pv_pipeline = ordered_prefill_pipeline("inkling2_prefill_global_softmax_pv")

        offset = 0
        while offset < rows
          panel_start = start + offset
          panel_rows = Math.min(rows - offset, GLOBAL_ORDERED_PANEL_ROWS)
          keys = panel_start + panel_rows
          params = LibInkling2Attention::PrefillOrderedParams.new(
            start: panel_start.to_u32,
            rows: panel_rows.to_u32,
            query_heads: heads.to_u32,
            kv_heads: kv_heads.to_u32,
            relative_extent: relative_extent.to_u32,
            key_origin: 0_u32,
            packed_keys: keys.to_u32,
            score_stride: keys.to_u32,
            sliding_window: 0_u32,
            cache_capacity: @cache_capacity.to_u32,
            source_start: start.to_u32,
          )
          params_bytes = pointerof(params).as(Void*)
          params_size = sizeof(LibInkling2Attention::PrefillOrderedParams)

          encoder.set_pipeline(qk_pipeline)
          {q.slice(offset * width), q_rel.slice(offset * relative_width), relative_bias, sink.slice(offset * heads), k}.each_with_index do |view, index|
            encoder.set_buffer(view.buffer, index, offset: view.offset)
          end
          encoder.set_buffer(scores.buffer, 5, ML::Metal::BufferAccess::Write, offset: scores.offset)
          encoder.set_bytes(params_bytes, params_size, 6)
          encoder.set_buffer(key_cache, 7)
          encoder.dispatch_threadgroups({(keys + 31) // 32, (panel_rows + 1) // 2, kv_heads}, {64, 1, 1})

          encoder.set_pipeline(pv_pipeline)
          {v, scores, gate.slice(offset * width)}.each_with_index do |view, index|
            encoder.set_buffer(view.buffer, index, offset: view.offset)
          end
          encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset + offset.to_i64 * width * sizeof(Float32))
          encoder.set_bytes(params_bytes, params_size, 4)
          encoder.set_buffer(value_cache, 5)
          encoder.dispatch_threadgroups({1, (panel_rows + 3) // 4, heads}, {32, 1, 1})
          offset += panel_rows
        end
      ensure
        scratch.rewind(mark) if mark
      end

      private def ordered_prefill_pipeline(name : String) : ML::Metal::ComputePipeline
        ML::Metal::PipelineCache.get_or_compile(name, ORDERED_PREFILL_SOURCE)
      end

      # A decode block can straddle the 64-visible-key boundary. Find its
      # first row that should use split-K; rows before it retain the exact
      # one-token reduction path used by serial decode.
      private def first_split_row(start : Int32, rows : Int32) : Int32
        rows.times do |row|
          key_count = start + row + 1
          key_count = Math.min(key_count, @config.sliding_window) if @sliding
          return row if key_count > SPLIT_KEY_THRESHOLD
        end
        rows
      end

      private def attention_row_view(view : Inkling2View, row : Int32, width : Int32) : Inkling2View
        view.slice(checked_elements(row, width, "attention row offset"))
      end

      private def encode_attention_split_rows(
        encoder : ML::Metal::ComputeEncoder,
        scratch : Inkling2ResidentScratch,
        q : Inkling2View,
        k : Inkling2View,
        v : Inkling2View,
        q_rel : Inkling2View,
        gate : Inkling2View,
        sink : Inkling2View,
        relative_bias : Inkling2View,
        output : Inkling2View,
        start : Int32,
        row_offset : Int32,
        rows : Int32,
        relative_extent : Int32,
        partitions : Int32,
        *,
        decode_block : Bool,
      ) : Nil
        q_width = @config.n_head * @config.head_dim
        relative_width = @config.n_head * @config.rel_dim
        encode_attention_split(encoder, scratch,
          attention_row_view(q, row_offset, q_width), k, v,
          attention_row_view(q_rel, row_offset, relative_width),
          attention_row_view(gate, row_offset, q_width),
          attention_row_view(sink, row_offset, @config.n_head), relative_bias,
          attention_row_view(output, row_offset, q_width), start, rows, row_offset,
          relative_extent, partitions, decode_block: decode_block)
      end

      # Fast global split-K keeps each partition at or below the 4096-score
      # parallel limit. All other paths retain the historical four partitions.
      private def fast_global_split_partition_count(keys : Int32, verification_rows : Int32) : Int32
        return SPLIT_KEY_PARTITIONS unless @prefill_mode.fast? && !@sliding &&
                                           @config.head_dim == 128 && @config.rel_dim == 16

        limit = @probe_global_partition_limit
        if @cold_p4.try(&.gqa3?)
          # Keep the 512-key geometry through the 32K decode continuation.
          limit = Math.min(limit || (keys <= 65_536 ? 512 : 1024), 1024)
        end
        partitions = (keys - 1) // (limit || FAST_SPLIT_PARALLEL_SCORE_LIMIT) + 1
        # Keep more threadgroups in flight and shorten the per-group value
        # reduction in the measured five-partition FP16 verifier range.
        return 16_i32 if !limit && partitions == 5 && verification_rows == 4 && @kv_storage.f16?
        Math.max(SPLIT_KEY_PARTITIONS, partitions)
      end

      private def encode_attention_regular(
        encoder : ML::Metal::ComputeEncoder,
        q : Inkling2View,
        k : Inkling2View,
        v : Inkling2View,
        q_rel : Inkling2View,
        gate : Inkling2View,
        sink : Inkling2View,
        relative_bias : Inkling2View,
        output : Inkling2View,
        start : Int32,
        rows : Int32,
        relative_extent : Int32,
        *,
        prefill : Bool,
      ) : Nil
        name = "inkling2_resident_attention"
        threads = 32_i32
        row_groups = rows
        head_groups = @config.n_head
        shared_floats = 0_i32
        score_slots = 0_i32
        if prefill && !@prefill_mode.regular? && @config.head_dim == 128 && @config.rel_dim == 16
          score_slots = start + rows
          score_slots = Math.min(score_slots, @config.sliding_window) if @sliding
          if score_slots <= PREFILL_SCORE_LIMIT
            if @prefill_mode.scores? || @prefill_mode.ordered?
              name = "inkling2_resident_attention_prefill_scores"
              shared_floats = score_slots + 1
            elsif @config.n_head == 3 * @config.n_head_kv
              name = "inkling2_resident_attention_prefill_shared_kv"
              row_groups = (rows + 1) // 2
              head_groups = @config.n_head_kv
              shared_floats = 6 * (score_slots + 1)
            end
          end
        end

        encoder.set_pipeline(pipeline(kv_pipeline_name(name)))
        bind_attention_inputs(encoder, q, k, v, q_rel, gate, sink, relative_bias,
          start, rows, relative_extent, 0)
        encoder.set_buffer(output.buffer, 9, ML::Metal::BufferAccess::Write, offset: output.offset)
        if shared_floats > 0
          threads = PREFILL_THREADS
          encoder.set_value(score_slots.to_u32, 22)
          encoder.set_threadgroup_memory(((shared_floats + 3) // 4) * 16, 0)
        end
        encoder.dispatch({threads, row_groups, head_groups}, {threads, 1, 1})
      end

      private def encode_attention_split(
        encoder : ML::Metal::ComputeEncoder,
        scratch : Inkling2ResidentScratch,
        q : Inkling2View,
        k : Inkling2View,
        v : Inkling2View,
        q_rel : Inkling2View,
        gate : Inkling2View,
        sink : Inkling2View,
        relative_bias : Inkling2View,
        output : Inkling2View,
        start : Int32,
        rows : Int32,
        query_row_offset : Int32,
        relative_extent : Int32,
        partitions : Int32,
        *,
        decode_block : Bool,
      ) : Nil
        partial_width = checked_elements(partitions, @config.head_dim + 2, "split attention partition")
        partial_width = checked_elements(@config.n_head, partial_width, "split attention head")
        partial_count = checked_elements(rows, partial_width, "split attention output")
        partials = scratch.take(partial_count)
        keys = start + query_row_offset + rows
        keys = Math.min(keys, @config.sliding_window) if @sliding
        partition_size = (keys - 1) // partitions + 1

        # The fast profile can cache up to 4096 FP32 scores per partition
        # instead of recomputing QK in the value pass.
        parallel_limit = @prefill_mode.fast? ? FAST_SPLIT_PARALLEL_SCORE_LIMIT : SPLIT_PARALLEL_SCORE_LIMIT
        parallel = @config.head_dim == 128 && @config.rel_dim == 16 && partition_size <= parallel_limit
        if @cold_p4 && !parallel
          raise ArgumentError.new("Cold P4 requires cached split attention")
        end
        if parallel && !decode_block && rows == 1 && query_row_offset == 0 && !@sliding && !@cold_p4 &&
           @kv_storage.f16? && @prefill_mode.fast? && keys >= GLOBAL_SHARED_DECODE_MIN_KEYS &&
           @config.n_head == 3 * @config.n_head_kv && split_wide_qk?(partition_size)
          mark = scratch.mark
          score_stride = partition_size + 1
          scores = scratch.take(checked_elements(score_stride * 3, partitions * @config.n_head_kv, "shared decode scores"))
          encode_attention_shared_decode(encoder, q, k, v, q_rel, sink, relative_bias,
            scores, partials, start, relative_extent, partitions, score_stride)
          scratch.rewind(mark)
          encode_attention_combine(encoder, partials, gate, output, rows, partitions)
          return
        end
        if parallel
          scalar = !decode_block && rows == 1
          long_global_block = decode_block && @prefill_mode.fast? && !@sliding &&
                              keys >= SPLIT_KEY_PARTITIONS * FAST_SPLIT_PARALLEL_SCORE_LIMIT
          wide_qk = (scalar || long_global_block) && split_wide_qk?(partition_size)
          split_pipeline = wide_qk ? "inkling2_resident_attention_split_qk8" : "inkling2_resident_attention_split_parallel"
          threads = wide_qk ? 2 * SPLIT_PARALLEL_THREADS : SPLIT_PARALLEL_THREADS
          shared_floats = partition_size
        else
          split_pipeline = "inkling2_resident_attention_split"
          threads = 32
          shared_floats = Math.min(partition_size, SPLIT_SCORE_CACHE_LIMIT)
        end
        cache = @cold_p4
        gqa3 = cache && cache.gqa3? && !cache.reconstructed_f32?
        pipeline_name = if gqa3
                          threads = 2 * SPLIT_PARALLEL_THREADS
                          shared_floats = 3 * partition_size
                          if cache.not_nil!.bitplane_keys?
                            "inkling2_resident_attention_split_qk8_cold_p4_bitplane"
                          else
                            "inkling2_resident_attention_split_qk8_cold_p4_affine_gqa3_unsplit"
                          end
                        elsif cache
                          if cache.reconstructed_f32?
                            "#{split_pipeline}_cold_f32"
                          elsif @probe_affine_cold_p4
                            "#{split_pipeline}_cold_p4_affine"
                          else
                            "#{split_pipeline}_cold_p4"
                          end
                        else
                          kv_pipeline_name(split_pipeline)
                        end
        encoder.set_pipeline(pipeline(pipeline_name))
        bind_attention_inputs(encoder, q, k, v, q_rel, gate, sink, relative_bias,
          start, rows, relative_extent, query_row_offset)
        encoder.set_buffer(partials.buffer, 9, ML::Metal::BufferAccess::Write, offset: partials.offset)
        encoder.set_value(partitions.to_u32, 21)
        encoder.set_value(query_row_offset.to_u32, 22)
        encoder.set_value(shared_floats.to_u32, 23) unless parallel
        encoder.set_threadgroup_memory(((shared_floats + 3) // 4) * 16, 0)
        head_groups = gqa3 ? @config.n_head_kv : @config.n_head
        encoder.dispatch({threads * partitions, rows, head_groups}, {threads, 1, 1})

        encode_attention_combine(encoder, partials, gate, output, rows, partitions)
      end

      private def encode_attention_shared_decode(
        encoder : ML::Metal::ComputeEncoder,
        q : Inkling2View, k : Inkling2View, v : Inkling2View, q_rel : Inkling2View,
        sink : Inkling2View, relative_bias : Inkling2View, scores : Inkling2View, partials : Inkling2View,
        start : Int32, relative_extent : Int32, partitions : Int32, score_stride : Int32,
      ) : Nil
        # Both kernels use the same split-K spans and score-buffer stride.
        # The serial encoder retains resource bindings across pipeline changes.
        encoder.set_pipeline(pipeline("inkling2_resident_attention_long_gqa3_scores"))
        encoder.set_buffer(q.buffer, 0, offset: q.offset)
        encoder.set_buffer(k.buffer, 1, offset: k.offset)
        encoder.set_buffer(q_rel.buffer, 3, offset: q_rel.offset)
        encoder.set_buffer(sink.buffer, 5, offset: sink.offset)
        encoder.set_buffer(relative_bias.buffer, 6, offset: relative_bias.offset)
        encoder.set_buffer(@k_cache.not_nil!, 7)
        encoder.set_buffer(scores.buffer, 9, ML::Metal::BufferAccess::Write, offset: scores.offset)
        encoder.set_value(start.to_u32, 10)
        encoder.set_value(@kv_width.to_u32, 13)
        encoder.set_value(relative_extent.to_u32, 18)
        encoder.set_value(partitions.to_u32, 21)
        encoder.set_value(score_stride.to_u32, 23)
        encoder.dispatch_threadgroups({partitions, @config.n_head_kv, 1}, {256, 1, 1})

        encoder.set_pipeline(pipeline("inkling2_resident_attention_long_gqa3_values"))
        encoder.set_buffer(v.buffer, 2, offset: v.offset)
        encoder.set_buffer(@v_cache.not_nil!, 8)
        encoder.set_buffer(partials.buffer, 9, ML::Metal::BufferAccess::Write, offset: partials.offset)
        encoder.set_buffer(scores.buffer, 24, offset: scores.offset)
        encoder.dispatch_threadgroups({partitions, @config.n_head_kv, 1}, {128, 1, 1})
      end

      private def encode_attention_combine(encoder : ML::Metal::ComputeEncoder, partials : Inkling2View,
                                           gate : Inkling2View, output : Inkling2View, rows : Int32,
                                           partitions : Int32) : Nil
        encoder.set_pipeline(pipeline("inkling2_resident_attention_combine"))
        encoder.set_buffer(partials.buffer, 0, offset: partials.offset)
        encoder.set_buffer(gate.buffer, 1, offset: gate.offset)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(rows.to_u32, 3)
        encoder.set_value(@config.n_head.to_u32, 4)
        encoder.set_value(@config.head_dim.to_u32, 5)
        encoder.set_value(partitions.to_u32, 6)
        encoder.dispatch({32, rows, @config.n_head}, {32, 1, 1})
      end

      private def split_wide_qk?(partition_size : Int32) : Bool
        {% if flag?(:aarch64) %}
          # The cached split-K path has already checked the active score limit.
          partition_size >= SPLIT_WIDE_QK_MIN_PARTITION
        {% else %}
          false
        {% end %}
      end

      private def bind_attention_inputs(
        encoder : ML::Metal::ComputeEncoder,
        q : Inkling2View,
        k : Inkling2View,
        v : Inkling2View,
        q_rel : Inkling2View,
        gate : Inkling2View,
        sink : Inkling2View,
        relative_bias : Inkling2View,
        start : Int32,
        rows : Int32,
        relative_extent : Int32,
        query_row_offset : Int32,
      ) : Nil
        key_cache = @k_cache.not_nil!
        value_cache = @v_cache.not_nil!
        encoder.set_buffer(q.buffer, 0, offset: q.offset)
        encoder.set_buffer(k.buffer, 1, offset: k.offset)
        encoder.set_buffer(v.buffer, 2, offset: v.offset)
        encoder.set_buffer(q_rel.buffer, 3, offset: q_rel.offset)
        encoder.set_buffer(gate.buffer, 4, offset: gate.offset)
        encoder.set_buffer(sink.buffer, 5, offset: sink.offset)
        encoder.set_buffer(relative_bias.buffer, 6, offset: relative_bias.offset)
        encoder.set_buffer(key_cache, 7)
        encoder.set_buffer(value_cache, 8)
        encoder.set_value(start.to_u32, 10)
        encoder.set_value(rows.to_u32, 11)
        encoder.set_value((@cold_p4.try(&.cold_rows) || @cache_capacity).to_u32, 12)
        encoder.set_value(@kv_width.to_u32, 13)
        encoder.set_value(@config.n_head.to_u32, 14)
        encoder.set_value(@config.n_head_kv.to_u32, 15)
        encoder.set_value(@config.head_dim.to_u32, 16)
        encoder.set_value(@config.rel_dim.to_u32, 17)
        encoder.set_value(relative_extent.to_u32, 18)
        encoder.set_value(@config.sliding_window.to_u32, 19)
        encoder.set_value(@sliding ? 1_u32 : 0_u32, 20)
        encoder.set_value(query_row_offset.to_u32, 21)
      end

      private def encode_cache_commit(
        encoder : ML::Metal::ComputeEncoder,
        keys : Inkling2View,
        values : Inkling2View,
        start : Int32,
        rows : Int32,
      ) : Nil
        key_cache = @k_cache.not_nil!
        value_cache = @v_cache.not_nil!
        cold_rows = 0_i32
        byte_offset = 0_i64
        if cache = @cold_p4
          cold_rows = cache.cold_rows
          byte_offset = cache.cold_bytes
        end
        total = checked_elements(@sliding ? Math.min(rows, @cache_capacity) : rows, @kv_width, "KV cache commit")
        encoder.set_pipeline(pipeline(kv_pipeline_name("inkling2_resident_cache_commit")))
        encoder.set_buffer(keys.buffer, 0, offset: keys.offset)
        encoder.set_buffer(values.buffer, 1, offset: values.offset)
        encoder.set_buffer(key_cache, 2, ML::Metal::BufferAccess::ReadWrite, offset: byte_offset)
        encoder.set_buffer(value_cache, 3, ML::Metal::BufferAccess::ReadWrite, offset: byte_offset)
        encoder.set_value((start - cold_rows).to_u32, 4)
        encoder.set_value(rows.to_u32, 5)
        encoder.set_value((@cache_capacity - cold_rows).to_u32, 6)
        encoder.set_value(@kv_width.to_u32, 7)
        encoder.set_value(@sliding ? 1_u32 : 0_u32, 8)
        encoder.dispatch_1d(total)
      end

      private def encode_cache_copy(
        encoder : ML::Metal::ComputeEncoder,
        old_keys : ML::MetalBuffer,
        old_values : ML::MetalBuffer,
        new_keys : ML::MetalBuffer,
        new_values : ML::MetalBuffer,
        count : Int32,
      ) : Nil
        total = count.to_i64 * @kv_width
        base = 0_i64
        while base < total
          chunk = Math.min(MAX_GRID_ELEMENTS.to_i64, total - base).to_i32
          encoder.set_pipeline(pipeline(kv_pipeline_name("inkling2_resident_cache_copy")))
          encoder.set_buffer(old_keys, 0)
          encoder.set_buffer(old_values, 1)
          encoder.set_buffer(new_keys, 2, ML::Metal::BufferAccess::Write)
          encoder.set_buffer(new_values, 3, ML::Metal::BufferAccess::Write)
          encoder.set_value(base.to_u32, 4)
          encoder.set_value(chunk.to_u32, 5)
          encoder.dispatch_1d(chunk)
          base += chunk
        end
      end

      private def validate_tile!(start : Int32, rows : Int32) : Nil
        ensure_open!
        raise ArgumentError.new("Inkling 2 resident attention rows must be positive") unless rows > 0
        raise ArgumentError.new("Inkling 2 resident attention start must be non-negative") if start < 0
        end_position = start.to_i64 + rows
        raise ArgumentError.new("Inkling 2 resident attention exceeds max_seq #{@max_seq}") if end_position > @max_seq
        raise ArgumentError.new("Inkling 2 resident attention exceeds Int32 positions") if end_position > Int32::MAX
        if start == 0
          @last_end_position = nil
          @last_encoded_start_position = nil
          @last_encoded_end_position = nil
        elsif @last_end_position != start
          raise ArgumentError.new("Inkling 2 resident attention tiles must be contiguous from position zero")
        end
      end

      private def validate_speculation_tile!(start : Int32, rows : Int32) : Nil
        span_start = @speculation_start_position
        return unless span_start
        raise ArgumentError.new("Inkling 2 resident attention rows must be positive") unless rows > 0
        frontier = @last_end_position || span_start
        unless start == frontier
          raise ArgumentError.new("Inkling 2 resident attention speculative tiles must be contiguous from position #{frontier}")
        end
        end_position = start.to_i64 + rows
        span_end = span_start.to_i64 + @rollback_rows
        if end_position > span_end
          raise ArgumentError.new("Inkling 2 resident attention speculation exceeds #{@rollback_rows} reserved rows")
        end
      end

      private def validate_view!(view : Inkling2View, elements : Int32, name : String) : Nil
        bytes = elements.to_i64 * sizeof(Float32)
        unless view.offset >= 0 && view.offset % sizeof(Float32) == 0 && bytes <= view.buffer.size && view.offset <= view.buffer.size - bytes
          raise ArgumentError.new("Inkling 2 resident #{name} view exceeds or misaligns its Metal buffer")
        end
      end

      private def checked_elements(rows : Int32, width : Int32, name : String) : Int32
        product = rows.to_i64 * width
        raise ArgumentError.new("Inkling 2 resident #{name} exceeds Int32 elements") unless rows >= 0 && width >= 0 && product <= Int32::MAX
        product.to_i32
      end

      private def checked_bytes(rows : Int32, width : Int32, name : String) : Int64
        elements = rows.to_i64 * width
        raise ArgumentError.new("Inkling 2 resident #{name} exceeds Int64 bytes") unless rows > 0 && width > 0 && elements <= Int64::MAX // @kv_element_bytes
        elements * @kv_element_bytes
      end

      private def ensure_open! : Nil
        raise "Inkling 2 resident attention is closed" if @closed
      end

      private def kv_pipeline_name(name : String) : String
        @kv_storage.f16? ? "#{name}_f16" : name
      end

      private def pipeline(name : String) : ML::Metal::ComputePipeline
        ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
      end
    end
  {% end %}
end
