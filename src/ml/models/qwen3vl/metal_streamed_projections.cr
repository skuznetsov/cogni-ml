require "../../video/checkpoint"
require "../../metal/process_lease"
require "../qwen4/metal/batch_projection"
require "./block"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  lib MetalDeviceFFI
    fun with_autorelease_pool = gs_metal_with_autorelease_pool(callback : Void* ->, context : Void*) : Void
  end
{% end %}

module ML::GGUF
  # Opt-in text-only Metal operations for the Qwen-Image and Ideogram encoders.
  class Qwen3VLTextMetalProjections
    MIN_ROWS      =     16
    MAX_ROWS      =    256
    HIDDEN        =  4_096
    INTERMEDIATE  = 12_288
    KV_HIDDEN     =  1_024
    ATTENTION_ENV = "COGNI_QWEN3VL_TEXT_METAL_ATTENTION"
    DOWN_ENV      = "COGNI_QWEN3VL_TEXT_METAL_DOWN_PROJECTION"
    GATE_UP_ENV   = "COGNI_QWEN3VL_TEXT_METAL_GATE_UP"
    GQA_ENV       = "COGNI_QWEN3VL_TEXT_METAL_GQA"
    LONG_GQA_ENV  = "COGNI_QWEN3VL_TEXT_METAL_LONG_GQA"

    private GQA_HEADS    =  32
    private GQA_CHANNELS = 128
    # Leave room for the chat template around an 8K Qwen Image prompt.
    private LONG_GQA_MAX_ROWS       = 8224
    private LONG_QUERY_GROUPS       =   32
    private LONG_EXP_PATCH_CAPACITY = 8192
    private GQA_SOURCE              = {{ read_file("#{__DIR__}/../../metal/kernels/qwen3vl/text_gqa.metal") }}
    private LONG_GQA_SOURCE         = GQA_SOURCE + "\n#define GQA_EXP_PATCH_CAPACITY #{LONG_EXP_PATCH_CAPACITY}\n" +
                                      {{ read_file("#{__DIR__}/../../metal/kernels/qwen3vl/text_gqa_long.metal") }}

    MAPPED_WEIGHT_ENV = "COGNI_QWEN3VL_TEXT_METAL_MAPPED_WEIGHTS"

    alias Checkpoint = ML::Video::CheckpointFile
    alias Tensor = ML::Video::CheckpointTensor
    alias Source = NamedTuple(checkpoint: Checkpoint, tensor: Tensor)
    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      alias Batch = ML::GGUF::Qwen4::Metal::BatchProjection
      alias View = ML::GGUF::Qwen4::Metal::ExpertProjection::View
    {% end %}

    getter attention_projection_count : Int32 = 0
    getter? attention_enabled : Bool
    getter down_projection_count : Int32 = 0
    getter gate_up_projection_count : Int32 = 0
    getter? down_enabled : Bool
    getter? gate_up_enabled : Bool
    getter? gqa_enabled : Bool
    getter gqa_count : Int32 = 0
    getter gqa_fallback_rows : Int32 = 0
    getter gqa_elapsed : Time::Span = Time::Span.zero
    getter gqa_gpu_elapsed : Time::Span = Time::Span.zero
    getter gqa_repair_elapsed : Time::Span = Time::Span.zero
    getter gqa_exp_patches : Int32 = 0
    @gqa_buffer : ML::MetalBuffer? = nil
    @gqa_contents = Pointer(UInt8).null
    @weight_buffer : ML::MetalBuffer? = nil
    @input_buffer : ML::MetalBuffer? = nil
    @output_buffer : ML::MetalBuffer? = nil
    @weight_contents = Pointer(UInt8).null
    @input_contents = Pointer(Float32).null
    @output_contents = Pointer(Float32).null
    @lease : ML::Metal::ProcessLease? = nil
    @closed : Bool = false
    @mapped_weights : Bool = (ENV[MAPPED_WEIGHT_ENV]? || "1") == "1"
    @trace_weights : Bool = ENV["COGNI_QWEN3VL_TEXT_METAL_WEIGHT_TRACE"]? == "1"
    @mapped_projections = 0
    @mapped_weight_bytes = 0_i64
    @copied_projections = 0
    @copied_weight_bytes = 0_i64
    @mapped_weight_time = Time::Span.zero
    @copied_weight_time = Time::Span.zero
    @weight_submit_time = Time::Span.zero
    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      @weight_mappings = {} of Checkpoint => Checkpoint::ReadMapping?
    {% end %}

    def self.for_rows(rows : Int32, *, retain_weight_mappings : Bool = false) : self?
      return unless rows.in?(MIN_ROWS..LONG_GQA_MAX_ROWS)
      short = rows <= MAX_ROWS
      down = short && ENV[DOWN_ENV]? == "1"
      gate_up = short && ENV[GATE_UP_ENV]? == "1"
      attention = short && ENV[ATTENTION_ENV]? == "1"
      gqa = ENV[short ? GQA_ENV : LONG_GQA_ENV]? == "1"
      return unless down || gate_up || attention || gqa
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        if ML::Metal::Device.init! && ML::Metal::Device.instance.name == "Apple M2 Max"
          new(down_enabled: down, gate_up_enabled: gate_up, attention_enabled: attention,
            gqa_enabled: gqa, gqa_capacity: short ? MAX_ROWS : rows,
            retain_weight_mappings: retain_weight_mappings)
        end
      {% end %}
    end

    private def initialize(*, @down_enabled : Bool, @gate_up_enabled : Bool, @attention_enabled : Bool, @gqa_enabled : Bool,
                           @gqa_capacity : Int32, @retain_weight_mappings : Bool)
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        @closed = false
        begin
          @lease = ML::Metal::ProcessLease.acquire
          raise "Metal is unavailable" unless ML::Metal::Device.init!
          device = ML::Metal::Device.instance
          raise "Qwen3VL text Metal projections is scoped to Apple M2 Max" unless device.name == "Apple M2 Max"
          with_projection_pool(-> do
            if @down_enabled || @gate_up_enabled || @attention_enabled
              allocate_weight_buffer unless @mapped_weights
              @input_buffer = ML::MetalBuffer.new(MAX_ROWS.to_i64 * (@down_enabled ? INTERMEDIATE : HIDDEN) * sizeof(Float32))
              @output_buffer = ML::MetalBuffer.new(MAX_ROWS.to_i64 * (@gate_up_enabled ? INTERMEDIATE : HIDDEN) * sizeof(Float32))
              # Metal can retain shared buffers through autoreleased objects
              # even for a contents lookup. Resolve host views inside the pool.
              @input_contents = @input_buffer.not_nil!.contents.as(Float32*)
              @output_contents = @output_buffer.not_nil!.contents.as(Float32*)
            end
            if @gqa_enabled
              layout = gqa_layout(@gqa_capacity)
              @gqa_buffer = ML::MetalBuffer.new(layout[:bytes])
              @gqa_contents = @gqa_buffer.not_nil!.contents.as(UInt8*)
            end
            nil
          end)
        rescue ex
          begin
            close
          rescue
          end
          raise ex
        end
      {% else %}
        raise "Qwen3VL text Metal projections requires Apple Silicon Metal"
      {% end %}
    end

    def gqa_attention : Qwen3VLTextBlock::GqaAttention
      raise ArgumentError.new("Qwen3VL streamed GQA is disabled") unless gqa_enabled?
      ->compute_gqa(Array(Float32), Array(Float32), Array(Float32), Array(Bool))
    end

    def gqa_buffer_bytes : Int64
      @gqa_buffer.try(&.size) || 0_i64
    end

    private def long_gqa? : Bool
      @gqa_capacity > MAX_ROWS
    end

    private def gqa_layout(rows : Int32)
      q_bytes = rows.to_i64 * HIDDEN * sizeof(Float32)
      kv_bytes = rows.to_i64 * KV_HIDDEN * sizeof(Float32)
      output = q_bytes + 2 * kv_bytes
      mask = output + q_bytes
      fallback = mask + (rows.to_i64 + 3) // 4 * 4
      patches = fallback + rows.to_i64 * GQA_HEADS
      packed_k = patches + (1 + 2 * LONG_EXP_PATCH_CAPACITY) * sizeof(UInt32)
      scores = packed_k + kv_bytes
      bytes = long_gqa? ? scores + LONG_QUERY_GROUPS.to_i64 * GQA_HEADS * rows * sizeof(Float32) : patches
      {q_bytes: q_bytes, kv_bytes: kv_bytes, output: output, mask: mask,
       fallback: fallback, patches: patches, packed_k: packed_k, scores: scores, bytes: bytes}
    end

    private def compute_gqa(q : Array(Float32), k : Array(Float32),
                            v : Array(Float32), mask : Array(Bool)) : Array(Float32)
      ensure_open!
      rows = mask.size
      unless rows.in?(MIN_ROWS..@gqa_capacity) && q.size == rows * HIDDEN &&
             k.size == rows * KV_HIDDEN && v.size == k.size
        raise ArgumentError.new("Invalid Qwen3VL streamed GQA input shape")
      end
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        started = Time.instant
        head_rows = rows * GQA_HEADS
        scale = 1.0_f32 / Math.sqrt(GQA_CHANNELS.to_f64).to_f32
        result = Array(Float32).new(q.size, 0.0_f32)
        unless normal_attention_inputs?(q) && normal_attention_inputs?(k) && normal_attention_inputs?(v)
          if long_gqa?
            repair_started = Time.instant
            Qwen3VLTextBlock.sdpa_f32_causal_gqa_long_fallback(q, k, v, mask, result)
            @gqa_fallback_rows += head_rows
            @gqa_repair_elapsed += Time.instant - repair_started
          else
            head_rows.times { |row| repair_gqa_row(q, k, v, mask, result, row, scale) }
          end
          @gqa_elapsed += Time.instant - started
          return result
        end
        buffer = @gqa_buffer.not_nil!
        layout = gqa_layout(rows)
        k_offset = layout[:q_bytes]
        v_offset = k_offset + layout[:kv_bytes]
        @gqa_contents.as(Float32*).copy_from(q.to_unsafe, q.size)
        (@gqa_contents + k_offset).as(Float32*).copy_from(k.to_unsafe, k.size)
        (@gqa_contents + v_offset).as(Float32*).copy_from(v.to_unsafe, v.size)
        mask.each_with_index { |visible, index| @gqa_contents[layout[:mask] + index] = visible ? 1_u8 : 0_u8 }
        output = (@gqa_contents + layout[:output]).as(Float32*)
        fallback = @gqa_contents + layout[:fallback]
        head_rows.times { |index| fallback[index] = 0xff_u8 }
        q.size.times { |index| output.as(UInt32*)[index] = 0x7fc10000_u32 }
        if long_gqa?
          submit_long_gqa(buffer, layout, rows, scale)
        else
          submit(->(encoder : ML::Metal::ComputeEncoder) do
            encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen3vl_text_gqa", GQA_SOURCE))
            encoder.set_buffer(buffer, 1, offset: k_offset, length: layout[:kv_bytes])
            encoder.set_buffer(buffer, 0, length: layout[:q_bytes])
            encoder.set_value(scale, 5)
            bind_gqa_output(encoder, buffer, layout, rows)
            encoder.dispatch_threadgroups({rows, GQA_HEADS, 1}, {GQA_CHANNELS, 1, 1})
            nil
          end)
        end
        long_repairs = 0
        head_rows.times do |row|
          case fallback[row]
          when 0
            offset = row * GQA_CHANNELS
            GQA_CHANNELS.times do |column|
              index = offset + column
              value = output[index]
              raise "Qwen3VL streamed GQA produced unwritten/non-finite output at #{index}" unless value.finite?
              result[index] = value
            end
          when 1
            if long_gqa?
              long_repairs += 1
            else
              repair_gqa_row(q, k, v, mask, result, row, scale)
            end
          else
            raise "Qwen3VL streamed GQA produced unwritten status at head row #{row}"
          end
        end
        if long_repairs > 0
          repair_started = Time.instant
          Qwen3VLTextBlock.sdpa_f32_causal_gqa_long_fallback(q, k, v, mask, result, Slice.new(fallback, head_rows))
          @gqa_fallback_rows += long_repairs
          @gqa_repair_elapsed += Time.instant - repair_started
        end
        @gqa_count += 1
        @gqa_elapsed += Time.instant - started
        result
      {% else %}
        raise "Qwen3VL text Metal GQA requires Apple Silicon Metal"
      {% end %}
    end

    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      private def bind_gqa_output(encoder : ML::Metal::ComputeEncoder, buffer : ML::MetalBuffer,
                                  layout, rows : Int32) : Nil
        encoder.set_buffer(buffer, 2, offset: layout[:q_bytes] + layout[:kv_bytes], length: layout[:kv_bytes])
        encoder.set_buffer(buffer, 3, offset: layout[:mask], length: rows.to_i64)
        encoder.set_buffer(buffer, 4, ML::Metal::BufferAccess::Write, offset: layout[:output], length: layout[:q_bytes])
        encoder.set_buffer(buffer, 6, ML::Metal::BufferAccess::ReadWrite,
          offset: layout[:fallback], length: rows.to_i64 * GQA_HEADS)
      end

      private def submit_long_gqa(buffer : ML::MetalBuffer, layout, rows : Int32, scale : Float32) : Nil
        submit(->(encoder : ML::Metal::ComputeEncoder) do
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen3vl_text_gqa_pack_keys", LONG_GQA_SOURCE))
          encoder.set_buffer(buffer, 0, offset: layout[:q_bytes], length: layout[:kv_bytes])
          encoder.set_buffer(buffer, 1, ML::Metal::BufferAccess::Write, offset: layout[:packed_k])
          encoder.set_value(rows.to_u32, 2)
          encoder.dispatch_threadgroups({KV_HIDDEN // 16, (rows + 15) // 16, 1}, {16, 16, 1})
          nil
        end, measure_gqa: true)

        # Each command completes before the CPU patches midpoint cases in
        # the shared score tile. The GPU then finishes the affected rows.
        patches = (@gqa_contents + layout[:patches]).as(UInt32*)
        scores = (@gqa_contents + layout[:scores]).as(Float32*)
        first = 0
        while first < rows
          groups = Math.min(LONG_QUERY_GROUPS, rows - first)
          grid = {groups, GQA_HEADS, 1}
          threads = {GQA_CHANNELS, 1, 1}
          patches[0] = 0_u32
          submit(->(encoder : ML::Metal::ComputeEncoder) do
            encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen3vl_text_gqa_long", LONG_GQA_SOURCE))
            encoder.set_buffer(buffer, 0, length: layout[:q_bytes])
            encoder.set_buffer(buffer, 1, offset: layout[:packed_k], length: layout[:kv_bytes])
            encoder.set_value(scale, 5)
            bind_gqa_output(encoder, buffer, layout, rows)
            encoder.set_buffer(buffer, 7, ML::Metal::BufferAccess::ReadWrite, offset: layout[:scores])
            encoder.set_value(rows.to_u32, 8)
            encoder.set_value(first.to_u32, 9)
            encoder.set_buffer(buffer, 10, ML::Metal::BufferAccess::ReadWrite, offset: layout[:patches])
            encoder.dispatch_threadgroups(grid, threads)
            nil
          end, measure_gqa: true)

          count = Math.min(patches[0], LONG_EXP_PATCH_CAPACITY.to_u32).to_i32
          if count > 0
            repair_started = Time.instant
            limit = groups.to_u32 * GQA_HEADS * rows
            count.times do |index|
              entry = patches + 1 + 2 * index
              shifted = entry[1].unsafe_as(Float32)
              unless entry[0] < limit && shifted.in?(-32.0_f32..0.0_f32)
                raise "Invalid Qwen3VL Metal GQA exp patch at tile #{first} entry #{index}"
              end
              scores[entry[0]] = Math.exp(shifted.to_f64).to_f32
            end
            @gqa_exp_patches += count
            @gqa_repair_elapsed += Time.instant - repair_started
            submit(->(encoder : ML::Metal::ComputeEncoder) do
              encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen3vl_text_gqa_finish", LONG_GQA_SOURCE))
              bind_gqa_output(encoder, buffer, layout, rows)
              encoder.set_buffer(buffer, 7, ML::Metal::BufferAccess::ReadWrite, offset: layout[:scores])
              encoder.set_value(rows.to_u32, 8)
              encoder.set_value(first.to_u32, 9)
              encoder.dispatch_threadgroups(grid, threads)
              nil
            end, measure_gqa: true)
          end
          first += groups
        end
      end
    {% end %}

    private def normal_attention_inputs?(values : Array(Float32)) : Bool
      # The M2 Max path only needs normal FP32 arithmetic. The input bounds
      # and the exp range produce terms whose smallest nonzero cancellation
      # stays normal in both ordered reductions.
      values.all? do |value|
        magnitude = value.unsafe_as(UInt32) & 0x7fffffff_u32
        magnitude == 0 || magnitude.in?(0x2b800000_u32..0x51000000_u32) # 2^-40..2^35
      end
    end

    private def repair_gqa_row(q : Array(Float32), k : Array(Float32), v : Array(Float32),
                               mask : Array(Bool), result : Array(Float32), row : Int32, scale : Float32) : Nil
      query, head = row.divmod(GQA_HEADS)
      Qwen3VLTextBlock.sdpa_f32_causal_gqa_row(q, k, v, mask, result, query, head,
        GQA_HEADS, KV_HIDDEN // GQA_CHANNELS, GQA_CHANNELS, scale)
      @gqa_fallback_rows += 1
    end

    def attention_projections(query : Source, key : Source, value : Source,
                              output : Source) : Qwen3VLTextBlock::AttentionProjections
      raise ArgumentError.new("Qwen3VL streamed attention projections are disabled") unless attention_enabled?
      qkv_projection = ->(input : Array(Float32), rows : Int32) {
        upload_input(input, rows, HIDDEN)
        q = project(query, "self_attn.q_proj", rows, HIDDEN, HIDDEN)
        k = project(key, "self_attn.k_proj", rows, HIDDEN, KV_HIDDEN)
        v = project(value, "self_attn.v_proj", rows, HIDDEN, KV_HIDDEN)
        @attention_projection_count += 3
        {q: q, k: k, v: v}
      }
      output_projection = ->(input : Array(Float32), rows : Int32) {
        upload_input(input, rows, HIDDEN)
        result = project(output, "self_attn.o_proj", rows, HIDDEN, HIDDEN)
        @attention_projection_count += 1
        result
      }
      {qkv: qkv_projection, output: output_projection}
    end

    def gate_up_projection(gate : Source, up : Source) : Qwen3VLTextBlock::GateUpProjection
      raise ArgumentError.new("Qwen3VL streamed gate/up is disabled") unless gate_up_enabled?
      ->(input : Array(Float32), rows : Int32) {
        upload_input(input, rows, HIDDEN)
        # Both projections read the same normalized input. Each dispatch
        # finishes and copies out before the staging buffers are overwritten.
        gate_output = project(gate, "mlp.gate_proj", rows, HIDDEN, INTERMEDIATE)
        up_output = project(up, "mlp.up_proj", rows, HIDDEN, INTERMEDIATE)
        @gate_up_projection_count += 2
        {gate: gate_output, up: up_output}
      }
    end

    def down_projection(down : Source) : Proc(Array(Float32), Int32, Array(Float32))
      raise ArgumentError.new("Qwen3VL streamed down is disabled") unless down_enabled?
      ->(input : Array(Float32), rows : Int32) {
        upload_input(input, rows, INTERMEDIATE)
        result = project(down, "mlp.down_proj", rows, INTERMEDIATE, HIDDEN)
        @down_projection_count += 1
        result
      }
    end

    private def upload_input(input : Array(Float32), rows : Int32, input_dim : Int32) : Nil
      ensure_open!
      unless rows.in?(MIN_ROWS..MAX_ROWS) && input.size.to_i64 == rows.to_i64 * input_dim
        raise ArgumentError.new("Invalid Qwen3VL streamed projection input shape")
      end
      input.size.times { |index| @input_contents[index] = Qwen3VLTextBlock.round_bf16(input[index]) }
    end

    private def project(source : Source, name : String, rows : Int32,
                        input_dim : Int32, output_dim : Int32) : Array(Float32)
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        checkpoint, info = source[:checkpoint], source[:tensor]
        weight_size = input_dim.to_i64 * output_dim * sizeof(UInt16)
        unless info.name.matches?(/\A(?:model\.)?language_model\.layers\.\d+\.(?:mlp\.(?:gate|up|down)_proj|self_attn\.[qkvo]_proj)\.weight\z/) &&
               info.name.ends_with?(".#{name}.weight") &&
               info.dtype.bf16? && info.shape == [output_dim.to_i64, input_dim.to_i64] &&
               info.data_bytes == weight_size && weight_size <= max_weight_bytes
          raise ArgumentError.new("Invalid Qwen3VL streamed #{name} descriptor")
        end

        output_ptr = @output_contents
        output_count = rows * output_dim
        output_count.times { |index| output_ptr.as(UInt32*)[index] = 0x7fc10000_u32 }
        encode_weight = ->(weight : View) do
          before_submit = Time.instant if @trace_weights
          submit(->(encoder : ML::Metal::ComputeEncoder) do
            unless Batch.encode(encoder, ML::GGUF::TensorType::BF16, weight,
                     View.new(@input_buffer.not_nil!, 0_i64, rows.to_i64 * input_dim * sizeof(Float32)),
                     View.new(@output_buffer.not_nil!, 0_i64, output_count.to_i64 * sizeof(Float32)),
                     input_dim, output_dim, rows)
              raise ArgumentError.new("Qwen4 BatchProjection rejected streamed Qwen3VL #{name}")
            end
            nil
          end)
          @weight_submit_time += Time.instant - before_submit if before_submit
          nil
        end
        before_mapping = Time.instant if @trace_weights && @mapped_weights
        mapped = @mapped_weights && encode_mapped_weight(checkpoint, info, weight_size, encode_weight)
        @mapped_weight_time += Time.instant - before_mapping if before_mapping
        if mapped
          @mapped_projections += 1
          @mapped_weight_bytes += weight_size
        else
          unless @weight_buffer
            with_projection_pool(-> { allocate_weight_buffer })
          end
          before_copy = Time.instant if @trace_weights
          checkpoint.copy_raw(info, Bytes.new(@weight_contents, weight_size.to_i32))
          @copied_weight_time += Time.instant - before_copy if before_copy
          encode_weight.call(View.new(@weight_buffer.not_nil!, 0_i64, weight_size))
          @copied_projections += 1
          @copied_weight_bytes += weight_size
        end

        # This is the explicit host copy boundary: the command has completed,
        # and every active output must have been overwritten with a finite value.
        Array(Float32).new(output_count) do |index|
          value = output_ptr[index]
          raise "Qwen3VL streamed #{name} produced unwritten/non-finite output at #{index}" unless value.finite?
          Qwen3VLTextBlock.round_bf16(value)
        end
      {% else %}
        raise "Qwen3VL text Metal projections requires Apple Silicon Metal"
      {% end %}
    end

    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      private def max_weight_bytes : Int64
        max_weight_dim = @down_enabled || @gate_up_enabled ? INTERMEDIATE : HIDDEN
        HIDDEN.to_i64 * max_weight_dim * sizeof(UInt16)
      end

      private def allocate_weight_buffer : Nil
        @weight_buffer = ML::MetalBuffer.new(max_weight_bytes)
        @weight_contents = @weight_buffer.not_nil!.contents.as(UInt8*)
      end

      private def encode_mapped_weight(checkpoint : Checkpoint, info : Tensor, size : Int64,
                                       encode_weight : Proc(View, Nil)) : Bool
        mapping = @weight_mappings.fetch(checkpoint) do
          @weight_mappings[checkpoint] = @retain_weight_mappings ? checkpoint.retained_read_mapping : checkpoint.map_readonly
        end
        return false unless mapping

        mapping.with_tensor(info, alignment: 4) do |address, length, offset|
          used = false
          # Keep only one tensor window visible to Metal, including any
          # references retained by the completed command.
          with_projection_pool(-> do
            if buffer = ML::MetalBuffer.try_wrap_no_copy(address, length)
              begin
                encode_weight.call(View.new(buffer, offset, size))
                used = true
              ensure
                buffer.release
              end
            end
            nil
          end)
          used
        end
      end

      private def submit(encode : Proc(ML::Metal::ComputeEncoder, Nil), *, measure_gqa : Bool = false) : Nil
        # Command and encoder temporaries can hold Metal buffers after
        # synchronous completion. Drain them before reusing the buffers.
        with_projection_pool(-> do
          command = ML::Metal::CommandBuffer.new
          begin
            encoder = ML::Metal::ComputeEncoder.new(command)
            begin
              encode.call(encoder)
            ensure
              encoder.end_encoding
            end
            if measure_gqa
              command.commit
              if elapsed = command.wait_gpu_elapsed_seconds?
                @gqa_gpu_elapsed += elapsed.seconds
              end
            else
              command.commit_and_wait
            end
          ensure
            command.discard unless command.committed?
          end
          nil
        end)
      end

      private def with_projection_pool(operation : Proc(Nil)) : Nil
        failure = nil.as(Exception?)
        callback = -> do
          begin
            operation.call
          rescue ex
            failure = ex
          end
          nil
        end
        MetalDeviceFFI.with_autorelease_pool(
          ->(context : Void*) { Box(Proc(Nil)).unbox(context).call }, Box.box(callback))
        failure.try { |error| raise error }
      end
    {% end %}

    def close : Nil
      return if @closed
      @closed = true
      @weight_contents = Pointer(UInt8).null
      @input_contents = Pointer(Float32).null
      @output_contents = Pointer(Float32).null
      @gqa_contents = Pointer(UInt8).null
      failure = nil.as(Exception?)
      begin
        release_buffer(@gqa_buffer)
      rescue ex
        failure ||= ex
      end
      @gqa_buffer = nil
      begin
        release_buffer(@output_buffer)
      rescue ex
        failure ||= ex
      end
      @output_buffer = nil
      begin
        release_buffer(@input_buffer)
      rescue ex
        failure ||= ex
      end
      @input_buffer = nil
      begin
        release_buffer(@weight_buffer)
      rescue ex
        failure ||= ex
      end
      @weight_buffer = nil
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        unless @retain_weight_mappings
          @weight_mappings.each_value { |mapping| mapping.try(&.close) }
        end
        @weight_mappings.clear
      {% end %}
      begin
        @lease.try(&.close)
      rescue ex
        failure ||= ex
      end
      @lease = nil
      raise failure.not_nil! if failure
      if @trace_weights && @mapped_projections + @copied_projections > 0
        puts "text_metal_weights mapped_calls=#{@mapped_projections} mapped_bytes=#{@mapped_weight_bytes} copied_calls=#{@copied_projections} copied_bytes=#{@copied_weight_bytes}"
        puts "text_metal_weight_timing mapped_span_ms=#{@mapped_weight_time.total_milliseconds.round(3)} copied_span_ms=#{@copied_weight_time.total_milliseconds.round(3)} projection_submit_ms=#{@weight_submit_time.total_milliseconds.round(3)}"
      end
    end

    private def release_buffer(buffer : ML::MetalBuffer?) : Nil
      return unless buffer
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        with_projection_pool(-> { buffer.release })
      {% end %}
    end

    private def ensure_open! : Nil
      raise ArgumentError.new("Qwen3VL text Metal projections is closed") if @closed
    end
  end
end
