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
  # Opt-in text-only MLP projections for the Qwen-Image and Ideogram encoders.
  class Qwen3VLTextMetalMlp
    MIN_ROWS     =     16
    MAX_ROWS     =    256
    HIDDEN       =  4_096
    INTERMEDIATE = 12_288
    WEIGHT_BYTES = HIDDEN.to_i64 * INTERMEDIATE * sizeof(UInt16)
    DOWN_ENV     = "COGNI_QWEN3VL_TEXT_METAL_DOWN_PROJECTION"
    GATE_UP_ENV  = "COGNI_QWEN3VL_TEXT_METAL_GATE_UP"

    alias Checkpoint = ML::Video::CheckpointFile
    alias Tensor = ML::Video::CheckpointTensor
    alias Source = NamedTuple(checkpoint: Checkpoint, tensor: Tensor)
    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      alias Batch = ML::GGUF::Qwen4::Metal::BatchProjection
      alias View = ML::GGUF::Qwen4::Metal::ExpertProjection::View
    {% end %}

    getter down_projection_count : Int32 = 0
    getter gate_up_projection_count : Int32 = 0
    getter? down_enabled : Bool
    getter? gate_up_enabled : Bool
    @weight_buffer : ML::MetalBuffer? = nil
    @input_buffer : ML::MetalBuffer? = nil
    @output_buffer : ML::MetalBuffer? = nil
    @weight_contents = Pointer(UInt8).null
    @input_contents = Pointer(Float32).null
    @output_contents = Pointer(Float32).null
    @lease : ML::Metal::ProcessLease? = nil
    @closed : Bool = false

    def self.for_rows(rows : Int32) : self?
      return unless rows.in?(MIN_ROWS..MAX_ROWS)
      down = ENV[DOWN_ENV]? == "1"
      gate_up = ENV[GATE_UP_ENV]? == "1"
      return unless down || gate_up
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        if ML::Metal::Device.init! && ML::Metal::Device.instance.name == "Apple M2 Max"
          new(down_enabled: down, gate_up_enabled: gate_up)
        end
      {% end %}
    end

    private def initialize(*, @down_enabled : Bool, @gate_up_enabled : Bool)
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        @closed = false
        begin
          @lease = ML::Metal::ProcessLease.acquire
          raise "Metal is unavailable" unless ML::Metal::Device.init!
          device = ML::Metal::Device.instance
          raise "Qwen3VL text Metal MLP is scoped to Apple M2 Max" unless device.name == "Apple M2 Max"
          with_projection_pool(-> do
            @weight_buffer = ML::MetalBuffer.new(WEIGHT_BYTES)
            @input_buffer = ML::MetalBuffer.new(MAX_ROWS.to_i64 * (@down_enabled ? INTERMEDIATE : HIDDEN) * sizeof(Float32))
            @output_buffer = ML::MetalBuffer.new(MAX_ROWS.to_i64 * (@gate_up_enabled ? INTERMEDIATE : HIDDEN) * sizeof(Float32))
            # Metal can retain shared buffers through autoreleased objects even
            # for a contents lookup. Resolve the host views inside the pool.
            @weight_contents = @weight_buffer.not_nil!.contents.as(UInt8*)
            @input_contents = @input_buffer.not_nil!.contents.as(Float32*)
            @output_contents = @output_buffer.not_nil!.contents.as(Float32*)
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
        raise "Qwen3VL text Metal MLP requires Apple Silicon Metal"
      {% end %}
    end

    def gate_up_projection(gate : Source, up : Source) : Qwen3VLTextBlock::GateUpProjection
      raise ArgumentError.new("Qwen3VL streamed gate/up is disabled") unless gate_up_enabled?
      ->(input : Array(Float32), rows : Int32) {
        upload_input(input, rows, HIDDEN)
        # Both projections read the same normalized input. Each dispatch
        # finishes and copies out before the staging buffers are overwritten.
        gate_output = project(gate, "gate_proj", rows, HIDDEN, INTERMEDIATE)
        up_output = project(up, "up_proj", rows, HIDDEN, INTERMEDIATE)
        @gate_up_projection_count += 2
        {gate: gate_output, up: up_output}
      }
    end

    def down_projection(down : Source) : Proc(Array(Float32), Int32, Array(Float32))
      raise ArgumentError.new("Qwen3VL streamed down is disabled") unless down_enabled?
      ->(input : Array(Float32), rows : Int32) {
        upload_input(input, rows, INTERMEDIATE)
        result = project(down, "down_proj", rows, INTERMEDIATE, HIDDEN)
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
        unless info.name.matches?(/\A(?:model\.)?language_model\.layers\.\d+\.mlp\.(?:gate|up|down)_proj\.weight\z/) &&
               info.name.ends_with?(".#{name}.weight") &&
               info.dtype.bf16? && info.shape == [output_dim.to_i64, input_dim.to_i64] &&
               info.data_bytes == WEIGHT_BYTES
          raise ArgumentError.new("Invalid Qwen3VL streamed #{name} descriptor")
        end

        weight_buffer = @weight_buffer.not_nil!
        input_buffer = @input_buffer.not_nil!
        output_buffer = @output_buffer.not_nil!
        weight_bytes = Bytes.new(@weight_contents, WEIGHT_BYTES.to_i32)
        checkpoint.copy_raw(info, weight_bytes)

        output_ptr = @output_contents
        output_count = rows * output_dim
        output_count.times { |index| output_ptr.as(UInt32*)[index] = 0x7fc10000_u32 }

        # Command and encoder temporaries can hold Metal buffers after
        # synchronous completion. Drain them before reusing the buffers.
        with_projection_pool(-> do
          command = ML::Metal::CommandBuffer.new
          begin
            encoder = ML::Metal::ComputeEncoder.new(command)
            begin
              unless Batch.encode(encoder, ML::GGUF::TensorType::BF16,
                       View.new(weight_buffer, 0_i64, WEIGHT_BYTES),
                       View.new(input_buffer, 0_i64, rows.to_i64 * input_dim * sizeof(Float32)),
                       View.new(output_buffer, 0_i64, output_count.to_i64 * sizeof(Float32)),
                       input_dim, output_dim, rows)
                raise ArgumentError.new("Qwen4 BatchProjection rejected streamed Qwen3VL #{name}")
              end
            ensure
              encoder.end_encoding
            end
            command.commit_and_wait
          ensure
            command.discard unless command.committed?
          end
          nil
        end)

        # This is the explicit host copy boundary: the command has completed,
        # and every active output must have been overwritten with a finite value.
        Array(Float32).new(output_count) do |index|
          value = output_ptr[index]
          raise "Qwen3VL streamed #{name} produced unwritten/non-finite output at #{index}" unless value.finite?
          Qwen3VLTextBlock.round_bf16(value)
        end
      {% else %}
        raise "Qwen3VL text Metal MLP requires Apple Silicon Metal"
      {% end %}
    end

    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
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
      failure = nil.as(Exception?)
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
      begin
        @lease.try(&.close)
      rescue ex
        failure ||= ex
      end
      @lease = nil
      raise failure.not_nil! if failure
    end

    private def release_buffer(buffer : ML::MetalBuffer?) : Nil
      return unless buffer
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        with_projection_pool(-> { buffer.release })
      {% end %}
    end

    private def ensure_open! : Nil
      raise ArgumentError.new("Qwen3VL text Metal MLP is closed") if @closed
    end
  end
end
