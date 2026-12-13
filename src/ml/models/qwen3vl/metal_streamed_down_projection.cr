require "../../video/checkpoint"
require "../../metal/process_lease"
require "../qwen4/metal/batch_projection"
require "./block"

module ML::GGUF
  # Opt-in streaming route for the measured BF16 [4096, 12288] text MLP down
  # projection. The image model runners select it explicitly.
  class Qwen3VLTextMetalDownProjection
    MIN_ROWS     =     16
    MAX_ROWS     =    256
    INPUT_DIM    = 12_288
    OUTPUT_DIM   =  4_096
    WEIGHT_BYTES = INPUT_DIM.to_i64 * OUTPUT_DIM * sizeof(UInt16)
    ENABLE_ENV   = "COGNI_QWEN3VL_TEXT_METAL_DOWN_PROJECTION"

    alias Checkpoint = ML::Video::CheckpointFile
    alias Tensor = ML::Video::CheckpointTensor
    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      alias Batch = ML::GGUF::Qwen4::Metal::BatchProjection
      alias View = ML::GGUF::Qwen4::Metal::ExpertProjection::View
    {% end %}

    getter projection_count : Int32
    @weight_buffer : ML::MetalBuffer? = nil
    @input_buffer : ML::MetalBuffer? = nil
    @output_buffer : ML::MetalBuffer? = nil
    @lease : ML::Metal::ProcessLease? = nil
    @closed : Bool = false

    def self.enabled_for_rows?(rows : Int32) : Bool
      return false unless ENV[ENABLE_ENV]? == "1" && rows.in?(MIN_ROWS..MAX_ROWS)
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        ML::Metal::Device.init! && ML::Metal::Device.instance.name == "Apple M2 Max"
      {% else %}
        false
      {% end %}
    end

    def initialize
      @projection_count = 0
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        @closed = false
        begin
          @lease = ML::Metal::ProcessLease.acquire
          raise "Metal is unavailable" unless ML::Metal::Device.init!
          device = ML::Metal::Device.instance
          raise "Qwen3VL text down projection is scoped to Apple M2 Max" unless device.name == "Apple M2 Max"
          @weight_buffer = ML::MetalBuffer.new(WEIGHT_BYTES)
          @input_buffer = ML::MetalBuffer.new(MAX_ROWS.to_i64 * INPUT_DIM * sizeof(Float32))
          @output_buffer = ML::MetalBuffer.new(MAX_ROWS.to_i64 * OUTPUT_DIM * sizeof(Float32))
        rescue ex
          begin
            close
          rescue
          end
          raise ex
        end
      {% else %}
        raise "Qwen3VL text down projection requires Apple Silicon Metal"
      {% end %}
    end

    # The caller owns the authenticated checkpoint. This method copies output
    # into a fresh host array before the reusable Metal buffers can be reused.
    def project(checkpoint : Checkpoint, info : Tensor,
                input : Array(Float32), rows : Int32) : Array(Float32)
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        ensure_open!
        unless rows.in?(MIN_ROWS..MAX_ROWS) && input.size.to_i64 == rows.to_i64 * INPUT_DIM
          raise ArgumentError.new("Invalid Qwen3VL streamed down projection input shape")
        end
        unless info.name.matches?(/\A(?:model\.)?language_model\.layers\.\d+\.mlp\.down_proj\.weight\z/) &&
               info.dtype.bf16? && info.shape == [OUTPUT_DIM.to_i64, INPUT_DIM.to_i64] &&
               info.data_bytes == WEIGHT_BYTES
          raise ArgumentError.new("Invalid Qwen3VL streamed down projection descriptor")
        end
        checkpoint.validate_tensor!(info)

        weight_buffer = @weight_buffer.not_nil!
        input_buffer = @input_buffer.not_nil!
        output_buffer = @output_buffer.not_nil!
        weight_bytes = Bytes.new(weight_buffer.contents.as(UInt8*), WEIGHT_BYTES.to_i32)
        checkpoint.copy_raw(info, weight_bytes)

        input_ptr = input_buffer.contents.as(Float32*)
        input.size.times { |index| input_ptr[index] = Qwen3VLTextBlock.round_bf16(input[index]) }

        output_ptr = output_buffer.contents.as(Float32*)
        output_count = rows * OUTPUT_DIM
        output_count.times { |index| output_ptr.as(UInt32*)[index] = 0x7fc10000_u32 }

        command = ML::Metal::CommandBuffer.new
        begin
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            unless Batch.encode(encoder, ML::GGUF::TensorType::BF16,
                     View.new(weight_buffer, 0_i64, WEIGHT_BYTES),
                     View.new(input_buffer, 0_i64, rows.to_i64 * INPUT_DIM * sizeof(Float32)),
                     View.new(output_buffer, 0_i64, output_count.to_i64 * sizeof(Float32)),
                     INPUT_DIM, OUTPUT_DIM, rows)
              raise ArgumentError.new("Qwen4 BatchProjection rejected streamed Qwen3VL down projection")
            end
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait
        ensure
          command.discard unless command.committed?
        end

        # This is the explicit host copy boundary: the command has completed,
        # and every active output must have been overwritten with a finite value.
        result = Array(Float32).new(output_count) do |index|
          value = output_ptr[index]
          raise "Qwen3VL streamed down projection produced unwritten/non-finite output at #{index}" unless value.finite?
          Qwen3VLTextBlock.round_bf16(value)
        end
        @projection_count += 1
        result
      {% else %}
        raise "Qwen3VL text down projection requires Apple Silicon Metal"
      {% end %}
    end

    def close : Nil
      return if @closed
      @closed = true
      failure = nil.as(Exception?)
      begin
        @output_buffer.try(&.release)
      rescue ex
        failure ||= ex
      end
      @output_buffer = nil
      begin
        @input_buffer.try(&.release)
      rescue ex
        failure ||= ex
      end
      @input_buffer = nil
      begin
        @weight_buffer.try(&.release)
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

    private def ensure_open! : Nil
      raise ArgumentError.new("Qwen3VL text down projection is closed") if @closed
    end
  end
end
