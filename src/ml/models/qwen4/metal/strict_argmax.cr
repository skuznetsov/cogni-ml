{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # Argmax only over the ordinary output projection buffer. Unlike GreedyHead,
    # this leaves output.weight projection and its FP32 scores unchanged.
    class StrictArgmax
      alias View = ExpertProjection::View
      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/strict_argmax.metal") }}
      private TILE_WIDTH = 256

      @tiles : Int32
      @partial_scores : ML::MetalBuffer
      @partial_ids : ML::MetalBuffer
      @partial_non_finite : ML::MetalBuffer
      @result_id : ML::MetalBuffer
      @result_valid : ML::MetalBuffer
      @buffers = [] of ML::MetalBuffer

      def initialize(@vocab : Int32)
        raise ArgumentError.new("Invalid Qwen4 strict argmax vocabulary") unless @vocab > 0
        @tiles = (@vocab - 1) // TILE_WIDTH + 1
        @partial_scores, @partial_ids, @partial_non_finite, @result_id, @result_valid = begin
          tile_bytes = @tiles.to_i64 * sizeof(UInt32)
          {
            allocate(tile_bytes),
            allocate(tile_bytes),
            allocate(tile_bytes),
            allocate(sizeof(UInt32).to_i64),
            allocate(sizeof(UInt32).to_i64),
          }
        rescue ex
          close
          raise ex
        end
      end

      # Call after the scalar output projection in the same encoder. Every
      # projected FP32 logit is checked; any NaN or infinity invalidates result.
      def encode(encoder : ML::Metal::ComputeEncoder, logits : View) : Nil
        raise IO::Error.new("Qwen4 strict argmax is closed") if @buffers.empty?
        logits.validate!(@vocab.to_i64 * sizeof(Float32), "strict argmax logits")

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_strict_argmax_tiles", SOURCE))
        encoder.set_buffer(logits.buffer, 0, offset: logits.offset)
        encoder.set_buffer(@partial_scores, 1, ML::Metal::BufferAccess::Write)
        encoder.set_buffer(@partial_ids, 2, ML::Metal::BufferAccess::Write)
        encoder.set_buffer(@partial_non_finite, 3, ML::Metal::BufferAccess::Write)
        encoder.set_value(@vocab.to_u32, 4)
        encoder.dispatch_threadgroups({@tiles, 1, 1}, {TILE_WIDTH, 1, 1})

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_strict_argmax_final", SOURCE))
        encoder.set_buffer(@partial_scores, 0)
        encoder.set_buffer(@partial_ids, 1)
        encoder.set_buffer(@partial_non_finite, 2)
        encoder.set_buffer(@result_id, 3, ML::Metal::BufferAccess::Write)
        encoder.set_buffer(@result_valid, 4, ML::Metal::BufferAccess::Write)
        encoder.set_value(@tiles.to_u32, 5)
        encoder.dispatch_threadgroups({1, 1, 1}, {TILE_WIDTH, 1, 1})
      end

      # A later dispatch on the same ordered queue can consume the result
      # directly. The receiving kernel must check the ID against vocabulary
      # bounds and the caller must still validate each accepted ID with read.
      def bind_id(encoder : ML::Metal::ComputeEncoder, index : Int32) : Nil
        raise IO::Error.new("Qwen4 strict argmax is closed") if @buffers.empty?
        encoder.set_buffer(@result_id, index)
      end

      def read : Int32
        raise IO::Error.new("Qwen4 strict argmax is closed") if @buffers.empty?
        unless @result_valid.contents.as(UInt32*)[0] == 1_u32
          raise IO::Error.new("Qwen4 produced a non-finite logit")
        end

        id = @result_id.contents.as(UInt32*)[0]
        unless id < @vocab
          raise IO::Error.new("Qwen4 produced no finite greedy result")
        end
        id.to_i32
      end

      def close : Nil
        @buffers.each(&.release)
        @buffers.clear
      end

      private def allocate(bytes : Int64) : ML::MetalBuffer
        buffer = ML::MetalBuffer.new(bytes)
        @buffers << buffer
        buffer
      end
    end
  end
{% end %}
