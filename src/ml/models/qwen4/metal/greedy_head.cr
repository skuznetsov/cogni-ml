require "./expert_projection"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # Q6_K vocabulary projection that keeps scores on the GPU.
    class GreedyHead
      alias View = ExpertProjection::View
      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/shared/gemm_q56k.metal") }}
      private ROWS_PER_TILE = 12
      # Shared certificate words: proposal ID, monotonic rejection flag, score.
      private PROPOSAL_OFFSET = 0
      private REJECT_OFFSET   = sizeof(UInt32)
      private SCORE_OFFSET    = 2 * sizeof(UInt32)
      private CERTIFICATE_BYTES = SCORE_OFFSET + sizeof(Float32)
      @tiles : Int32
      @certificate : ML::MetalBuffer?
      @verifying = false
      @tile_values : ML::MetalBuffer
      @tile_ids : ML::MetalBuffer
      @ids : ML::MetalBuffer
      @values : ML::MetalBuffer
      @buffers = [] of ML::MetalBuffer

      def initialize(@hidden : Int32, @vocab : Int32, @capacity : Int32)
        unless @hidden > 0 && @hidden % TensorType::Q6_K.block_elements == 0 && @vocab > 0 && @capacity.in?(1..2)
          raise ArgumentError.new("Invalid Qwen4 greedy head dimensions")
        end
        @tiles = (@vocab - 1) // ROWS_PER_TILE + 1
        @tile_values, @tile_ids, @ids, @values = begin
          tiles_bytes = @tiles.to_i64 * @capacity * sizeof(Float32)
          result_bytes = @capacity.to_i64 * sizeof(Float32)
          @certificate = allocate(CERTIFICATE_BYTES.to_i64) if @capacity == 2
          {allocate(tiles_bytes), allocate(tiles_bytes), allocate(result_bytes), allocate(result_bytes)}
        rescue ex
          close
          raise ex
        end
      end

      def encode(encoder : ML::Metal::ComputeEncoder, weights : View, mixed : View, tokens : Int32, *, verifying : Bool = false) : Nil
        unless !@buffers.empty? && tokens.in?(1..@capacity)
          raise ArgumentError.new("Invalid Qwen4 greedy head batch")
        end
        certificate = verifying ? @certificate : nil
        if verifying && !(tokens == 2 && certificate)
          raise ArgumentError.new("Qwen4 greedy verification requires two rows")
        end
        @verifying = verifying
        type = TensorType::Q6_K
        weights.validate!(@hidden.to_i64 // type.block_elements * type.block_bytes * @vocab, "greedy head weights")
        mixed.validate!(@hidden.to_i64 * tokens * sizeof(Float32), "greedy head inputs")
        if certificate
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_q6k_certify_proposal", SOURCE))
          bind_projection(encoder, weights, mixed)
          encoder.set_buffer(certificate, 7, offset: PROPOSAL_OFFSET)
          encoder.set_buffer(certificate, 8, ML::Metal::BufferAccess::Write, offset: SCORE_OFFSET)
          encoder.dispatch_threadgroups({1, 1, 1}, {64, 1, 1})
        end
        kernel = certificate ? "qwen4_q6k_top1_certified" : "qwen4_q6k_top1_tiles_batch_f32"
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(kernel, SOURCE))
        bind_projection(encoder, weights, mixed)
        if certificate
          encoder.set_buffer(certificate, 7, ML::Metal::BufferAccess::ReadWrite, offset: REJECT_OFFSET)
          encoder.set_buffer(certificate, 8, offset: SCORE_OFFSET)
        end
        encoder.dispatch_threadgroups({@tiles, tokens, 1}, {64, 1, 1})

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen35_top1_reduce_tiles_batch", SOURCE))
        encoder.set_buffer(@tile_values, 0)
        encoder.set_buffer(@tile_ids, 1)
        encoder.set_buffer(@ids, 2, ML::Metal::BufferAccess::Write)
        encoder.set_buffer(@values, 3, ML::Metal::BufferAccess::Write)
        encoder.set_value(@tiles.to_u32, 4)
        encoder.dispatch_threadgroups({tokens, 1, 1}, {256, 1, 1})
      end

      private def bind_projection(encoder : ML::Metal::ComputeEncoder, weights : View, mixed : View) : Nil
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset)
        encoder.set_buffer(mixed.buffer, 1, offset: mixed.offset)
        encoder.set_buffer(@tile_values, 2, ML::Metal::BufferAccess::Write)
        encoder.set_buffer(@tile_ids, 3, ML::Metal::BufferAccess::Write)
        encoder.set_value(@hidden.to_u32, 4)
        encoder.set_value(@vocab.to_u32, 5)
        encoder.set_value(@tiles.to_u32, 6)
      end

      def prime_verification(proposal : Int32) : Nil
        unless (certificate = @certificate) && !@buffers.empty? && proposal.in?(0...@vocab)
          raise ArgumentError.new("Invalid Qwen4 verification proposal")
        end
        bytes = certificate.contents.as(UInt8*)
        (bytes + PROPOSAL_OFFSET).as(UInt32*).value = proposal.to_u32
        (bytes + REJECT_OFFSET).as(UInt32*).value = 0_u32
        (bytes + SCORE_OFFSET).as(Float32*).value = Float32::INFINITY
      end

      def verification_rejected? : Bool
        @verifying && !@buffers.empty? &&
          (@certificate.not_nil!.contents.as(UInt8*) + REJECT_OFFSET).as(UInt32*).value != 0
      end

      def read(slot : Int32) : Int32
        unless !@buffers.empty? && slot.in?(0...@capacity)
          raise ArgumentError.new("Invalid Qwen4 greedy head result slot")
        end
        if slot == 1 && verification_rejected?
          raise IO::Error.new("Qwen4 skipped the draft continuation score")
        end
        id = @ids.contents.as(UInt32*)[slot]
        unless id < @vocab && @values.contents.as(Float32*)[slot].finite?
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
