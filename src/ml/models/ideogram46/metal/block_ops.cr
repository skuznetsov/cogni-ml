{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "./quantized_projection"

  module ML::Ideogram46::Metal
    # Float32 activation buffers carry BF16-rounded model values between ops.
    # The modulation vector has one row shared by all tokens, as in T2I.
    module BlockOps
      alias View = QuantizedProjection::View

      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/block_ops.metal") }}
      private THREADS = 256

      def self.normalize_scale(encoder : ML::Metal::ComputeEncoder, input : View, gamma : View,
                               scale : View, output : View, tokens : Int32, dim : Int32) : Nil
        encode_norm(encoder, input, gamma, scale, nil, output, tokens, dim)
      end

      def self.normalize_residual(encoder : ML::Metal::ComputeEncoder, input : View, gamma : View,
                                  gate : View, residual : View, output : View,
                                  tokens : Int32, dim : Int32) : Nil
        encode_norm(encoder, input, gamma, gate, residual, output, tokens, dim)
      end

      def self.swiglu(encoder : ML::Metal::ComputeEncoder, gate : View, up : View,
                      output : View, count : Int32) : Nil
        raise ArgumentError.new("Invalid Ideogram SwiGLU size") if count <= 0
        bytes = count.to_i64 * sizeof(Float32)
        output.validate!(bytes, "Ideogram SwiGLU output")
        check_operand!(output, bytes, gate, bytes, "SwiGLU gate")
        check_operand!(output, bytes, up, bytes, "SwiGLU up")
        encoder.set_pipeline(pipeline("ideogram46_swiglu"))
        encoder.set_buffer(gate.buffer, 0, offset: gate.offset, length: bytes)
        encoder.set_buffer(up.buffer, 1, offset: up.offset, length: bytes)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset, length: bytes)
        encoder.set_value(count.to_u32, 3)
        encoder.dispatch_1d(count, THREADS)
      end

      def self.round_activation(encoder : ML::Metal::ComputeEncoder, activation : View, count : Int32) : Nil
        raise ArgumentError.new("Invalid Ideogram activation size") if count <= 0
        bytes = count.to_i64 * sizeof(Float32)
        activation.validate!(bytes, "Ideogram activation")
        encoder.set_pipeline(pipeline("ideogram46_round_activation"))
        encoder.set_buffer(activation.buffer, 0, ML::Metal::BufferAccess::ReadWrite, offset: activation.offset, length: bytes)
        encoder.set_value(count.to_u32, 1)
        encoder.dispatch_1d(count, THREADS)
      end

      # The packed GEMM accumulates in F32. Add the checkpoint's BF16 bias
      # before rounding the combined result to the model's activation dtype.
      def self.add_bias(encoder : ML::Metal::ComputeEncoder, activation : View, bias : View,
                        rows : Int32, dim : Int32) : Nil
        unless rows > 0 && dim > 0 && (count = rows.to_i64 * dim) <= Int32::MAX
          raise ArgumentError.new("Invalid Ideogram bias shape")
        end
        bytes = count * sizeof(Float32)
        bias_bytes = dim.to_i64 * sizeof(UInt16)
        activation.validate!(bytes, "Ideogram activation")
        check_operand!(activation, bytes, bias, bias_bytes, "projection bias")
        encoder.set_pipeline(pipeline("ideogram46_add_bias"))
        encoder.set_buffer(activation.buffer, 0, ML::Metal::BufferAccess::ReadWrite, offset: activation.offset, length: bytes)
        encoder.set_buffer(bias.buffer, 1, offset: bias.offset, length: bias_bytes)
        encoder.set_value(count.to_u32, 2)
        encoder.set_value(dim.to_u32, 3)
        encoder.dispatch_1d(count.to_i32, THREADS)
      end

      private def self.encode_norm(encoder : ML::Metal::ComputeEncoder, input : View, gamma : View,
                                   modulation : View, residual : View?, output : View,
                                   tokens : Int32, dim : Int32) : Nil
        unless tokens > 0 && dim > 0 && (count = tokens.to_i64 * dim) <= Int32::MAX
          raise ArgumentError.new("Invalid Ideogram RMSNorm shape")
        end
        bytes = count * sizeof(Float32)
        gamma_bytes = dim.to_i64 * sizeof(UInt16)
        modulation_bytes = dim.to_i64 * sizeof(Float32)
        output.validate!(bytes, "Ideogram RMSNorm output")
        check_operand!(output, bytes, input, bytes, "RMSNorm input")
        check_operand!(output, bytes, gamma, gamma_bytes, "RMSNorm BF16 weight")
        check_operand!(output, bytes, modulation, modulation_bytes, "RMSNorm modulation")
        if residual
          check_operand!(output, bytes, residual, bytes, "RMSNorm residual")
        end
        name = residual ? "ideogram46_norm_residual" : "ideogram46_norm_scale"
        encoder.set_pipeline(pipeline(name))
        encoder.set_buffer(input.buffer, 0, offset: input.offset, length: bytes)
        encoder.set_buffer(gamma.buffer, 1, offset: gamma.offset, length: gamma_bytes)
        encoder.set_buffer(modulation.buffer, 2, offset: modulation.offset, length: modulation_bytes)
        if residual
          encoder.set_buffer(residual.buffer, 3, offset: residual.offset, length: bytes)
        end
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write, offset: output.offset, length: bytes)
        encoder.set_value(dim.to_u32, 5)
        encoder.dispatch_threadgroups({tokens, 1, 1}, {THREADS, 1, 1})
      end

      private def self.check_operand!(output : View, output_bytes : Int64, input : View,
                                      input_bytes : Int64, name : String) : Nil
        input.validate!(input_bytes, "Ideogram #{name}")
        if output.overlaps?(output_bytes, input, input_bytes)
          raise ArgumentError.new("Ideogram output overlaps #{name}")
        end
      end

      private def self.pipeline(name : String) : ML::Metal::ComputePipeline
        pipeline = ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= THREADS
          raise "Unsupported Metal SIMD layout for Ideogram block operations"
        end
        pipeline
      end
    end
  end
{% end %}
