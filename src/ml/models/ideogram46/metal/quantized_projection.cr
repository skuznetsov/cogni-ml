{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../../qwen4/metal/expert_projection"

  module ML::Ideogram46::Metal
    # The input contains BF16-valued activations in FP32 storage. The BF16
    # output option casts the accumulator as it is written by the projection.
    module QuantizedProjection
      alias View = ML::GGUF::Qwen4::Metal::ExpertProjection::View

      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/quantized_projection.metal") }}
      private W64_SOURCE = SOURCE + {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/nf4_w64.metal") }}
      private WIDE_SOURCE = "#define IDEOGRAM46_NF4_WIDE_TILE 1\n" + SOURCE
      private TILE           = 32
      private TOKEN_TILE     = 64
      private NF4_BLOCK_SIZE = 64

      def self.encode_fp8(encoder : ML::Metal::ComputeEncoder, weights : View, scales : View,
                          input : View, output : View, in_dim : Int32, out_dim : Int32, tokens : Int32,
                          *, bf16_output : Bool = false) : Nil
        encode(encoder, weights, scales, input, output, in_dim, out_dim, tokens, nil, bf16_output)
      end

      def self.encode_nf4(encoder : ML::Metal::ComputeEncoder, weights : View, scales : View, codebook : View,
                          input : View, output : View, in_dim : Int32, out_dim : Int32, tokens : Int32,
                          *, bf16_output : Bool = false, long_projections : Bool = false) : Nil
        encode(encoder, weights, scales, input, output, in_dim, out_dim, tokens, codebook, bf16_output, long_projections)
      end

      private def self.encode(encoder : ML::Metal::ComputeEncoder, weights : View, scales : View,
                              input : View, output : View, in_dim : Int32, out_dim : Int32, tokens : Int32,
                              codebook : View?, bf16_output : Bool, long_projections : Bool = false) : Nil
        alignment = codebook ? NF4_BLOCK_SIZE : TILE
        unless in_dim > 0 && in_dim % alignment == 0 && out_dim > 0 && tokens > 0
          raise ArgumentError.new("Invalid Ideogram quantized projection dimensions")
        end
        elements = in_dim.to_i64 * out_dim
        weight_bytes = codebook ? elements // 2 : elements
        scale_elements = codebook ? elements // NF4_BLOCK_SIZE : out_dim.to_i64
        scale_bytes = scale_elements * sizeof(Float32)
        codebook_bytes = 16_i64 * sizeof(Float32)
        input_bytes = in_dim.to_i64 * tokens * sizeof(Float32)
        output_bytes = out_dim.to_i64 * tokens * (bf16_output ? sizeof(UInt16) : sizeof(Float32))
        weights.validate!(weight_bytes, "Ideogram quantized weights")
        scales.validate!(scale_bytes, "Ideogram quantized scales")
        input.validate!(input_bytes, "Ideogram projection input")
        output.validate!(output_bytes, "Ideogram projection output")
        codebook.try &.validate!(codebook_bytes, "Ideogram NF4 codebook")
        if output.overlaps?(output_bytes, weights, weight_bytes) ||
           output.overlaps?(output_bytes, scales, scale_bytes) ||
           output.overlaps?(output_bytes, input, input_bytes) ||
           (codebook && output.overlaps?(output_bytes, codebook, codebook_bytes))
          raise ArgumentError.new("Ideogram quantized projection output overlaps a read view")
        end

        kernel = codebook ? "ideogram46_nf4_projection" : "ideogram46_fp8_projection"
        out_tile = TILE
        token_tile = TOKEN_TILE
        threads = 128
        source = SOURCE
        long_shape = long_projections && (4097..4608).includes?(tokens) &&
                     ((in_dim == 4608 && out_dim == 13824 && bf16_output) ||
                      (in_dim == 4608 && out_dim == 4608 && !bf16_output) ||
                      (in_dim == 4608 && out_dim == 12288 && !bf16_output) ||
                      (in_dim == 12288 && out_dim == 4608 && !bf16_output))
        if codebook && out_dim % TILE == 0 && ((1024..1536).includes?(tokens) || long_shape) &&
           ENV["IDEOGRAM46_NF4_CONTIGUOUS_FRAGMENTS"]? == "1" && ML::Metal::Device.instance.name == "Apple M2 Max"
          kernel += "_contiguous"
          if ENV["IDEOGRAM46_NF4_WIDE"]? == "1" && ((1089..1152).includes?(tokens) || long_shape) &&
             in_dim == 4608 && out_dim == (bf16_output ? 13824 : 12288)
            kernel += "_wide"
            token_tile = 128
            threads = 256
            source = WIDE_SOURCE
          end
        end
        # QKV's BF16 output and w2's FP32 output have different baseline tiles.
        # The weight width is a multiple of 64 on both admitted shapes.
        w64_shape = if bf16_output
                      in_dim == 4608 && out_dim == 13824
                    else
                      in_dim == 12288 && out_dim == 4608
                    end
        w64 = codebook && w64_shape && ((1089..1152).includes?(tokens) || long_shape) &&
              ENV["IDEOGRAM46_NF4_CONTIGUOUS_FRAGMENTS"]? == "1" &&
              ENV["IDEOGRAM46_NF4_WIDE"]? == "1" &&
              ENV["IDEOGRAM46_NF4_W64"]? != "0" &&
              ML::Metal::Device.instance.name == "Apple M2 Max"
        if w64
          kernel = bf16_output ? "ideogram46_nf4_w64_m64_bf16" : "ideogram46_nf4_w64_m64_f32"
          out_tile = token_tile = 64
          threads = 256
          source = W64_SOURCE
        elsif bf16_output
          kernel += "_bf16"
        end
        pipeline = ML::Metal::PipelineCache.get_or_compile(kernel, source)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= threads
          raise "Unsupported Metal SIMD layout for Ideogram quantized projection"
        end
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset, length: weight_bytes)
        encoder.set_buffer(scales.buffer, 1, offset: scales.offset, length: scale_bytes)
        encoder.set_buffer(input.buffer, 2, offset: input.offset, length: input_bytes)
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset, length: output_bytes)
        encoder.set_value(in_dim.to_u32, 4)
        encoder.set_value(out_dim.to_u32, 5)
        encoder.set_value(tokens.to_u32, 6)
        if codebook
          encoder.set_buffer(codebook.buffer, 7, offset: codebook.offset, length: codebook_bytes)
        end
        encoder.dispatch_threadgroups({(out_dim - 1) // out_tile + 1, (tokens - 1) // token_tile + 1, 1}, {threads, 1, 1})
      end
    end
  end
{% end %}
