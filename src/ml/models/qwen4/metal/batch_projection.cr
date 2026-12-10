require "../../../formats/gguf/reader"
require "./expert_projection"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../../../metal/dispatch"

  module ML::GGUF::Qwen4::Metal
    # Dense token-major projections with weight reuse. Wide batches share a
    # matrix tile, while short batches use SIMD kernels for supported shapes.
    module BatchProjection
      MAX_TOKENS = ExpertProjection::MAX_TOKENS
      FAST_PREFILL_MIN_TOKENS = 32
      SIMD_WIDTH = 32
      OUTPUTS_PER_GROUP = 4
      TOKENS_PER_GROUP = 4
      THREADS_PER_GROUP = SIMD_WIDTH * OUTPUTS_PER_GROUP

      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/batch_projection.metal") }} +
                       {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/batch_q8.metal") }} +
                       {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/batch_matrix.metal") }} +
                       {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/batch_matrix_blocked.metal") }}
      private MATRIX_TILE = 32
      private BLOCKED_MATRIX_CHANNELS = 64
      private WIDE_MATRIX_TILE_TOKENS = 64
      private WIDE_MATRIX_BATCH_TOKENS = {1536, 2048}
      private BLOCKED_PARTIAL_MIN_TOKENS = 352
      private Q8_VECTOR_MAX_TOKENS = 15
      private Q8_VECTOR_OUTPUTS_PER_GROUP = 16

      def self.encode_mhc_up_mix(encoder : ML::Metal::ComputeEncoder,
                                 weights : ExpertProjection::View, input : ExpertProjection::View,
                                 normalized : ExpertProjection::View, output : ExpertProjection::View) : Bool
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_q6k_up_mix_w2", SOURCE)
        return false unless pipeline.thread_execution_width == SIMD_WIDTH &&
                            pipeline.max_total_threads_per_threadgroup >= THREADS_PER_GROUP

        weight_bytes = dense_weight_bytes(TensorType::Q6_K, 256, 8192)
        input_bytes = 2_i64 * 256 * sizeof(Float32)
        normalized_bytes = 2_i64 * 8192 * sizeof(Float32)
        output_bytes = 2_i64 * 2048 * sizeof(Float32)
        weights.validate!(weight_bytes, "mHC up weights")
        input.validate!(input_bytes, "mHC up input")
        normalized.validate!(normalized_bytes, "mHC normalized streams")
        output.validate!(output_bytes, "mHC mixed output")
        if output.overlaps?(output_bytes, weights, weight_bytes) ||
           output.overlaps?(output_bytes, input, input_bytes) ||
           output.overlaps?(output_bytes, normalized, normalized_bytes)
          raise ArgumentError.new("mHC mixed output must not overlap a read view")
        end
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset, length: weight_bytes)
        encoder.set_buffer(input.buffer, 1, offset: input.offset, length: input_bytes)
        encoder.set_buffer(normalized.buffer, 2, offset: normalized.offset, length: normalized_bytes)
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset, length: output_bytes)
        encoder.dispatch_threadgroups({1024, 1, 1}, {THREADS_PER_GROUP, 1, 1})
        true
      end

      def self.encode(encoder : ML::Metal::ComputeEncoder, type : TensorType,
                     weights : ExpertProjection::View, input : ExpertProjection::View,
                     output : ExpertProjection::View, in_dim : Int32, out_dim : Int32,
                     tokens : Int32) : Bool
        return false unless tokens.in?(1..MAX_TOKENS) && in_dim > 0 && out_dim > 0
        return false if tokens == 1 && !type.q8_0?
        return false unless in_dim % type.block_elements == 0
        tile_rows = OUTPUTS_PER_GROUP
        tile_tokens = TOKENS_PER_GROUP
        full_tiles = tokens % MATRIX_TILE == 0
        wide_rows = tokens.in?(WIDE_MATRIX_BATCH_TOKENS) && in_dim >= 256 &&
                    out_dim % BLOCKED_MATRIX_CHANNELS == 0 &&
                    ML::Metal::Device.instance.max_threads_per_threadgroup >= 2 * THREADS_PER_GROUP
        blocked_kernel = if (full_tiles || tokens >= BLOCKED_PARTIAL_MIN_TOKENS) && in_dim % MATRIX_TILE == 0
                           if out_dim % BLOCKED_MATRIX_CHANNELS == 0
                             blocked_matrix_kernel(type, wide_rows)
                           elsif full_tiles && type.q8_0? && in_dim == 8192 && out_dim == 260
                             "qwen4_q8_blocked_w64_mhc_down_fp32"
                           end
                         end
        kernel_name = if blocked_kernel
                        tile_rows = BLOCKED_MATRIX_CHANNELS
                        tile_tokens = wide_rows ? WIDE_MATRIX_TILE_TOKENS : MATRIX_TILE
                        blocked_kernel
                      elsif tokens >= 16 && out_dim > 1 && in_dim % MATRIX_TILE == 0 && matrix_type?(type)
                        tile_rows = tile_tokens = MATRIX_TILE
                        "qwen4_dense_matrix_projection"
                      elsif type.q8_0? && tokens <= 2 && in_dim == 8192 && out_dim == 260
                        "qwen4_mhc_down_split"
                      elsif type.q8_0? && tokens <= Q8_VECTOR_MAX_TOKENS
                        tile_rows = Q8_VECTOR_OUTPUTS_PER_GROUP
                        "qwen4_dense_batch_projection_q8_nr4"
                      elsif type.q8_0?
                        "qwen4_dense_batch_projection_q8"
                      elsif type.q6_k? && in_dim == 256 && tokens == 2
                        if out_dim == 8192
                          tile_rows = 2 * OUTPUTS_PER_GROUP
                          "qwen4_dense_batch_projection_q6k_pair_rows"
                        else
                          "qwen4_dense_batch_projection_q6k_pair"
                        end
                      elsif type.q6_k? && in_dim == 256 && tokens <= 4
                        "qwen4_dense_batch_projection_q6k"
                      elsif type.bf16? && tokens == 2 && in_dim == 2048 && out_dim.in?({2048, 8192})
                        "qwen4_dense_bf16_pair_2048"
                      elsif type.bf16?
                        "qwen4_dense_batch_projection_bf16"
                      else
                        return false
                      end

        weight_bytes = dense_weight_bytes(type, in_dim, out_dim)
        input_stride = in_dim.to_i64 * sizeof(Float32)
        output_stride = out_dim.to_i64 * sizeof(Float32)
        input_bytes = input_stride * tokens
        output_bytes = output_stride * tokens
        weights.validate!(weight_bytes, "batch projection weights")
        input.validate!(input_bytes, "batch projection input")
        output.validate!(output_bytes, "batch projection output")

        if output.overlaps?(output_bytes, weights, weight_bytes) ||
           output.overlaps?(output_bytes, input, input_bytes)
          raise ArgumentError.new("Qwen4 batch projection output must not overlap a read view")
        end

        if blocked_kernel && !full_tiles
          # The general matrix kernel needs at least 16 rows. Keep one
          # extra full tile with a short remainder so the tail uses MMA.
          prefix = (tokens - 16) // MATRIX_TILE * MATRIX_TILE
          tail = tokens - prefix
          dispatch(encoder, type, blocked_kernel, weights, input, output, in_dim, out_dim, prefix,
            tile_rows, tile_tokens, weight_bytes, blocked: true)
          tail_input = ExpertProjection::View.new(input.buffer, input.offset + input_stride * prefix, input_stride * tail)
          tail_output = ExpertProjection::View.new(output.buffer, output.offset + output_stride * prefix, output_stride * tail)
          dispatch(encoder, type, "qwen4_dense_matrix_projection", weights, tail_input, tail_output,
            in_dim, out_dim, tail, MATRIX_TILE, MATRIX_TILE, weight_bytes, blocked: false)
        else
          dispatch(encoder, type, kernel_name, weights, input, output, in_dim, out_dim, tokens,
            tile_rows, tile_tokens, weight_bytes, blocked: !blocked_kernel.nil?)
        end
        true
      end

      def self.encode_mhc_down_prepared(encoder : ML::Metal::ComputeEncoder, weights : ExpertProjection::View,
                                       input : ExpertProjection::View, prepared : ExpertProjection::View,
                                       inject : ExpertProjection::View, tokens : Int32, *,
                                       normalization : {ExpertProjection::View, ExpertProjection::View, Float32}? = nil) : Bool
        return false unless tokens.in?(1..2) && (!normalization || tokens == 2)
        kernel = normalization ? "qwen4_mhc_down_w2_normalized" : "qwen4_mhc_down_split_prepared"
        pipeline = ML::Metal::PipelineCache.get_or_compile(kernel, SOURCE)
        return false unless pipeline.thread_execution_width == SIMD_WIDTH &&
                            pipeline.max_total_threads_per_threadgroup >= THREADS_PER_GROUP

        weight_bytes = dense_weight_bytes(TensorType::Q8_0, 8192, 260)
        weights.validate!(weight_bytes, "mHC down/injection weights")
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset, length: weight_bytes)
        input_bytes = tokens.to_i64 * 8192 * sizeof(Float32)
        access = normalization ? ML::Metal::BufferAccess::Write : ML::Metal::BufferAccess::Read
        encoder.set_buffer(input.buffer, 1, access, offset: input.offset, length: input_bytes)
        encoder.set_buffer(prepared.buffer, 2, ML::Metal::BufferAccess::Write,
          offset: prepared.offset, length: tokens.to_i64 * 256 * sizeof(Float32))
        encoder.set_buffer(inject.buffer, 3, ML::Metal::BufferAccess::Write,
          offset: inject.offset, length: tokens.to_i64 * 4 * sizeof(Float32))
        encoder.set_value(tokens.to_u32, 4)
        if normalization
          streams, gamma, epsilon = normalization
          encoder.set_buffer(streams.buffer, 5, offset: streams.offset, length: input_bytes)
          encoder.set_buffer(gamma.buffer, 6, offset: gamma.offset, length: 8192_i64 * sizeof(Float32))
          encoder.set_value(epsilon, 7)
        end
        encoder.dispatch_threadgroups({65, 1, 1}, {THREADS_PER_GROUP, 1, 1})
        true
      end

      private def self.dispatch(encoder : ML::Metal::ComputeEncoder, type : TensorType, kernel_name : String,
                                weights : ExpertProjection::View, input : ExpertProjection::View,
                                output : ExpertProjection::View, in_dim : Int32, out_dim : Int32, tokens : Int32,
                                tile_rows : Int32, tile_tokens : Int32, weight_bytes : Int64, *, blocked : Bool) : Nil
        threads = tile_tokens == WIDE_MATRIX_TILE_TOKENS ? 2 * THREADS_PER_GROUP : THREADS_PER_GROUP
        pipeline = ML::Metal::PipelineCache.get_or_compile(kernel_name, SOURCE)
        if threads > THREADS_PER_GROUP && pipeline.max_total_threads_per_threadgroup < threads
          pipeline = ML::Metal::PipelineCache.get_or_compile(blocked_matrix_kernel(type, false).not_nil!, SOURCE)
          threads = THREADS_PER_GROUP
          tile_tokens = MATRIX_TILE
        end
        unless pipeline.thread_execution_width == SIMD_WIDTH &&
               pipeline.max_total_threads_per_threadgroup >= threads
          raise "Unsupported Metal SIMD layout for Qwen4 batch projection"
        end

        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset, length: weight_bytes)
        encoder.set_buffer(input.buffer, 1, offset: input.offset, length: tokens.to_i64 * in_dim * sizeof(Float32))
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write,
          offset: output.offset, length: tokens.to_i64 * out_dim * sizeof(Float32))
        encoder.set_value(in_dim.to_u32, 3)
        encoder.set_value(out_dim.to_u32, 4)
        unless blocked
          encoder.set_value(tokens.to_u32, 5)
          encoder.set_value(matrix_format(type), 6) if tile_rows == MATRIX_TILE
        end
        encoder.dispatch_threadgroups(
          {(out_dim - 1) // tile_rows + 1,
           (tokens - 1) // tile_tokens + 1, 1},
          {threads, 1, 1}
        )
      end

      private def self.blocked_matrix_kernel(type : TensorType, wide_rows : Bool) : String?
        format = case type
                 when .f32?  then "f32"
                 when .bf16? then "bf16"
                 when .q8_0? then "q8"
                 when .q5_k? then "q5k"
                 when .q6_k? then "q6k"
                 end
        return unless format
        suffix = wide_rows ? "m64_fp32" : "fp32"
        "qwen4_#{format}_blocked_w64_#{suffix}"
      end

      private def self.matrix_type?(type : TensorType) : Bool
        type.f32? || type.bf16? || type.q8_0? || type.q5_k? || type.q6_k?
      end

      private def self.matrix_format(type : TensorType) : UInt32
        case type
        when .f32?  then 0_u32
        when .bf16? then 1_u32
        when .q8_0? then 2_u32
        when .q5_k? then 3_u32
        when .q6_k? then 4_u32
        else             raise ArgumentError.new("Unsupported Qwen4 batch projection format #{type}")
        end
      end

      private def self.dense_weight_bytes(type : TensorType, in_dim : Int32, out_dim : Int32) : Int64
        row_bytes = (in_dim.to_i64 // type.block_elements) * type.block_bytes
        if row_bytes <= 0 || out_dim.to_i64 > Int64::MAX // row_bytes
          raise ArgumentError.new("Qwen4 batch projection weight size exceeds Int64")
        end
        row_bytes * out_dim
      end
    end
  end
{% end %}
