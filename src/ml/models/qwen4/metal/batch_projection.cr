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
      private BLOCKED_PARTIAL_MIN_TOKENS = 384
      private Q8_VECTOR_MAX_TOKENS = 15
      private Q8_VECTOR_OUTPUTS_PER_GROUP = 16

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
        blocked_kernel = if (full_tiles || tokens >= BLOCKED_PARTIAL_MIN_TOKENS) && in_dim % MATRIX_TILE == 0
                           if out_dim % BLOCKED_MATRIX_CHANNELS == 0
                             blocked_matrix_kernel(type)
                           elsif full_tiles && type.q8_0? && in_dim == 8192 && out_dim == 260
                             "qwen4_q8_blocked_w64_mhc_down_fp32"
                           end
                         end
        kernel_name = if blocked_kernel
                        tile_rows = BLOCKED_MATRIX_CHANNELS
                        tile_tokens = MATRIX_TILE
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
                        "qwen4_dense_batch_projection_q6k_pair"
                      elsif type.q6_k? && in_dim == 256 && tokens <= 4
                        "qwen4_dense_batch_projection_q6k"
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

      private def self.dispatch(encoder : ML::Metal::ComputeEncoder, type : TensorType, kernel_name : String,
                                weights : ExpertProjection::View, input : ExpertProjection::View,
                                output : ExpertProjection::View, in_dim : Int32, out_dim : Int32, tokens : Int32,
                                tile_rows : Int32, tile_tokens : Int32, weight_bytes : Int64, *, blocked : Bool) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile(kernel_name, SOURCE)
        unless pipeline.thread_execution_width == SIMD_WIDTH &&
               pipeline.max_total_threads_per_threadgroup >= THREADS_PER_GROUP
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
          {THREADS_PER_GROUP, 1, 1}
        )
      end

      private def self.blocked_matrix_kernel(type : TensorType) : String?
        case type
        when .f32?  then "qwen4_f32_blocked_w64_fp32"
        when .bf16? then "qwen4_bf16_blocked_w64_fp32"
        when .q8_0? then "qwen4_q8_blocked_w64_fp32"
        when .q5_k? then "qwen4_q5k_blocked_w64_fp32"
        when .q6_k? then "qwen4_q6k_blocked_w64_fp32"
        end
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
