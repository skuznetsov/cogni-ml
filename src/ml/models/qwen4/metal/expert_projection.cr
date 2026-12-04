require "../../../formats/gguf/reader"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../../../metal/dispatch"

  module ML::GGUF::Qwen4::Metal
    # A quantized expert tensor in GGUF order [in_dim, out_dim, expert_count].
    # Encodes one FP32 projection per selected route into caller-owned buffers.
    struct ExpertProjection
      record View, buffer : ML::MetalBuffer, offset : Int64 = 0_i64, length : Int64? = nil do
        def validate!(bytes : Int64, label : String) : Nil
          unless buffer.valid? && 0 <= offset <= buffer.size && offset % 4 == 0 &&
                 0 <= bytes <= buffer.size - offset && (!length || bytes <= length.not_nil! <= buffer.size - offset)
            raise ArgumentError.new("Invalid Qwen4 #{label} view")
          end
        end

        # Both ranges must have passed validate! before checking aliasing.
        def overlaps?(bytes : Int64, other : View, other_bytes : Int64) : Bool
          buffer == other.buffer && offset < other.offset + other_bytes && other.offset < offset + bytes
        end
      end
      private IQ4_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/iq4_xs_expert_projection.metal") }}
      private Q4_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/q4_k_expert_projection.metal") }}
      private SIMD_WIDTH = 32
      private OUTPUTS_PER_GROUP = 4
      MAX_EXPERTS = 256
      MAX_ROUTES_PER_TOKEN = 8
      MAX_TOKENS = 128

      @blocks_per_row : Int32
      @bytes_per_expert : Int64
      getter weight_bytes : Int64
      @kernel : String
      @source : String

      def initialize(@in_dim : Int32, @out_dim : Int32, @expert_count : Int32, *, type : TensorType = :iq4_xs)
        @kernel, @source = case type
                  when .iq4_xs? then {"qwen4_iq4_xs_expert_projection", IQ4_SOURCE}
                  when .q4_k?   then {"qwen4_q4_k_expert_projection", Q4_SOURCE}
                  else
                    raise ArgumentError.new("Unsupported Qwen4 expert quantization #{type}")
                  end
        block_elements = type.block_elements
        unless @in_dim > 0 && @in_dim % block_elements == 0 && @out_dim > 0 && @expert_count.in?(1..MAX_EXPERTS)
          raise ArgumentError.new("Invalid Qwen4 expert tensor dimensions")
        end

        @blocks_per_row = @in_dim // block_elements
        @bytes_per_expert = @blocks_per_row.to_i64 * type.block_bytes * @out_dim
        if @bytes_per_expert > Int64::MAX // @expert_count
          raise ArgumentError.new("Qwen4 expert weights exceed Int64")
        end
        @weight_bytes = @bytes_per_expert * @expert_count
      end

      # Return the active prefix size for a compact expert tensor. Compact
      # staging contains one slice for each unique expert used by a token batch.
      def weight_bytes(experts : Int32) : Int64
        unless experts.in?(1..@expert_count)
          raise ArgumentError.new("Qwen4 compact expert count exceeds the tensor capacity")
        end
        @bytes_per_expert * experts
      end

      # IDs and outputs follow flattened [token, rank] order. Input has one
      # row per token for up/gate projections and one per route for down.
      # Invalid device-supplied IDs produce a NaN row without reading weights.
      # The caller owns all resources through command completion and must
      # avoid aliasing through distinct Metal buffers that wrap the same memory.
      def encode(encoder : ML::Metal::ComputeEncoder, weights : View, input : View,
                 expert_ids : View, output : View, tokens : Int32, routes_per_token : Int32,
                 *, input_per_route : Bool = false, compact_experts : Int32? = nil) : Nil
        unless tokens.in?(1..MAX_TOKENS) && routes_per_token.in?(1..MAX_ROUTES_PER_TOKEN)
          raise ArgumentError.new("Qwen4 expert route count exceeds the dispatch bounds")
        end
        active_experts = compact_experts || @expert_count
        active_weight_bytes = weight_bytes(active_experts)

        routes = tokens * routes_per_token
        input_rows = input_per_route ? routes : tokens
        input_bytes = input_rows.to_i64 * @in_dim * sizeof(Float32)
        ids_bytes = routes.to_i64 * sizeof(UInt32)
        output_bytes = routes.to_i64 * @out_dim * sizeof(Float32)
        weights.validate!(active_weight_bytes, "expert weights")
        input.validate!(input_bytes, "expert input")
        expert_ids.validate!(ids_bytes, "expert IDs")
        output.validate!(output_bytes, "expert output")

        { {weights, active_weight_bytes}, {input, input_bytes}, {expert_ids, ids_bytes} }.each do |read_view, read_bytes|
          if output.overlaps?(output_bytes, read_view, read_bytes)
            raise ArgumentError.new("Qwen4 expert output must not overlap a read view")
          end
        end

        pipeline = ML::Metal::PipelineCache.get_or_compile(@kernel, @source)
        threads = SIMD_WIDTH * OUTPUTS_PER_GROUP
        unless pipeline.thread_execution_width == SIMD_WIDTH && pipeline.max_total_threads_per_threadgroup >= threads
          raise "Unsupported Metal SIMD layout for Qwen4 expert projection"
        end

        routes_per_input = input_per_route ? 1 : routes_per_token
        params = StaticArray[@blocks_per_row.to_u32, @out_dim.to_u32, active_experts.to_u32, routes_per_input.to_u32]
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset, length: active_weight_bytes)
        encoder.set_buffer(input.buffer, 1, offset: input.offset, length: input_bytes)
        encoder.set_buffer(expert_ids.buffer, 2, offset: expert_ids.offset, length: ids_bytes)
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset, length: output_bytes)
        encoder.set_bytes(params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 4)), 4)
        output_groups = (@out_dim - 1) // OUTPUTS_PER_GROUP + 1
        encoder.dispatch_threadgroups({output_groups, routes, 1}, {threads, 1, 1})
      end

    end
  end
{% end %}
