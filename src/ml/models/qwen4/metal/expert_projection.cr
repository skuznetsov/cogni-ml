require "../../../formats/gguf/reader"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../../../metal/dispatch"

  module ML::GGUF::Qwen4::Metal
    # An IQ4_XS expert tensor in GGUF order [in_dim, out_dim, expert_count].
    # Encodes one FP32 projection per selected route into caller-owned buffers.
    struct ExpertProjection
      record View, buffer : ML::MetalBuffer, offset : Int64 = 0_i64

      private WEIGHT_TYPE = TensorType::IQ4_XS
      private KERNEL = "qwen4_iq4_xs_expert_projection"
      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/iq4_xs_expert_projection.metal") }}
      private SIMD_WIDTH = 32
      private OUTPUTS_PER_GROUP = 4
      private MAX_EXPERTS = 256
      private MAX_ROUTES_PER_TOKEN = 8
      private MAX_TOKENS = 128

      @blocks_per_row : Int32
      @weight_bytes : Int64

      def initialize(@in_dim : Int32, @out_dim : Int32, @expert_count : Int32)
        block_elements = WEIGHT_TYPE.block_elements
        unless @in_dim > 0 && @in_dim % block_elements == 0 && @out_dim > 0 && @expert_count.in?(1..MAX_EXPERTS)
          raise ArgumentError.new("Invalid Qwen4 IQ4_XS expert tensor dimensions")
        end

        @blocks_per_row = @in_dim // block_elements
        expert_bytes = @blocks_per_row.to_i64 * WEIGHT_TYPE.block_bytes * @out_dim
        if expert_bytes > Int64::MAX // @expert_count
          raise ArgumentError.new("Qwen4 IQ4_XS expert weights exceed Int64")
        end
        @weight_bytes = expert_bytes * @expert_count
      end

      # IDs and outputs follow flattened [token, rank] order. Input has one
      # row per token for up/gate projections and one per route for down.
      # Invalid device-supplied IDs produce a NaN row without reading weights.
      # The caller owns all resources through command completion and must
      # avoid aliasing through distinct Metal buffers that wrap the same memory.
      def encode(encoder : ML::Metal::ComputeEncoder, weights : View, input : View,
                 expert_ids : View, output : View, tokens : Int32, routes_per_token : Int32,
                 *, input_per_route : Bool = false) : Nil
        unless tokens.in?(1..MAX_TOKENS) && routes_per_token.in?(1..MAX_ROUTES_PER_TOKEN)
          raise ArgumentError.new("Qwen4 IQ4_XS route count exceeds the dispatch bounds")
        end

        routes = tokens * routes_per_token
        input_rows = input_per_route ? routes : tokens
        input_bytes = input_rows.to_i64 * @in_dim * sizeof(Float32)
        ids_bytes = routes.to_i64 * sizeof(UInt32)
        output_bytes = routes.to_i64 * @out_dim * sizeof(Float32)
        validate_view!(weights, @weight_bytes, "weights")
        validate_view!(input, input_bytes, "input")
        validate_view!(expert_ids, ids_bytes, "expert IDs")
        validate_view!(output, output_bytes, "output")

        { {weights, @weight_bytes}, {input, input_bytes}, {expert_ids, ids_bytes} }.each do |read_view, read_bytes|
          if output.buffer == read_view.buffer && output.offset < read_view.offset + read_bytes &&
             read_view.offset < output.offset + output_bytes
            raise ArgumentError.new("Qwen4 IQ4_XS output must not overlap a read view")
          end
        end

        pipeline = ML::Metal::PipelineCache.get_or_compile(KERNEL, SOURCE)
        threads = SIMD_WIDTH * OUTPUTS_PER_GROUP
        unless pipeline.thread_execution_width == SIMD_WIDTH && pipeline.max_total_threads_per_threadgroup >= threads
          raise "Unsupported Metal SIMD layout for Qwen4 IQ4_XS expert projection"
        end

        routes_per_input = input_per_route ? 1 : routes_per_token
        params = StaticArray[@blocks_per_row.to_u32, @out_dim.to_u32, @expert_count.to_u32, routes_per_input.to_u32]
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset, length: @weight_bytes)
        encoder.set_buffer(input.buffer, 1, offset: input.offset, length: input_bytes)
        encoder.set_buffer(expert_ids.buffer, 2, offset: expert_ids.offset, length: ids_bytes)
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset, length: output_bytes)
        encoder.set_bytes(params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 4)), 4)
        output_groups = (@out_dim - 1) // OUTPUTS_PER_GROUP + 1
        encoder.dispatch_threadgroups({output_groups, routes, 1}, {threads, 1, 1})
      end

      private def validate_view!(view : View, bytes : Int64, label : String) : Nil
        unless view.buffer.valid? && view.offset >= 0 && view.offset % 4 == 0 &&
               view.offset <= view.buffer.size && bytes <= view.buffer.size - view.offset
          raise ArgumentError.new("Invalid Qwen4 IQ4_XS #{label} view")
        end
      end
    end
  end
{% end %}
