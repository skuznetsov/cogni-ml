require "../../../formats/gguf/reader"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../../../metal/dispatch"

  module ML::GGUF::Qwen4::Metal
    EXPERT_GROUP_MAX_ROUTES = 4
    EXPERT_GROUP_DESCRIPTOR_WORDS = 2 + EXPERT_GROUP_MAX_ROUTES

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
      private Q5_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/q5_k_expert_projection.metal") }}
      private Q4_GROUPED_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/q4_k_grouped_expert_projection.metal") }}
      private SIMD_WIDTH = 32
      private OUTPUTS_PER_GROUP = 4
      private VECTOR_OUTPUTS_PER_GROUP = 16
      private IQ4_VECTOR_MAX_TOKENS = 128
      MAX_EXPERTS = 256
      MAX_ROUTES_PER_TOKEN = 8
      MAX_TOKENS = 2048
      GROUPED_MIN_TOKENS = 16
      private Q4_VECTOR_MAX_TOKENS = GROUPED_MIN_TOKENS - 1
      INDIRECT_GRID_BYTES = 3_i64 * sizeof(UInt32)

      @blocks_per_row : Int32
      @bytes_per_expert : Int64
      getter weight_bytes : Int64
      @kernel : String
      @source : String
      @vector_kernel : String?
      @vector_max_tokens : Int32

      def initialize(@in_dim : Int32, @out_dim : Int32, @expert_count : Int32, *, type : TensorType = :iq4_xs)
        @kernel, @source, @vector_kernel, @vector_max_tokens = case type
                  when .iq4_xs? then {"qwen4_iq4_xs_expert_projection", IQ4_SOURCE, "qwen4_iq4_xs_expert_projection_nr4", IQ4_VECTOR_MAX_TOKENS}
                  when .q4_k?   then {"qwen4_q4_k_expert_projection", Q4_SOURCE, "qwen4_q4_k_expert_projection_nr4", Q4_VECTOR_MAX_TOKENS}
                  when .q5_k?   then {"qwen4_q5k_expert_projection", Q5_SOURCE, nil, 0}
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
      # A paired projection with no second output writes SwiGLU to output.
      # Invalid device-supplied IDs produce a NaN row without reading weights.
      # The caller owns all resources through command completion and must
      # avoid aliasing through distinct Metal buffers that wrap the same memory.
      def encode(encoder : ML::Metal::ComputeEncoder, weights : View, input : View,
                 expert_ids : View, output : View, tokens : Int32, routes_per_token : Int32,
                 *, input_per_route : Bool = false, compact_experts : Int32? = nil,
                 paired_projection : Tuple(View, View?)? = nil) : Nil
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

        kernel = tokens <= @vector_max_tokens ? @vector_kernel : nil
        if kernel == "qwen4_q4_k_expert_projection_nr4" && tokens <= 2 &&
           input_per_route && compact_experts.nil? && @blocks_per_row == 2 && @out_dim == 2048
          kernel = "qwen4_q4_k_expert_projection_nr4_pair_blocks"
        end
        if paired_projection
          unless kernel == "qwen4_iq4_xs_expert_projection_nr4"
            raise ArgumentError.new("Qwen4 paired expert projection requires IQ4_XS NR4")
          end
          other_weights, other_output = paired_projection
          other_weights.validate!(active_weight_bytes, "paired expert weights")
          if other_output
            other_output.validate!(output_bytes, "paired expert output")
            {
              {weights, active_weight_bytes}, {other_weights, active_weight_bytes},
              {input, input_bytes}, {expert_ids, ids_bytes}, {output, output_bytes},
            }.each do |read_view, read_bytes|
              if other_output.overlaps?(output_bytes, read_view, read_bytes)
                raise ArgumentError.new("Qwen4 paired expert output must not overlap another view")
              end
            end
          elsif tokens != 2 || input_per_route || compact_experts || @out_dim % 8 != 0
            raise ArgumentError.new("Qwen4 fused expert SwiGLU requires two resident token rows and eight-channel tiles")
          end
          if output.overlaps?(output_bytes, other_weights, active_weight_bytes)
            raise ArgumentError.new("Qwen4 expert output must not overlap paired weights")
          end
          kernel = other_output ? "qwen4_iq4_xs_expert_projection_nr4_pair" : "qwen4_iq4_xs_expert_projection_nr4_fused"
        end
        fused = paired_projection && paired_projection[1].nil?
        outputs_per_group = fused ? 8 : kernel ? VECTOR_OUTPUTS_PER_GROUP : OUTPUTS_PER_GROUP
        pipeline = ML::Metal::PipelineCache.get_or_compile(kernel || @kernel, @source)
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
        if paired_projection
          other_weights, other_output = paired_projection
          encoder.set_buffer(other_weights.buffer, 5, offset: other_weights.offset, length: active_weight_bytes)
          encoder.set_buffer(other_output.buffer, 6, ML::Metal::BufferAccess::Write, offset: other_output.offset, length: output_bytes) if other_output
        end
        output_groups = (@out_dim - 1) // outputs_per_group + 1
        encoder.dispatch_threadgroups({output_groups, routes, paired_projection && !fused ? 2 : 1}, {threads, 1, 1})
      end

      # Compact down projections may group up to four routes for one expert.
      # Descriptors use [expert, count, route0, route1, route2, route3] and
      # write each result back to its original flattened [token, rank] row.
      def encode_grouped(encoder : ML::Metal::ComputeEncoder, weights : View, input : View,
                         expert_ids : View, groups : View, output : View,
                         tokens : Int32, routes_per_token : Int32, group_count : Int32,
                         *, compact_experts : Int32) : Nil
        unless @kernel == "qwen4_q4_k_expert_projection" &&
               tokens.in?(GROUPED_MIN_TOKENS..MAX_TOKENS) && routes_per_token.in?(1..MAX_ROUTES_PER_TOKEN) &&
               compact_experts.in?(1..@expert_count)
          raise ArgumentError.new("Invalid Qwen4 grouped expert projection")
        end
        routes = tokens * routes_per_token
        unless group_count.in?(1..routes)
          raise ArgumentError.new("Invalid Qwen4 grouped expert descriptor count")
        end

        active_weight_bytes = weight_bytes(compact_experts)
        input_bytes = routes.to_i64 * @in_dim * sizeof(Float32)
        ids_bytes = routes.to_i64 * sizeof(UInt32)
        groups_bytes = group_count.to_i64 * EXPERT_GROUP_DESCRIPTOR_WORDS * sizeof(UInt32)
        output_bytes = routes.to_i64 * @out_dim * sizeof(Float32)
        weights.validate!(active_weight_bytes, "grouped expert weights")
        input.validate!(input_bytes, "grouped expert input")
        expert_ids.validate!(ids_bytes, "grouped expert IDs")
        groups.validate!(groups_bytes, "grouped expert descriptors")
        output.validate!(output_bytes, "grouped expert output")

        { {weights, active_weight_bytes}, {input, input_bytes}, {expert_ids, ids_bytes}, {groups, groups_bytes} }.each do |read_view, read_bytes|
          if output.overlaps?(output_bytes, read_view, read_bytes)
            raise ArgumentError.new("Qwen4 grouped expert output must not overlap a read view")
          end
        end

        unless expert_ids.buffer.storage_mode == ML::StorageMode::Shared && groups.buffer.storage_mode == ML::StorageMode::Shared
          raise ArgumentError.new("Qwen4 grouped expert IDs and descriptors must use shared Metal buffers")
        end
        route_ids = Slice.new(expert_ids.buffer.contents.as(UInt32*) + expert_ids.offset // sizeof(UInt32), routes)
        unless route_ids.all? { |id| id < compact_experts }
          raise ArgumentError.new("Invalid compact Qwen4 expert ID")
        end
        descriptors = Slice.new(groups.buffer.contents.as(UInt32*) + groups.offset // sizeof(UInt32),
          group_count * EXPERT_GROUP_DESCRIPTOR_WORDS)
        seen = Array(UInt8).new(routes, 0_u8)
        group_count.times do |group|
          base = group * EXPERT_GROUP_DESCRIPTOR_WORDS
          expert = descriptors[base]
          count = descriptors[base + 1]
          unless expert < compact_experts.to_u32 && count.in?(1_u32..EXPERT_GROUP_MAX_ROUTES.to_u32)
            raise ArgumentError.new("Invalid Qwen4 compact expert group")
          end
          count.to_i.times do |index|
            route = descriptors[base + 2 + index]
            unless route < routes.to_u32 && route_ids[route.to_i32] == expert && seen[route.to_i32] == 0
              raise ArgumentError.new("Invalid or duplicate Qwen4 grouped route")
            end
            seen[route.to_i32] = 1_u8
          end
        end
        unless seen.all?(&.==(1_u8))
          raise ArgumentError.new("Qwen4 grouped descriptors must cover every route")
        end

        encode_grouped_kernel(encoder, weights, input, groups, output, routes, compact_experts,
          group_count, groups_bytes, input_bytes, output_bytes)
      end

      # The resident router provides in-range expert IDs. Both scratch views
      # are overwritten before the indirect projection in the serial encoder.
      def encode_resident_grouped(encoder : ML::Metal::ComputeEncoder, weights : View, input : View,
                                  ids : View, groups : View, indirect : View, output : View,
                                  tokens : Int32, routes_per_token : Int32) : Nil
        unless @kernel == "qwen4_q4_k_expert_projection" &&
               tokens.in?(GROUPED_MIN_TOKENS..MAX_TOKENS) && routes_per_token.in?(1..MAX_ROUTES_PER_TOKEN)
          raise ArgumentError.new("Invalid Qwen4 resident grouped expert projection")
        end

        routes = tokens * routes_per_token
        ids_bytes = routes.to_i64 * sizeof(UInt32)
        groups_bytes = routes.to_i64 * EXPERT_GROUP_DESCRIPTOR_WORDS * sizeof(UInt32)
        input_bytes = routes.to_i64 * @in_dim * sizeof(Float32)
        output_bytes = routes.to_i64 * @out_dim * sizeof(Float32)
        reads = { {weights, @weight_bytes}, {input, input_bytes}, {ids, ids_bytes} }
        writes = { {groups, groups_bytes}, {indirect, INDIRECT_GRID_BYTES}, {output, output_bytes} }
        reads.each { |view, length| view.validate!(length, "resident grouped expert input") }
        writes.each_with_index do |(view, length), index|
          view.validate!(length, "resident grouped expert output")
          if reads.any? { |other, bytes| view.overlaps?(length, other, bytes) } ||
             writes.each_with_index.any? { |(other, bytes), i| i < index && view.overlaps?(length, other, bytes) }
            raise ArgumentError.new("Qwen4 resident grouped expert outputs must be disjoint")
          end
        end

        output_groups = (@out_dim - 1) // OUTPUTS_PER_GROUP + 1
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_group_expert_routes", Q4_GROUPED_SOURCE)
        unless pipeline.max_total_threads_per_threadgroup >= MAX_EXPERTS
          raise "Unsupported Metal threadgroup size for Qwen4 expert grouping"
        end
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(ids.buffer, 0, offset: ids.offset, length: ids_bytes)
        encoder.set_buffer(groups.buffer, 1, ML::Metal::BufferAccess::Write, offset: groups.offset, length: groups_bytes)
        encoder.set_buffer(indirect.buffer, 2, ML::Metal::BufferAccess::Write, offset: indirect.offset,
          length: INDIRECT_GRID_BYTES)
        encoder.set_value(routes.to_u32, 3)
        encoder.set_value(output_groups.to_u32, 4)
        encoder.dispatch_threadgroups({1, 1, 1}, {MAX_EXPERTS, 1, 1})
        encode_grouped_kernel(encoder, weights, input, groups, output, routes, @expert_count,
          0, groups_bytes, input_bytes, output_bytes, indirect)
      end

      private def encode_grouped_kernel(encoder : ML::Metal::ComputeEncoder, weights : View,
                                        input : View, groups : View, output : View, routes : Int32,
                                        experts : Int32, group_count : Int32, groups_bytes : Int64,
                                        input_bytes : Int64, output_bytes : Int64, indirect : View? = nil) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_q4_k_grouped_expert_projection", Q4_GROUPED_SOURCE)
        threads = SIMD_WIDTH * OUTPUTS_PER_GROUP
        unless pipeline.thread_execution_width == SIMD_WIDTH && pipeline.max_total_threads_per_threadgroup >= threads
          raise "Unsupported Metal SIMD layout for Qwen4 grouped expert projection"
        end
        params = StaticArray[@blocks_per_row.to_u32, @out_dim.to_u32,
          experts.to_u32, routes.to_u32]
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset, length: weight_bytes(experts))
        encoder.set_buffer(input.buffer, 1, offset: input.offset, length: input_bytes)
        encoder.set_buffer(groups.buffer, 2, offset: groups.offset, length: groups_bytes)
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset, length: output_bytes)
        encoder.set_bytes(params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 4)), 4)
        output_groups = (@out_dim - 1) // OUTPUTS_PER_GROUP + 1
        if indirect
          encoder.dispatch_threadgroups_indirect(indirect.buffer, indirect.offset, {threads, 1, 1})
        else
          encoder.dispatch_threadgroups({output_groups, group_count, 1}, {threads, 1, 1})
        end
      end

    end
  end
{% end %}
