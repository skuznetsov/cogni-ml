require "./batch_projection"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # Qwen4's text FFN from normalized hidden states through routed and
    # shared experts. All activations stay on the caller's serial encoder.
    class Moe
      alias View = ExpertProjection::View
      record Weights, router : View, shared_router : View, gate : View, up : View,
        down : View, shared_gate : View, shared_up : View, shared_down : View

      record Route, ids : View, probabilities : View

      getter top_k : Int32
      getter experts : Int32

      private KERNELS = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/moe.metal") }}
      private SHARED_GATE_UP_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/shared_gateup_q8.metal") }}
      private DENSE_KERNELS = {{ read_file("#{__DIR__}/../../../metal/kernels/shared/gemm_q56k.metal") }}
      # The direct IQ4_XS NR4 path wins through its 128-token limit.
      private MMA_MIN_PREFILL_TOKENS = 129
      private MMA_TILE_WORDS = 34
      private MMA_TILE_BYTES = MMA_TILE_WORDS * sizeof(UInt32)
      private MMA_GRID_BYTES = 3 * sizeof(UInt32)
      private MMA_ROUTE_THREADS = 128
      private MMA_ROUTE_COUNT_BYTES = ExpertProjection::MAX_EXPERTS * (MMA_ROUTE_THREADS // 32) * sizeof(UInt32)
      private MMA_ROUTE_TILES = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/moe_mma_route_tiles.metal") }}
      private MMA_GATE_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/moe_mma_gate_up.metal") }}
      private MMA_GATE_WIDE_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/moe_mma_gate_up_wide.metal") }}
      private MMA_GATE_WIDE_COLUMNS = 64
      private MMA_GATE_WIDE_THREADS = 256
      private MMA_DOWN_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/moe_mma_down.metal") }}
      private MMA_DOWN_WIDE_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/moe_mma_down_wide.metal") }}
      private MMA_DOWN_WIDE_COLUMNS = 64
      private MMA_DOWN_WIDE_THREADS = 256
      private MMA_DOWN_M64_SOURCE = MMA_DOWN_WIDE_SOURCE + "\n" +
        {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/moe_mma_down_w64_m64.metal") }}
      private MMA_REPACK_SOURCE = MMA_ROUTE_TILES + "\n" +
        {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/moe_mma_repack_down.metal") }}
      private MMA_DOWN_M64_TOKENS = 2048
      private MMA_DOWN_M64_TOP_K = 8
      private MMA_DOWN_M64_TILE_BYTES = 66 * sizeof(UInt32)
      # Each expert leaves at most two M32 tiles after taking its full M64 tiles.
      private MMA_REPACK_NARROW_BYTES = 2_i64 * ExpertProjection::MAX_EXPERTS * MMA_TILE_BYTES
      private MMA_REPACK_WIDE_BYTES = (MMA_DOWN_M64_TOKENS * MMA_DOWN_M64_TOP_K // 64).to_i64 * MMA_DOWN_M64_TILE_BYTES
      private MMA_REPACK_GRID_OFFSET = 2 * MMA_GRID_BYTES + MMA_ROUTE_COUNT_BYTES
      private MAX_HIDDEN = 2048
      private MAX_INTERMEDIATE = 512

      @up_type : TensorType
      @down_type : TensorType
      @shared_type : TensorType
      @up_projection : ExpertProjection
      @down_projection : ExpertProjection

      def initialize(@hidden : Int32, @intermediate : Int32, @shared : Int32,
                     @experts : Int32, @top_k : Int32, *, @draft : Bool = false, @fast_prefill : Bool = false)
        @up_type = @draft ? TensorType::Q5_K : TensorType::IQ4_XS
        @down_type = @draft ? TensorType::Q5_K : TensorType::Q4_K
        @shared_type = @draft ? TensorType::Q5_K : TensorType::Q8_0
        unless @hidden.in?(1..MAX_HIDDEN) && @intermediate.in?(1..MAX_INTERMEDIATE) &&
               @shared.in?(1..MAX_INTERMEDIATE) && @shared % @shared_type.block_elements == 0 &&
               @top_k.in?(1..Math.min(@experts, ExpertProjection::MAX_ROUTES_PER_TOKEN))
          raise ArgumentError.new("Invalid Qwen4 MoE dimensions")
        end
        @up_projection = ExpertProjection.new(@hidden, @intermediate, @experts, type: @up_type)
        @down_projection = ExpertProjection.new(@intermediate, @hidden, @experts, type: @down_type)
      end

      def self.from_gguf(gguf : GGUFFile, *, draft : Bool = false, fast_prefill : Bool = false) : self
        unless gguf.get_string("general.architecture") == "qwen4exp"
          raise ArgumentError.new("Expected a qwen4exp MoE backbone")
        end
        # A scale of zero in llama.cpp represents the absent/default value.
        scale_key = "qwen4exp.expert_weights_scale"
        if gguf.metadata.has_key?(scale_key) && !gguf.get_float(scale_key).in?({0.0, 1.0})
          raise ArgumentError.new("Unsupported Qwen4 MoE metadata #{scale_key}")
        end
        dimensions = {"embedding_length", "expert_feed_forward_length", "expert_shared_feed_forward_length",
                      "expert_count", "expert_used_count"}.map do |suffix|
          value = gguf.get_int("qwen4exp.#{suffix}")
          unless value && value.in?(1..Int32::MAX)
            raise ArgumentError.new("Invalid Qwen4 MoE metadata #{suffix}")
          end
          value.to_i32
        end
        new(*dimensions, draft: draft, fast_prefill: fast_prefill)
      end

      # Validate the layer's tensor headers and file extents before
      # invoking the caller's Metal binder. The binder owns mmap and buffer
      # lifetimes and may use a different resident view for every tensor.
      def bind_weights(gguf : GGUFFile, layer : Int32, &bind : TensorInfo -> View) : Weights
        Weights.new(*weight_infos(gguf, layer).map { |info| bind.call(info) })
      end

      def weight_infos(gguf : GGUFFile, layer : Int32)
        blocks = gguf.get_int("qwen4exp.block_count")
        nextn_key = "qwen4exp.nextn_predict_layers"
        nextn = gguf.get_int(nextn_key)
        if nextn.nil? && gguf.metadata.has_key?(nextn_key)
          raise ArgumentError.new("Invalid Qwen4 MoE metadata #{nextn_key}")
        end
        nextn ||= 0_i64
        valid_counts = blocks && nextn.in?(0_i64..blocks)
        if @draft
          unless valid_counts && nextn == 1 && layer == blocks.not_nil! - nextn
            raise ArgumentError.new("Qwen4 MoE layer is outside the draft block")
          end
        elsif !(valid_counts && 0 <= layer < blocks.not_nil! - nextn)
          raise ArgumentError.new("Qwen4 MoE layer is outside the base text blocks")
        end
        {
          tensor!(gguf, layer, "gate_inp", :f32, {@hidden, @experts}),
          tensor!(gguf, layer, "gate_inp_shexp", :f32, {@hidden}),
          tensor!(gguf, layer, "gate_exps", @up_type, {@hidden, @intermediate, @experts}),
          tensor!(gguf, layer, "up_exps", @up_type, {@hidden, @intermediate, @experts}),
          tensor!(gguf, layer, "down_exps", @down_type, {@intermediate, @hidden, @experts}),
          tensor!(gguf, layer, "gate_shexp", @shared_type, {@hidden, @shared}),
          tensor!(gguf, layer, "up_shexp", @shared_type, {@hidden, @shared}),
          tensor!(gguf, layer, "down_shexp", @shared_type, {@shared, @hidden}),
        }
      end

      def workspace_bytes(tokens : Int32) : Int64
        workspace_sizes(tokens).sum
      end

      # input, output and workspace are FP32 arenas, with UInt32 route IDs
      # using the same four-byte alignment. Keep the views alive through GPU
      # completion. The active ranges must be disjoint, including any aliases
      # created by wrapping the same storage in distinct Metal buffers.
      # A compact route is token-major; its IDs address compact expert slots,
      # and gate/up/down each contain one contiguous slice per slot. Batched
      # callers supply the number of unique slots in compact_experts.
      def encode(encoder : ML::Metal::ComputeEncoder, weights : Weights, input : View,
                 output : View, workspace : View, tokens : Int32, *, compact_route : Route? = nil,
                 compact_experts : Int32 = 0, compact_groups : View? = nil,
                 compact_group_count : Int32 = 0, last_row_only : Bool = false,
                 residual : {View, View}? = nil) : Nil
        if residual && (tokens != 2 || @hidden != 2048 || compact_route || last_row_only)
          raise ArgumentError.new("Fused Qwen4 residual requires resident W2 with width 2048 and four mHC streams")
        end
        if last_row_only && (tokens != MMA_DOWN_M64_TOKENS || !mma_prefill?(tokens) || compact_route)
          raise ArgumentError.new("Qwen4 last-row MoE requires resident W2048 MMA")
        end
        compact_count = 0
        if compact_route
          if compact_experts == 0 && tokens == 1
            # Preserve the original scalar compact-route call shape.
            compact_count = @top_k
          else
            compact_count = compact_experts
          end
          unless compact_count.in?(1..Math.min(@experts, tokens * @top_k))
            raise ArgumentError.new("Invalid compact Qwen4 expert count for the token batch")
          end
        elsif compact_experts != 0
          raise ArgumentError.new("Qwen4 compact expert count requires a compact route")
        end
        if compact_groups
          unless compact_route && compact_group_count > 0
            raise ArgumentError.new("Qwen4 compact groups require a compact route and descriptor count")
          end
        elsif compact_group_count != 0
          raise ArgumentError.new("Qwen4 compact group count requires descriptors")
        end
        gate_bytes = compact_route ? @up_projection.weight_bytes(compact_count) : @up_projection.weight_bytes
        down_bytes = compact_route ? @down_projection.weight_bytes(compact_count) : @down_projection.weight_bytes
        sizes = workspace_sizes(tokens)
        io_bytes = tokens.to_i64 * @hidden * sizeof(Float32)
        total = sizes.sum
        input.validate!(io_bytes, "MoE input")
        output_bytes = residual ? io_bytes * 4 : io_bytes
        output.validate!(output_bytes, "MoE output")
        workspace.validate!(total, "MoE workspace")
        if residual
          { {residual[0], output_bytes}, {residual[1], 8_i64 * sizeof(Float32)} }.each do |view, bytes|
            view.validate!(bytes, "MoE residual input")
            if output.overlaps?(output_bytes, view, bytes) || workspace.overlaps?(total, view, bytes)
              raise ArgumentError.new("Qwen4 MoE residual inputs must not overlap writable views")
            end
          end
        end
        if workspace.overlaps?(total, input, io_bytes) || workspace.overlaps?(total, output, output_bytes) ||
           output.overlaps?(output_bytes, input, io_bytes)
          raise ArgumentError.new("Qwen4 MoE input, output and workspace must be disjoint")
        end
        if compact_route
          route_bytes = tokens.to_i64 * @top_k * sizeof(UInt32)
          {compact_route.ids, compact_route.probabilities}.each do |view|
            view.validate!(route_bytes, "packed MoE route")
            if workspace.overlaps?(total, view, route_bytes) || output.overlaps?(output_bytes, view, route_bytes)
              raise ArgumentError.new("Qwen4 MoE writable views must not overlap the route")
            end
          end
          if compact_route.ids.overlaps?(route_bytes, compact_route.probabilities, route_bytes)
            raise ArgumentError.new("Qwen4 packed route IDs and probabilities must be disjoint")
          end
        end
        if groups = compact_groups
          group_bytes = compact_group_count.to_i64 * EXPERT_GROUP_DESCRIPTOR_WORDS * sizeof(UInt32)
          groups.validate!(group_bytes, "compact expert descriptors")
          if workspace.overlaps?(total, groups, group_bytes) || output.overlaps?(output_bytes, groups, group_bytes)
            raise ArgumentError.new("Qwen4 compact expert descriptors must not overlap writable views")
          end
          if compact_route
            route_bytes = tokens.to_i64 * @top_k * sizeof(UInt32)
            if groups.overlaps?(group_bytes, compact_route.ids, route_bytes) ||
               groups.overlaps?(group_bytes, compact_route.probabilities, route_bytes)
              raise ArgumentError.new("Qwen4 compact expert descriptors must not overlap the route")
            end
          end
        end
        {
          {weights.router, @hidden.to_i64 * @experts * sizeof(Float32)},
          {weights.shared_router, @hidden.to_i64 * sizeof(Float32)},
          {weights.gate, gate_bytes},
          {weights.up, gate_bytes},
          {weights.down, down_bytes},
          {weights.shared_gate, shared_weight_bytes(@hidden, @shared)},
          {weights.shared_up, shared_weight_bytes(@hidden, @shared)},
          {weights.shared_down, shared_weight_bytes(@shared, @hidden)},
        }.each do |weight, bytes|
          weight.validate!(bytes, "MoE weights")
          if workspace.overlaps?(total, weight, bytes) || output.overlaps?(output_bytes, weight, bytes)
            raise ArgumentError.new("Qwen4 MoE writable views must not overlap weights")
          end
        end

        offset = workspace.offset
        logits, ids, probabilities, gate, up, down, shared_logit, shared_gate, shared_up, shared_down, groups_view, grid_view = sizes.map do |bytes|
          view = View.new(workspace.buffer, offset)
          offset += bytes
          view
        end

        paired_router = compact_route.nil? && tokens <= 2
        if compact_route
          ids, probabilities = compact_route.ids, compact_route.probabilities
        elsif paired_router
          encode_router_pair(encoder, weights, input, logits, shared_logit, tokens)
          encode_route(encoder, logits, ids, probabilities, tokens)
        else
          encode_router(encoder, weights.router, input, logits, Route.new(ids, probabilities), tokens)
        end
        active_experts = compact_route ? compact_count : nil
        if mma_prefill?(tokens) && compact_route.nil?
          gate_pipeline, gate_columns, gate_threads = mma_gate_layout
          down_pipeline, down_columns, down_threads = mma_down_layout
          routes = tokens * @top_k
          encode_mma_route_tiles(encoder, ids, groups_view, grid_view, routes, gate_columns, down_columns,
            last_row_only ? @top_k : 0)
          down_m64 = mma_down_m64_pipeline(tokens, down_threads)
          if down_m64
            encode_mma_repack_down(encoder, groups_view, grid_view, routes, down_columns)
          end
          compact = compact_mma_layout(tokens, gate_threads, down_m64)
          gate_input = input
          operand_bytes = sizeof(Float32)
          if compact
            gate_pipeline, down_pipeline, down_m64 = compact
            operand_bytes = sizeof(UInt16)
            gate_input = encode_mma_half_input(encoder, input, gate, sizes[3], tokens)
          end
          encode_mma_gate(encoder, weights, gate_input, groups_view, grid_view, gate, tokens, gate_pipeline, gate_threads,
            operand_bytes: operand_bytes)
          if down_m64
            narrow = View.new(groups_view.buffer, groups_view.offset + routes.to_i64 * MMA_TILE_BYTES)
            wide = View.new(narrow.buffer, narrow.offset + MMA_REPACK_NARROW_BYTES)
            grids = View.new(grid_view.buffer, grid_view.offset + MMA_REPACK_GRID_OFFSET)
            encode_mma_down(encoder, weights, gate, narrow, grids, down, tokens, down_pipeline, down_threads,
              groups_bytes: MMA_REPACK_NARROW_BYTES, grid_offset: 0, operand_bytes: operand_bytes)
            encode_mma_down(encoder, weights, gate, wide, grids, down, tokens, down_m64, MMA_DOWN_WIDE_THREADS,
              groups_bytes: MMA_REPACK_WIDE_BYTES, operand_bytes: operand_bytes)
          else
            encode_mma_down(encoder, weights, gate, groups_view, grid_view, down, tokens, down_pipeline, down_threads)
          end
        else
          paired_gate_up = paired_routed_gate_up?(tokens, compact_route)
          fused_gate_up = paired_gate_up && tokens == 2 && @intermediate % 8 == 0
          if paired_gate_up
            @up_projection.encode(encoder, weights.gate, input, ids, gate, tokens, @top_k,
              paired_projection: {weights.up, fused_gate_up ? nil : up})
          else
            @up_projection.encode(encoder, weights.gate, input, ids, gate, tokens, @top_k, compact_experts: active_experts)
            @up_projection.encode(encoder, weights.up, input, ids, up, tokens, @top_k, compact_experts: active_experts)
          end
          encode_swiglu(encoder, gate, up, tokens * @top_k * @intermediate) unless fused_gate_up
          if groups = compact_groups
            @down_projection.encode_grouped(encoder, weights.down, gate, ids, groups, down, tokens, @top_k,
              compact_group_count, compact_experts: active_experts.not_nil!)
          elsif compact_route.nil? && @down_type.q4_k? && tokens >= ExpertProjection::GROUPED_MIN_TOKENS
            @down_projection.encode_resident_grouped(encoder, weights.down, gate, ids,
              groups_view, grid_view, down, tokens, @top_k)
          else
            @down_projection.encode(encoder, weights.down, gate, ids, down, tokens, @top_k,
              input_per_route: true, compact_experts: active_experts)
          end
        end

        encode_dense(encoder, TensorType::F32, weights.shared_router, input, shared_logit, @hidden, 1, tokens) unless paired_router
        if fused_shared_gate_up?(tokens)
          encode_shared_gate_up(encoder, weights, input, shared_gate, tokens)
        else
          encode_dense(encoder, @shared_type, weights.shared_gate, input, shared_gate, @hidden, @shared, tokens)
          encode_dense(encoder, @shared_type, weights.shared_up, input, shared_up, @hidden, @shared, tokens)
          encode_swiglu(encoder, shared_gate, shared_up, tokens * @shared)
        end
        encode_dense(encoder, @shared_type, weights.shared_down, shared_gate, shared_down, @shared, @hidden, tokens)

        if last_row_only
          slot = (tokens - 1).to_i64
          row_bytes = @hidden * sizeof(Float32)
          down = View.new(down.buffer, down.offset + slot * @top_k * row_bytes)
          probabilities = View.new(probabilities.buffer, probabilities.offset + slot * @top_k * sizeof(Float32))
          shared_down = View.new(shared_down.buffer, shared_down.offset + slot * row_bytes)
          shared_logit = View.new(shared_logit.buffer, shared_logit.offset + slot * sizeof(Float32))
          output = View.new(output.buffer, output.offset + slot * row_bytes)
          encode_combine(encoder, down, probabilities, shared_down, shared_logit, output, 1)
        elsif residual
          encode_residual_combine(encoder, down, probabilities, shared_down, shared_logit, residual, output)
        else
          encode_combine(encoder, down, probabilities, shared_down, shared_logit, output, tokens)
        end
      end

      private def paired_routed_gate_up?(tokens : Int32, compact_route : Route?) : Bool
        compact_route.nil? && tokens <= 2 && @up_type.iq4_xs?
      end

      def encode_router(encoder : ML::Metal::ComputeEncoder, router : View, input : View,
                        logits : View, route : Route, tokens : Int32 = 1) : Nil
        sizes = workspace_sizes(tokens)
        read_views = { {router, @hidden.to_i64 * @experts * sizeof(Float32)}, {input, tokens.to_i64 * @hidden * sizeof(Float32)}}
        write_views = { {logits, sizes[0]}, {route.ids, sizes[1]}, {route.probabilities, sizes[2]}}
        read_views.each { |view, bytes| view.validate!(bytes, "MoE router input") }
        write_views.each_with_index do |(view, bytes), index|
          view.validate!(bytes, "MoE router output")
          if read_views.any? { |other, length| view.overlaps?(bytes, other, length) } ||
             write_views.each_with_index.any? { |(other, length), i| i < index && view.overlaps?(bytes, other, length) }
            raise ArgumentError.new("Qwen4 MoE router outputs must be disjoint")
          end
        end
        encode_dense(encoder, TensorType::F32, router, input, logits, @hidden, @experts, tokens)
        encode_route(encoder, logits, route.ids, route.probabilities, tokens)
      end

      private def workspace_sizes(tokens : Int32)
        unless tokens.in?(1..ExpertProjection::MAX_TOKENS)
          raise ArgumentError.new("Qwen4 MoE token count is outside the workspace bounds")
        end
        routes = tokens * @top_k
        group_words = mma_prefill?(tokens) ? MMA_TILE_WORDS : EXPERT_GROUP_DESCRIPTOR_WORDS
        grid_words = mma_prefill?(tokens) ? 6 + MMA_ROUTE_COUNT_BYTES // sizeof(UInt32) : 3
        sizes = {tokens * @experts, routes, routes, routes * @intermediate, routes * @intermediate,
         routes * @hidden, tokens, tokens * @shared, tokens * @shared, tokens * @hidden,
         routes * group_words, grid_words}.map do |elements|
          elements.to_i64 * sizeof(Float32)
        end
        return sizes unless mma_down_repack?(tokens)
        {sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], sizes[5], sizes[6], sizes[7], sizes[8], sizes[9],
         sizes[10] + MMA_REPACK_NARROW_BYTES + MMA_REPACK_WIDE_BYTES, sizes[11] + 2 * MMA_GRID_BYTES}
      end

      private def mma_prefill?(tokens : Int32) : Bool
        @fast_prefill && !@draft && tokens >= MMA_MIN_PREFILL_TOKENS
      end

      private def mma_down_repack?(tokens : Int32) : Bool
        tokens == MMA_DOWN_M64_TOKENS && @top_k == MMA_DOWN_M64_TOP_K && mma_prefill?(tokens)
      end

      private def mma_down_m64_pipeline(tokens : Int32, down_threads : Int32) : ML::Metal::ComputePipeline?
        return unless mma_down_repack?(tokens) && down_threads == MMA_DOWN_WIDE_THREADS
        wide = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_q4k_down_w64_m64", MMA_DOWN_M64_SOURCE)
        return wide if wide.thread_execution_width == 32 && wide.max_total_threads_per_threadgroup >= MMA_DOWN_WIDE_THREADS
        nil
      end

      private def encode_mma_route_tiles(encoder, ids, groups, grid, routes, gate_columns : Int32, down_columns : Int32, tail_routes : Int32)
        id_bytes = routes.to_i64 * sizeof(UInt32)
        counts_offset = grid.offset + 2 * MMA_GRID_BYTES
        ids.validate!(id_bytes, "wide route IDs")
        groups.validate!(routes.to_i64 * MMA_TILE_BYTES, "wide expert tiles")
        grid.validate!(2 * MMA_GRID_BYTES + MMA_ROUTE_COUNT_BYTES, "wide route indirect grids and counts")
        count = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_count_routes", MMA_ROUTE_TILES)
        emit = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_emit_route_tiles", MMA_ROUTE_TILES)
        {count, emit}.each do |pipeline|
          unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= MMA_ROUTE_THREADS
            raise "Unsupported Metal expert tile group size"
          end
        end
        shape = {ExpertProjection::MAX_EXPERTS, 1, 1}
        threads = {MMA_ROUTE_THREADS, 1, 1}
        encoder.set_pipeline(count)
        encoder.set_buffer(ids.buffer, 0, offset: ids.offset, length: id_bytes)
        encoder.set_buffer(grid.buffer, 1, ML::Metal::BufferAccess::Write,
          offset: counts_offset, length: MMA_ROUTE_COUNT_BYTES)
        counts_params = StaticArray[routes.to_u32, tail_routes.to_u32]
        encoder.set_bytes(counts_params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 2)), 2)
        encoder.dispatch_threadgroups(shape, threads)

        encoder.set_pipeline(emit)
        encoder.set_buffer(ids.buffer, 0, offset: ids.offset, length: id_bytes)
        encoder.set_buffer(groups.buffer, 1, ML::Metal::BufferAccess::Write,
          offset: groups.offset, length: routes.to_i64 * MMA_TILE_BYTES)
        encoder.set_buffer(grid.buffer, 2, ML::Metal::BufferAccess::Write,
          offset: grid.offset, length: 2 * MMA_GRID_BYTES)
        params = StaticArray[routes.to_u32, ((@intermediate - 1) // gate_columns + 1).to_u32,
                             ((@hidden - 1) // down_columns + 1).to_u32, 0_u32]
        encoder.set_bytes(params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 4)), 3)
        encoder.set_buffer(grid.buffer, 4, offset: counts_offset, length: MMA_ROUTE_COUNT_BYTES)
        encoder.dispatch_threadgroups(shape, threads)
      end

      private def mma_gate_layout
        if ML::Metal::Device.instance.max_threads_per_threadgroup >= MMA_GATE_WIDE_THREADS
          wide = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_iq4xs_gate_up_w64", MMA_GATE_WIDE_SOURCE)
          if wide.thread_execution_width == 32 && wide.max_total_threads_per_threadgroup >= MMA_GATE_WIDE_THREADS
            return {wide, MMA_GATE_WIDE_COLUMNS, MMA_GATE_WIDE_THREADS}
          end
        end
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_iq4xs_gate_up", MMA_GATE_SOURCE)
        raise "Unsupported wide gate SIMD layout" unless pipeline.thread_execution_width == 32 &&
                                                         pipeline.max_total_threads_per_threadgroup >= 128
        {pipeline, 16, 128}
      end

      private def compact_mma_layout(tokens : Int32, gate_threads : Int32, down_m64 : ML::Metal::ComputePipeline?)
        return unless down_m64 && tokens == MMA_DOWN_M64_TOKENS && gate_threads == MMA_GATE_WIDE_THREADS
        return unless @hidden == MAX_HIDDEN && @intermediate == MAX_INTERMEDIATE

        gate = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_iq4xs_gate_up_w64_compact", MMA_GATE_WIDE_SOURCE)
        down32 = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_q4k_down_w64_compact", MMA_DOWN_WIDE_SOURCE)
        down64 = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_q4k_down_w64_m64_compact", MMA_DOWN_M64_SOURCE)
        if {gate, down32, down64}.all? { |p| p.thread_execution_width == 32 && p.max_total_threads_per_threadgroup >= 256 }
          {gate, down32, down64}
        end
      end

      # Both projections already round their operands to FP16 before MMA.
      # Pack the two half buffers into the existing FP32 gate workspace.
      private def encode_mma_half_input(encoder, input, gate, workspace_bytes, tokens) : View
        elements = tokens * @hidden
        input_bytes = elements.to_i64 * sizeof(UInt16)
        gate_bytes = tokens.to_i64 * @top_k * @intermediate * sizeof(UInt16)
        if gate_bytes + input_bytes > workspace_bytes
          raise ArgumentError.new("Insufficient compact Qwen4 MoE workspace")
        end
        half_input = View.new(gate.buffer, gate.offset + gate_bytes, input_bytes)
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_cast_half", MMA_GATE_WIDE_SOURCE)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(input.buffer, 0, offset: input.offset, length: elements.to_i64 * sizeof(Float32))
        encoder.set_buffer(half_input.buffer, 1, ML::Metal::BufferAccess::Write,
          offset: half_input.offset, length: input_bytes)
        encoder.set_value((elements // 4).to_u32, 2)
        encoder.dispatch_1d(elements // 4)
        half_input
      end

      private def encode_mma_gate(encoder, weights, input, groups, grid, gate, tokens,
                                  pipeline : ML::Metal::ComputePipeline, threads : Int32, *, operand_bytes = sizeof(Float32))
        routes = tokens * @top_k
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.gate.buffer, 0, offset: weights.gate.offset, length: @up_projection.weight_bytes)
        encoder.set_buffer(weights.up.buffer, 1, offset: weights.up.offset, length: @up_projection.weight_bytes)
        encoder.set_buffer(input.buffer, 2, offset: input.offset, length: tokens.to_i64 * @hidden * operand_bytes)
        encoder.set_buffer(groups.buffer, 3, offset: groups.offset, length: routes.to_i64 * MMA_TILE_BYTES)
        encoder.set_buffer(gate.buffer, 4, ML::Metal::BufferAccess::Write,
          offset: gate.offset, length: routes.to_i64 * @intermediate * operand_bytes)
        params = StaticArray[(@hidden // 256).to_u32, @hidden.to_u32, @intermediate.to_u32, @experts.to_u32,
                             @top_k.to_u32]
        encoder.set_bytes(params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 5)), 5)
        encoder.dispatch_threadgroups_indirect(grid.buffer, grid.offset, {threads, 1, 1})
      end

      private def mma_down_layout
        if ML::Metal::Device.instance.max_threads_per_threadgroup >= MMA_DOWN_WIDE_THREADS
          wide = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_q4k_down_w64", MMA_DOWN_WIDE_SOURCE)
          if wide.thread_execution_width == 32 && wide.max_total_threads_per_threadgroup >= MMA_DOWN_WIDE_THREADS
            return {wide, MMA_DOWN_WIDE_COLUMNS, MMA_DOWN_WIDE_THREADS}
          end
        end
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_q4k_down", MMA_DOWN_SOURCE)
        raise "Unsupported wide down SIMD layout" unless pipeline.thread_execution_width == 32 &&
                                                         pipeline.max_total_threads_per_threadgroup >= 128
        {pipeline, 8, 128}
      end

      private def encode_mma_repack_down(encoder, groups, grid, routes, down_columns : Int32)
        original_bytes = routes.to_i64 * MMA_TILE_BYTES
        groups.validate!(original_bytes + MMA_REPACK_NARROW_BYTES + MMA_REPACK_WIDE_BYTES, "repacked expert tiles")
        grid.validate!(MMA_REPACK_GRID_OFFSET + 2 * MMA_GRID_BYTES, "repacked expert grids")
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mma_repack_down", MMA_REPACK_SOURCE)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= MMA_ROUTE_THREADS
          raise "Unsupported Metal expert tile group size"
        end
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(groups.buffer, 0, offset: groups.offset, length: original_bytes)
        encoder.set_buffer(groups.buffer, 1, ML::Metal::BufferAccess::Write,
          offset: groups.offset + original_bytes, length: MMA_REPACK_NARROW_BYTES)
        encoder.set_buffer(groups.buffer, 2, ML::Metal::BufferAccess::Write,
          offset: groups.offset + original_bytes + MMA_REPACK_NARROW_BYTES, length: MMA_REPACK_WIDE_BYTES)
        encoder.set_buffer(grid.buffer, 3, ML::Metal::BufferAccess::Write,
          offset: grid.offset + MMA_REPACK_GRID_OFFSET, length: 2 * MMA_GRID_BYTES)
        encoder.set_buffer(grid.buffer, 4, offset: grid.offset + 2 * MMA_GRID_BYTES, length: MMA_ROUTE_COUNT_BYTES)
        columns = StaticArray[((@hidden - 1) // down_columns + 1).to_u32,
                              ((@hidden - 1) // MMA_DOWN_WIDE_COLUMNS + 1).to_u32]
        encoder.set_bytes(columns.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 2)), 5)
        encoder.dispatch_threadgroups({ExpertProjection::MAX_EXPERTS, 1, 1}, {MMA_ROUTE_THREADS, 1, 1})
      end

      private def encode_mma_down(encoder, weights, gate, groups, grid, down, tokens,
                                  pipeline : ML::Metal::ComputePipeline, threads : Int32,
                                  *, groups_bytes = tokens.to_i64 * @top_k * MMA_TILE_BYTES, grid_offset = MMA_GRID_BYTES,
                                  operand_bytes = sizeof(Float32))
        routes = tokens * @top_k
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.down.buffer, 0, offset: weights.down.offset, length: @down_projection.weight_bytes)
        encoder.set_buffer(gate.buffer, 1, offset: gate.offset,
          length: routes.to_i64 * @intermediate * operand_bytes)
        encoder.set_buffer(groups.buffer, 2, offset: groups.offset, length: groups_bytes)
        encoder.set_buffer(down.buffer, 3, ML::Metal::BufferAccess::Write,
          offset: down.offset, length: routes.to_i64 * @hidden * sizeof(Float32))
        params = StaticArray[(@intermediate // 256).to_u32, @hidden.to_u32, @experts.to_u32, routes.to_u32]
        encoder.set_bytes(params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 4)), 4)
        encoder.dispatch_threadgroups_indirect(grid.buffer, grid.offset + grid_offset, {threads, 1, 1})
      end

      private def tensor!(gguf : GGUFFile, layer : Int32, name : String, type : TensorType, shape : Tuple) : TensorInfo
        full_name = "blk.#{layer}.ffn_#{name}.weight"
        info = gguf.tensor(full_name)
        unless info && info.type == type && info.dims == shape.map(&.to_i64).to_a
          raise ArgumentError.new("Unexpected Qwen4 MoE tensor #{full_name}")
        end
        gguf.validate_tensor_storage!(info)
        info
      end

      private def shared_weight_bytes(input : Int32, output : Int32) : Int64
        (input // @shared_type.block_elements).to_i64 * @shared_type.block_bytes * output
      end

      private def encode_dense(encoder, type : TensorType, weights, input, output, in_dim, out_dim, tokens) : Nil
        return if BatchProjection.encode(encoder, type, weights, input, output, in_dim, out_dim, tokens)

        name, rows_per_group = case type
                               when .f32?  then {"simd_mv_f32_f32", 4}
                               when .q5_k? then {"simd_mv_q5k_f32", 2}
                               else             raise ArgumentError.new("Invalid Qwen4 dense MoE format")
                               end
        pipeline = ML::Metal::PipelineCache.get_or_compile(name, DENSE_KERNELS)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset)
        encoder.set_buffer(input.buffer, 1, offset: input.offset)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(in_dim.to_u32, 3)
        encoder.set_value(out_dim.to_u32, 4)
        encoder.set_value(tokens.to_u32, 5)
        encoder.dispatch_threadgroups({(out_dim + rows_per_group - 1) // rows_per_group, tokens, 1},
          {rows_per_group * 32, 1, 1})
      end

      private def encode_router_pair(encoder, weights, input, logits, shared_logit, tokens) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_router_f32_split_w#{tokens}", KERNELS)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 128
          raise "Unsupported Metal SIMD layout for the Qwen4 router"
        end
        encoder.set_pipeline(pipeline)
        {weights.router, weights.shared_router, input}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        {logits, shared_logit}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index + 3, ML::Metal::BufferAccess::Write, offset: view.offset)
        end
        encoder.set_value(@hidden.to_u32, 5)
        encoder.set_value(@experts.to_u32, 6)
        encoder.dispatch_threadgroups({@experts + 1, 1, 1}, {128, 1, 1})
      end

      private def encode_route(encoder, logits, ids, probabilities, tokens) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_moe_route", KERNELS)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(logits.buffer, 0, offset: logits.offset)
        encoder.set_buffer(ids.buffer, 1, ML::Metal::BufferAccess::Write, offset: ids.offset)
        encoder.set_buffer(probabilities.buffer, 2, ML::Metal::BufferAccess::Write, offset: probabilities.offset)
        encoder.set_value(@experts.to_u32, 3)
        encoder.set_value(@top_k.to_u32, 4)
        encoder.dispatch_threadgroups({tokens, 1, 1}, {32, 1, 1})
      end

      private def fused_shared_gate_up?(tokens : Int32) : Bool
        @shared_type.q8_0? && @hidden == 2048 && @shared == 512 && tokens.in?(1..2)
      end

      private def encode_shared_gate_up(encoder : ML::Metal::ComputeEncoder, weights : Weights,
                                        input : View, output : View, tokens : Int32) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_shared_gateup_q8_swiglu_fused", SHARED_GATE_UP_SOURCE)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.shared_gate.buffer, 0, offset: weights.shared_gate.offset)
        encoder.set_buffer(weights.shared_up.buffer, 1, offset: weights.shared_up.offset)
        encoder.set_buffer(input.buffer, 2, offset: input.offset)
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(@hidden.to_u32, 4)
        encoder.set_value(@shared.to_u32, 5)
        encoder.set_value(tokens.to_u32, 6)
        encoder.dispatch_threadgroups({@shared // 4, 1, 1}, {128, 1, 1})
      end

      private def encode_swiglu(encoder, gate, up, count) : Nil
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_moe_swiglu_inplace", KERNELS))
        encoder.set_buffer(gate.buffer, 0, ML::Metal::BufferAccess::ReadWrite, offset: gate.offset)
        encoder.set_buffer(up.buffer, 1, offset: up.offset)
        encoder.set_value(count.to_u32, 2)
        encoder.dispatch_1d(count)
      end

      private def encode_residual_combine(encoder, down, probabilities, shared_down, shared_logit, residual, output) : Nil
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_moe_mhc_combine_w2", KERNELS))
        {down, probabilities, shared_down, shared_logit, residual[0], residual[1]}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(output.buffer, 6, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(@top_k.to_u32, 7)
        encoder.dispatch_2d(2048, 2, {64, 1})
      end

      private def encode_combine(encoder, down, probabilities, shared_down, shared_logit, output, tokens) : Nil
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_moe_combine", KERNELS))
        {down, probabilities, shared_down, shared_logit}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(@hidden.to_u32, 5)
        encoder.set_value(@top_k.to_u32, 6)
        encoder.set_value(tokens.to_u32, 7)
        encoder.dispatch_1d(tokens * @hidden)
      end
    end
  end
{% end %}
