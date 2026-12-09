require "../weights"
require "./scratch"

{% if flag?(:darwin) && !flag?(:cpu_only) %}
  require "../../../metal/device"
  require "../../../metal/dispatch"

  lib Inkling2ResidentSystem
    fun getpagesize : Int32
  end
{% end %}

module ML::GGUF
  {% if flag?(:darwin) && !flag?(:cpu_only) %}
    # Encode-only projection and MoE helpers for an inference-wide Metal
    # command buffer. The GGUF mmap remains owned by its GGUFFile/Weights.
    class Inkling2ResidentLinear
      MIN_GROUPED_ROWS =   16
      MAX_GROUPED_ROWS = 1024
      MAX_FAST_GROUPED_ROWS = 2048
      SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/shared/gemm_q56k.metal") }} + "\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_resident_moe.metal") }}

      private MAX_ROUTE_SCRATCH_BYTES = 16_384_i32
      private MAX_ROWS_PER_GRID = 4_096_i32
      private MAX_LINEAR_ELEMENTS_PER_GRID = 4_194_304_i32
      private BATCH_TILE = 4_i32
      private MAX_DECODE_BLOCK_ROWS = 4_i32
      private DECODE_PAIR_PLAN_BYTES = 54_i64 * sizeof(UInt32)
      private DECODE_PAIR_GRID_OFFSET = 48_i64 * sizeof(UInt32)
      private INDIRECT_GRID_BYTES = 3_i64 * sizeof(UInt32)
      {% if flag?(:aarch64) %}
        private Q8_MATRIX_TILE = 32_i32
        private Q8_MATRIX_PAIR64_MIN_ROWS = 512_i32
        private Q8_MATRIX_SOURCE = SOURCE + "\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_resident_q8_gemm.metal") }}
        private CONTROLLER_DOWN_MMA_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_resident_controller_down_mma.metal") }}
        private GAIN_MMA_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_resident_f32_control_pair64.metal") }}
      {% end %}

      private GROUPED_EXPERT_SOURCE = SOURCE + "\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_resident_moe_grouped.metal") }}
      private DECODE_EXPERT_SOURCE = SOURCE + "\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_resident_moe_decode.metal") }}
      private EXPERT_TILE_ROUTES = 16_i32
      private WIDE_EXPERT_TILE_ROUTES = 32_i32
      private M64_EXPERT_TILE_ROUTES = 64_i32
      private EXPERT_TILE_OUTPUTS = 64_i32

      private record ExpertGrouping, routes : Inkling2View, tiles : Inkling2View, max_tiles : Int32,
        grids : Inkling2View? = nil, wide_tiles : Inkling2View? = nil, m64_tiles : Inkling2View? = nil

      @base : UInt64
      @file_size : UInt64
      @model : ML::MetalBuffer
      @closed : Bool = false
      @fast_prefill : Bool

      def initialize(gguf : GGUFFile, *, @prefill_expert_tile_routes : Int32 = EXPERT_TILE_ROUTES,
                     @prefill_indirect_dispatch : Bool = false, @fast_prefill : Bool = false)
        unless {EXPERT_TILE_ROUTES, WIDE_EXPERT_TILE_ROUTES, M64_EXPERT_TILE_ROUTES}.includes?(@prefill_expert_tile_routes)
          raise ArgumentError.new("Inkling 2 prefill expert tile must have 16, 32, or 64 routes")
        end
        raise "Metal is unavailable. Use --cpu for CPU inference." unless ML::Metal::Device.init!

        base, @file_size = gguf.mmap_region || raise ArgumentError.new("Inkling 2 resident Metal needs a memory-mapped GGUF")
        @base = base.address.to_u64
        page = Inkling2ResidentSystem.getpagesize.to_i64
        length = ((@file_size.to_i64 + page - 1) // page) * page
        @model = ML::MetalBuffer.wrap_no_copy(base.as(Void*), length)
      end

      # Return a zero-copy view into the GGUF-backed Metal buffer.
      def view(weight : QuantWeight) : Inkling2View
        ensure_open!
        Inkling2View.new(@model, model_offset(weight.raw))
      end

      # Current linear kernels admit the checkpoint's F32 and Q8_0 matrices.
      # Q8_0 input width must contain whole 32-value blocks.
      def self.projection_supported?(weight : QuantWeight) : Bool
        return false unless weight.in_dim > 0 && weight.out_dim > 0

        row_bytes = case weight.type
                    when .f32?
                      weight.in_dim.to_i64 * sizeof(Float32).to_i64
                    when .q8_0?
                      return false unless weight.in_dim % 32 == 0
                      (weight.in_dim // 32).to_i64 * 34_i64
                    else
                      return false
                    end

        return false if row_bytes > Int64::MAX // weight.out_dim.to_i64
        expected = row_bytes * weight.out_dim.to_i64
        expected == weight.raw.size.to_i64
      end

      def self.f32_triplet_supported?(weights : {QuantWeight, QuantWeight, QuantWeight}) : Bool
        first = weights[0]
        weights.all? do |weight|
          weight.type.f32? && weight.in_dim == first.in_dim && weight.out_dim == first.out_dim &&
            projection_supported?(weight)
        end
      end

      def self.f32_control_pair_supported?(weights : {QuantWeight, QuantWeight}, output_dim : Int32) : Bool
        first = weights[0]
        return false unless output_dim > 0 && first.out_dim == output_dim
        weights.all? do |weight|
          weight.type.f32? && weight.in_dim == first.in_dim && weight.out_dim == output_dim &&
            projection_supported?(weight)
        end
      end

      # Static capability guard for the resident MoE path, including all
      # dimensions and raw extents that its GPU indexing assumes.
      def self.moe_supported?(layer : Inkling2LayerWeights, config : Inkling2Config) : Bool
        return false unless projection_supported?(layer.router)
        return false unless layer.router.out_dim == config.n_expert
        return false unless config.n_expert > 0 && config.n_expert_used > 0 && config.n_expert_used <= config.n_expert
        return false unless config.n_embd > 0 && config.expert_dim > 0
        return false if (layer.router_bias && layer.router_bias.not_nil!.size != config.n_expert)
        return false if config.n_expert.to_i64 * 2_i64 * sizeof(Float32).to_i64 > MAX_ROUTE_SCRATCH_BYTES.to_i64
        return false unless expert_supported?(layer.gate_up, config.n_expert)
        return false unless expert_supported?(layer.down, config.n_expert)
        return false unless layer.gate_up.in_dim == config.n_embd
        return false unless layer.gate_up.out_dim.to_i64 == config.expert_dim.to_i64 * 2_i64
        return false unless layer.down.in_dim == config.expert_dim
        return false unless layer.down.out_dim == config.n_embd

        true
      end

      # Encode a row-major F32 activation matrix `[rows, in_dim]` into an
      # output matrix `[rows, out_dim]`. `decode_block` admits one to four rows
      # and keeps the exact low-row SIMD matvec order while sharing each row's
      # weights across the block. A four-row Q8_0 output head can also share
      # input loads between two output channels. This method never submits or waits.
      def project(encoder : ML::Metal::ComputeEncoder, weight : QuantWeight,
                  input : Inkling2View, output : Inkling2View, rows : Int32,
                  *, decode_block : Bool = false, output_head : Bool = false) : Nil
        ensure_open!
        raise ArgumentError.new("Inkling 2 resident projection has no rows") unless rows > 0
        if decode_block && rows > MAX_DECODE_BLOCK_ROWS
          raise ArgumentError.new("Inkling 2 resident decode projection supports at most four rows")
        end
        raise ArgumentError.new("Unsupported Inkling 2 resident projection #{weight.type}") unless self.class.projection_supported?(weight)
        ensure_view!(input, checked_bytes(rows, weight.in_dim, "projection input"))
        ensure_view!(output, checked_bytes(rows, weight.out_dim, "projection output"))

        pair_output_channels = {% if flag?(:aarch64) %}
                                 output_head && decode_block && rows == 4 && weight.type.q8_0?
                               {% else %}
                                 false
                               {% end %}
        row_base = 0_i32
        while row_base < rows
          count = Math.min(MAX_ROWS_PER_GRID, rows - row_base)
          input_offset = input.offset + row_base.to_i64 * weight.in_dim.to_i64 * sizeof(Float32)
          output_offset = output.offset + row_base.to_i64 * weight.out_dim.to_i64 * sizeof(Float32)
          encode_projection(encoder, weight, model_offset(weight.raw), input.buffer, input_offset,
            output.buffer, output_offset, count, pair_output_channels)
          row_base += count
        end
      end

      # Submit independent Q8_0 projections sharing input and output arenas in
      # one dispatch. The caller allocates a disjoint output for each matrix.
      def project_q8_group(encoder : ML::Metal::ComputeEncoder, weights : Tuple,
                           inputs : Tuple, outputs : Tuple, rows : Int32) : Bool
        ensure_open!
        return false unless rows.in?(1..MAX_DECODE_BLOCK_ROWS) && weights.size <= 8
        first = weights[0].not_nil!
        input_buffer = inputs[0].buffer
        output_buffer = outputs[0].not_nil!.buffer
        descriptors = StaticArray(StaticArray(UInt64, 4), 8).new(StaticArray[0_u64, 0_u64, 0_u64, 0_u64])
        groups = 0_i64
        count = 0
        weights.each_with_index do |weight, index|
          next unless weight
          return false unless weight.type.q8_0? && weight.in_dim == first.in_dim &&
                              weight.out_dim % BATCH_TILE == 0 && self.class.projection_supported?(weight)
          input = inputs[index]
          output = outputs[index].not_nil!
          return false unless input.buffer == input_buffer && output.buffer == output_buffer &&
                              view_fits?(input, rows.to_i64 * weight.in_dim) &&
                              view_fits?(output, rows.to_i64 * weight.out_dim)
          groups += weight.out_dim // BATCH_TILE
          descriptors[count] = StaticArray[model_offset(weight.raw).to_u64,
            (input.offset // sizeof(Float32)).to_u64, (output.offset // sizeof(Float32)).to_u64, groups.to_u64]
          count += 1
        end
        return false if groups > Int32::MAX

        batched = rows > 1
        name = batched ? "inkling2_resident_q8_projection_group_batch" : "inkling2_resident_q8_projection_group"
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, SOURCE))
        encoder.set_buffer(@model, 0)
        encoder.set_buffer(input_buffer, 1)
        encoder.set_buffer(output_buffer, 2, ML::Metal::BufferAccess::Write)
        encoder.set_bytes(descriptors.to_unsafe.as(Void*), count * sizeof(StaticArray(UInt64, 4)), 3)
        encoder.set_value(first.in_dim.to_u32, 4)
        encoder.set_value(rows.to_u32, 5) if batched
        encoder.dispatch_threadgroups({groups.to_i32, 1, 1}, {batched ? 64 : 128, 1, 1})
        true
      end

      # Share each activation tile across two same-shaped Q8_0 projections.
      # Separate bindings let wide prefill place their outputs on different
      # scratch pages. The caller provides disjoint input and output views.
      def project_q8_prefill_pair(encoder : ML::Metal::ComputeEncoder,
                                  weights : {QuantWeight, QuantWeight}, input : Inkling2View,
                                  outputs : {Inkling2View, Inkling2View}, rows : Int32) : Bool
        {% if flag?(:aarch64) %}
          ensure_open!
          return false unless rows.in?(MIN_GROUPED_ROWS..(@fast_prefill ? MAX_FAST_GROUPED_ROWS : MAX_GROUPED_ROWS))
          first, second = weights
          return false unless first.in_dim == second.in_dim && first.out_dim == second.out_dim
          return false unless weights.all? { |weight| weight.type.q8_0? && self.class.projection_supported?(weight) }
          return false unless view_fits?(input, rows.to_i64 * first.in_dim) &&
                              outputs.all? { |output| view_fits?(output, rows.to_i64 * first.out_dim) }

          pair64 = rows >= Q8_MATRIX_PAIR64_MIN_ROWS
          tile = pair64 ? 64_i32 : Q8_MATRIX_TILE
          blocked = @fast_prefill && pair64 && rows % tile == 0 && first.out_dim % Q8_MATRIX_TILE == 0
          name = if blocked
                   "inkling2_resident_gemm_q8_0_simd_pair64_blocked"
                 elsif pair64
                   "inkling2_resident_gemm_q8_0_simd_pair64"
                 else
                   "inkling2_resident_gemm_q8_0_simd_pair"
                 end
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, Q8_MATRIX_SOURCE))
          weights.each_with_index do |weight, index|
            encoder.set_buffer(@model, index, offset: model_offset(weight.raw))
          end
          encoder.set_buffer(input.buffer, 2, offset: input.offset)
          outputs.each_with_index do |output, index|
            encoder.set_buffer(output.buffer, 3 + index, ML::Metal::BufferAccess::Write, offset: output.offset)
          end
          encoder.set_value(first.in_dim.to_u32, 5)
          encoder.set_value(first.out_dim.to_u32, 6)
          encoder.set_value(rows.to_u32, 7)
          encoder.dispatch_threadgroups({(first.out_dim + Q8_MATRIX_TILE - 1) // Q8_MATRIX_TILE,
            (rows + tile - 1) // tile, 1}, {256, 1, 1})
          true
        {% else %}
          false
        {% end %}
      end

      # Three independent single-row F32 matvecs. Inputs and outputs are
      # consecutive vectors in their respective scratch views.
      def project_f32_triplet(encoder : ML::Metal::ComputeEncoder,
                              weights : {QuantWeight, QuantWeight, QuantWeight},
                              input : Inkling2View, output : Inkling2View) : Nil
        ensure_open!
        unless self.class.f32_triplet_supported?(weights)
          raise ArgumentError.new("Inkling 2 F32 projection triplet needs three matrices of the same shape")
        end

        first = weights[0]
        ensure_view!(input, checked_bytes(3, first.in_dim, "projection triplet input"))
        ensure_view!(output, checked_bytes(3, first.out_dim, "projection triplet output"))
        offsets = StaticArray(UInt64, 3).new { |index| model_offset(weights[index].raw).to_u64 }
        name = "inkling2_resident_f32_projection_triplet"
        {% if flag?(:aarch64) %}
          if first.in_dim == 4608 && first.out_dim == 64
            name = "inkling2_resident_f32_projection_triplet_u8"
          end
        {% end %}
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, SOURCE))
        encoder.set_buffer(@model, 0)
        encoder.set_buffer(input.buffer, 1, offset: input.offset)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_bytes(offsets.to_unsafe.as(Void*), sizeof(UInt64) * 3, 3)
        encoder.set_value(first.in_dim.to_u32, 4)
        encoder.set_value(first.out_dim.to_u32, 5)
        encoder.dispatch_threadgroups({(first.out_dim + 3) // 4, 3, 1}, {128, 1, 1})
      end

      # Two F32 projections and the controller epilogue share one dispatch.
      # The one-row path keeps its scalar reduction; batched rows match the
      # resident F32 GEMM's four-row float4 accumulator order.
      def project_f32_control_pair(encoder : ML::Metal::ComputeEncoder,
                                   weights : {QuantWeight, QuantWeight},
                                   rank : Inkling2View, input : Inkling2View,
                                   message : Inkling2View, output : Inkling2View,
                                   output_dim : Int32, *, rows : Int32 = 1) : Bool
        ensure_open!
        raise ArgumentError.new("Inkling 2 F32 control pair has no rows") unless rows > 0
        return false if rows > MAX_ROWS_PER_GRID
        return false unless self.class.f32_control_pair_supported?(weights, output_dim)

        first = weights[0]
        rank_elements = rows.to_i64 * first.in_dim.to_i64
        output_elements = rows.to_i64 * output_dim.to_i64
        return false if rank_elements > UInt32::MAX.to_i64 || output_elements > UInt32::MAX.to_i64
        return false unless view_fits?(rank, rank_elements) && view_fits?(input, output_elements) &&
                            view_fits?(message, output_elements) && view_fits?(output, output_elements)
        return false if view_overlaps?(output, output_elements, rank, rank_elements) ||
                        view_overlaps?(output, output_elements, input, output_elements) ||
                        view_overlaps?(output, output_elements, message, output_elements)

        offsets = StaticArray(UInt64, 2).new { |index| model_offset(weights[index].raw).to_u64 }
        name, channel_tile, row_tile = if rows == 1
                                        {"inkling2_resident_f32_control_pair", 4, 1}
                                      elsif f32_control_pair_tiled?(first.in_dim, rows)
                                        {"inkling2_resident_f32_control_pair_coalesced8", 32, 8}
                                      else
                                        {"inkling2_resident_f32_control_pair_batch", 4, 4}
                                      end
        source = SOURCE
        threads = 128
        {% if flag?(:aarch64) %}
          if @fast_prefill && rows >= 64 && f32_control_pair_tiled?(first.in_dim, rows) &&
             offsets.all? { |offset| offset % 16_i64 == 0 } &&
             {rank, input, message, output}.all? { |view| view.offset % 16_i64 == 0 }
            name = "inkling2_resident_f32_control_pair64"
            row_tile = 64
            threads = 256
            source = GAIN_MMA_SOURCE
          end
        {% end %}
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, source))
        encoder.set_buffer(@model, 0)
        encoder.set_buffer(rank.buffer, 1, offset: rank.offset)
        encoder.set_buffer(input.buffer, 2, offset: input.offset)
        encoder.set_buffer(message.buffer, 3, offset: message.offset)
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_bytes(offsets.to_unsafe.as(Void*), sizeof(UInt64) * 2, 5)
        encoder.set_value(first.in_dim.to_u32, 6)
        encoder.set_value(output_dim.to_u32, 7)
        encoder.set_value(rows.to_u32, 8) if rows > 1
        encoder.dispatch_threadgroups({(output_dim + channel_tile - 1) // channel_tile, (rows + row_tile - 1) // row_tile, 1}, {threads, 1, 1})
        true
      end

      # Apply three independent controllers to scalar Q, K, and V. Ranks,
      # messages and outputs are packed in Q/K/V order.
      def project_f32_control_triplet(
        encoder : ML::Metal::ComputeEncoder,
        weights : Tuple({QuantWeight, QuantWeight}, {QuantWeight, QuantWeight}, {QuantWeight, QuantWeight}),
        ranks : Inkling2View, inputs : {Inkling2View, Inkling2View, Inkling2View},
        messages : Inkling2View, output : Inkling2View, output_dim : Int32, rank_dim : Int32,
      ) : Bool
        ensure_open!
        return false unless weights.all? { |pair| pair[0].in_dim == rank_dim && self.class.f32_control_pair_supported?(pair, output_dim) }

        rank_elements = 3_i64 * rank_dim
        input_elements = output_dim.to_i64
        output_elements = 3_i64 * output_dim
        return false unless view_fits?(ranks, rank_elements) && view_fits?(messages, output_elements) &&
                            view_fits?(output, output_elements) && inputs.all? { |view| view_fits?(view, input_elements) }
        return false if view_overlaps?(output, output_elements, ranks, rank_elements) ||
                        view_overlaps?(output, output_elements, messages, output_elements) ||
                        inputs.any? { |view| view_overlaps?(output, output_elements, view, input_elements) }

        offsets = StaticArray(UInt64, 6).new { |index| model_offset(weights[index // 2][index % 2].raw).to_u64 }
        name = "inkling2_resident_f32_control_triplet"
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, SOURCE))
        encoder.set_buffer(@model, 0)
        encoder.set_buffer(ranks.buffer, 1, offset: ranks.offset)
        inputs.each_with_index do |input, index|
          encoder.set_buffer(input.buffer, index + 2, offset: input.offset)
        end
        encoder.set_buffer(messages.buffer, 5, offset: messages.offset)
        encoder.set_buffer(output.buffer, 6, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_bytes(offsets.to_unsafe.as(Void*), sizeof(UInt64) * 6, 7)
        encoder.set_value(rank_dim.to_u32, 8)
        encoder.set_value(output_dim.to_u32, 9)
        encoder.dispatch_threadgroups({1 + (output_dim - 1) // 4, 3, 1}, {128, 1, 1})
        true
      end

      private def f32_control_pair_tiled?(rank_dim : Int32, rows : Int32) : Bool
        {% if flag?(:aarch64) %}
          rank_dim == 64 && rows.in?(MIN_GROUPED_ROWS..(@fast_prefill ? MAX_FAST_GROUPED_ROWS : MAX_GROUPED_ROWS))
        {% else %}
          false
        {% end %}
      end

      # Batched controller.down MMA candidate used only by the validated fast
      # prefill profile. A false return leaves the caller's projection fallback.
      def project_controller_down_mma(encoder : ML::Metal::ComputeEncoder,
                                      weight : QuantWeight, input : Inkling2View,
                                      output : Inkling2View, rows : Int32) : Bool
        ensure_open!
        {% if flag?(:aarch64) %}
          return false unless @fast_prefill && rows.in?(MIN_GROUPED_ROWS..MAX_FAST_GROUPED_ROWS)
          return false unless weight.type.f32? && self.class.projection_supported?(weight)

          input_elements = rows.to_i64 * weight.in_dim.to_i64
          output_elements = rows.to_i64 * weight.out_dim.to_i64
          return false if input_elements > UInt32::MAX.to_i64 || output_elements > UInt32::MAX.to_i64
          return false unless view_fits?(input, input_elements) && view_fits?(output, output_elements)
          return false if view_overlaps?(input, input_elements, output, output_elements)
          return false if input.buffer.handle == @model.handle || output.buffer.handle == @model.handle

          weight_offset = model_offset(weight.raw)
          return false if weight_offset % 16_i64 != 0 || input.offset % 16_i64 != 0

          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(
            "inkling2_resident_f32_controller_down_mma", CONTROLLER_DOWN_MMA_SOURCE,
          ))
          encoder.set_buffer(@model, 0, offset: weight_offset)
          encoder.set_buffer(input.buffer, 1, offset: input.offset)
          encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
          encoder.set_value(weight.in_dim.to_u32, 3)
          encoder.set_value(weight.out_dim.to_u32, 4)
          encoder.set_value(rows.to_u32, 5)
          out_groups = ((weight.out_dim.to_i64 + 31) // 32).to_i32
          row_groups = ((rows.to_i64 + 31) // 32).to_i32
          encoder.dispatch_threadgroups({out_groups, row_groups, 1}, {128, 1, 1})
          true
        {% else %}
          false
        {% end %}
      end

      # Two verifier rows share a weight stream and use the general GEMM's sum order.
      def project_controller_down_rows2(encoder : ML::Metal::ComputeEncoder,
                                        weight : QuantWeight, input : Inkling2View,
                                        output : Inkling2View) : Bool
        ensure_open!
        return false unless weight.type.f32? && self.class.projection_supported?(weight)
        return false unless controller_down_views_supported?(input, output, 2_i64 * weight.in_dim, 2_i64 * weight.out_dim)

        offsets = StaticArray[model_offset(weight.raw).to_u64, 0_u64, 0_u64]
        encode_controller_down_rows(encoder, offsets, input, output, weight.in_dim, weight.out_dim, 1, 2)
        true
      end

      # Encode three controllers in part-major order, with two rows in each part.
      def project_controller_down_triplet_rows2(
        encoder : ML::Metal::ComputeEncoder,
        weights : {QuantWeight, QuantWeight, QuantWeight},
        input : Inkling2View, output : Inkling2View,
      ) : Nil
        project_controller_down_triplet(encoder, weights, input, output, 2)
      end

      # Encode four controller.down rows with the resident F32 GEMM reduction
      # order. A false return leaves the caller's projection fallback intact.
      def project_controller_down_rows4(encoder : ML::Metal::ComputeEncoder,
                                        weight : QuantWeight, input : Inkling2View,
                                        output : Inkling2View) : Bool
        ensure_open!
        return false unless weight.type.f32? && self.class.projection_supported?(weight)

        input_elements = 4_i64 * weight.in_dim.to_i64
        output_elements = 4_i64 * weight.out_dim.to_i64
        return false unless controller_down_views_supported?(input, output, input_elements, output_elements)

        offsets = StaticArray[model_offset(weight.raw).to_u64, 0_u64, 0_u64]
        encode_controller_down_rows(encoder, offsets, input, output, weight.in_dim, weight.out_dim, 1, 4)
        true
      end

      # Encode three same-shaped F32 controller.down projections packed in
      # part-major order, with four contiguous rows in each part.
      def project_controller_down_triplet_rows4(
        encoder : ML::Metal::ComputeEncoder,
        weights : {QuantWeight, QuantWeight, QuantWeight},
        input : Inkling2View, output : Inkling2View,
      ) : Nil
        project_controller_down_triplet(encoder, weights, input, output, 4)
      end

      private def project_controller_down_triplet(
        encoder : ML::Metal::ComputeEncoder,
        weights : {QuantWeight, QuantWeight, QuantWeight},
        input : Inkling2View, output : Inkling2View, rows : Int32,
      ) : Nil
        ensure_open!
        unless self.class.f32_triplet_supported?(weights)
          raise ArgumentError.new("Inkling 2 F32 controller.down triplet needs three matrices of the same shape")
        end

        first = weights[0]
        input_elements = 3_i64 * rows * first.in_dim
        output_elements = 3_i64 * rows * first.out_dim
        unless controller_down_views_supported?(input, output, input_elements, output_elements)
          raise ArgumentError.new("Inkling 2 F32 controller.down triplet views are unsupported")
        end

        offsets = StaticArray(UInt64, 3).new { |index| model_offset(weights[index].raw).to_u64 }
        encode_controller_down_rows(encoder, offsets, input, output, first.in_dim, first.out_dim, 3, rows)
      end

      # Encode router, expert up/gate, SiTU activation, expert down, and
      # ordered top-k combine for every row. All temporary and output views
      # live in the caller's resident scratch arena until its rewind.
      def moe(encoder : ML::Metal::ComputeEncoder, scratch : Inkling2ResidentScratch,
              layer : Inkling2LayerWeights, config : Inkling2Config,
              input : Inkling2View, bias : Inkling2View?, rows : Int32,
              *, decode_block : Bool = false) : Inkling2View
        ensure_open!
        raise ArgumentError.new("Inkling 2 resident MoE has no rows") unless rows > 0
        if decode_block && rows > MAX_DECODE_BLOCK_ROWS
          raise ArgumentError.new("Inkling 2 resident decode MoE supports at most four rows")
        end
        raise ArgumentError.new("Unsupported Inkling 2 resident MoE weights or dimensions") unless self.class.moe_supported?(layer, config)
        ensure_view!(input, checked_bytes(rows, config.n_embd, "MoE input"))
        if router_bias = bias
          ensure_view!(router_bias, checked_bytes(1_i32, config.n_expert, "MoE router bias"))
        elsif layer.router_bias
          raise ArgumentError.new("Inkling 2 resident MoE is missing the router bias view")
        end

        routed_rows = checked_product(rows.to_i64, config.n_expert_used.to_i64, "routed row count")
        raise ArgumentError.new("Inkling 2 resident MoE routed row count exceeds Int32") if routed_rows > Int32::MAX.to_i64
        logits = scratch.take(checked_elements(rows, config.n_expert, "router logits"))
        ids = scratch.take(checked_elements(rows, config.n_expert_used, "selected experts"))
        routing_weights = scratch.take(checked_elements(rows, config.n_expert_used, "routing weights"))
        gated_elements = checked_elements(routed_rows.to_i32, config.expert_dim, "expert activation")
        half_situ = @fast_prefill && !decode_block && grouped_experts?(rows, config.n_expert)
        raise ArgumentError.new("Inkling 2 half SiTU scratch element count must be even") if half_situ && gated_elements % 2 != 0
        gated = scratch.take(half_situ ? gated_elements // 2 : gated_elements)
        down = scratch.take(checked_elements(routed_rows.to_i32, config.n_embd, "expert down"))
        output = scratch.take(checked_elements(rows, config.n_embd, "MoE output"))

        project(encoder, layer.router, input, logits, rows, decode_block: decode_block)
        encode_route(encoder, logits, bias || logits, bias != nil, ids, routing_weights,
          config.n_expert, config.n_expert_used, rows, config.expert_scale)
        # On two- and four-row Mini fast blocks, direct projections cost
        # less than bucketing routes and dispatching grouped projections.
        direct_decode = @fast_prefill && (rows == 2 || rows == MAX_DECODE_BLOCK_ROWS) &&
                        {layer.gate_up.type, layer.down.type}.all? { |type| type.iq4_nl? || type.q8_0? }
        grouped_decode = decode_block && config.n_expert <= 256 && !direct_decode
        grouping = if grouped_decode || grouped_experts?(rows, config.n_expert)
                     tile_limit = if rows >= M64_EXPERT_TILE_ROUTES
                                    M64_EXPERT_TILE_ROUTES
                                  elsif rows > EXPERT_TILE_ROUTES
                                    WIDE_EXPERT_TILE_ROUTES
                                  else
                                    EXPERT_TILE_ROUTES
                                  end
                     tile_routes = Math.min(@prefill_expert_tile_routes, tile_limit)
                     group_expert_routes(encoder, scratch, ids, config.n_expert, rows, routed_rows.to_i32,
                       tile_routes, expert_output_tiles(layer.gate_up), expert_output_tiles(layer.down),
                       indirect: @prefill_indirect_dispatch && !decode_block)
                   end
        pair_plan = nil.as(Inkling2View?)
        if grouping && !decode_block
          encode_grouped_experts(encoder, layer.gate_up, input, gated, grouping, config.n_expert_used,
            purpose: :gate_up, situ: {config.situ_beta, config.situ_linear_beta})
        elsif (rows == 1 || decode_block) && layer.gate_up.type.iq4_nl? && decode_fused_iq4_gate_up?(decode_block)
          situ = {config.situ_beta, config.situ_linear_beta}
          if grouping
            encode_grouped_experts_decode(encoder, layer.gate_up, input, gated, grouping, config.n_expert_used, situ: situ)
          else
            # Both projection kernels can reuse the same x dimension in their
            # indirect grids when they cover the same number of columns.
            columns = (config.expert_dim + 1) // 2
            if decode_block && direct_decode && rows == MAX_DECODE_BLOCK_ROWS &&
               config.n_expert_used == 8 && layer.down.type.iq4_nl? &&
               (layer.down.out_dim + 3) // 4 == columns
              pair_plan = scratch.take_bytes(DECODE_PAIR_PLAN_BYTES)
              encode_decode_expert_pairs(encoder, ids, pair_plan, columns)
            end
            encode_experts_decode_situ(encoder, layer.gate_up, input, ids, gated,
              config.n_expert_used, routed_rows.to_i32, situ, pair_plan)
          end
        else
          gate_up = scratch.take(checked_elements(routed_rows.to_i32, layer.gate_up.out_dim, "expert gate/up"))
          if grouping
            encode_grouped_experts_decode(encoder, layer.gate_up, input, gate_up, grouping, config.n_expert_used)
          else
            encode_experts(encoder, layer.gate_up, input, ids, gate_up,
              config.n_expert_used, routed_rows.to_i32, nil, input_is_routed: false)
          end
          encode_situ(encoder, gate_up, gated, config.expert_dim, routed_rows.to_i32,
            config.situ_beta, config.situ_linear_beta)
        end
        if pair_plan
          encode_experts_decode_down(encoder, layer.down, gated, ids, down, pair_plan)
        elsif decode_block && grouping
          encode_grouped_experts_decode(encoder, layer.down, gated, down, grouping, 1_i32)
        else
          encode_experts(encoder, layer.down, gated, ids, down,
            config.n_expert_used, routed_rows.to_i32, grouping, input_is_routed: true)
        end
        encode_combine(encoder, down, routing_weights, output,
          config.n_embd, config.n_expert_used, rows)
        output
      end

      def close : Nil
        return if @closed
        @closed = true
        @model.release
      end

      private def encode_projection(encoder : ML::Metal::ComputeEncoder, weight : QuantWeight,
                                    weight_offset : Int64, input : ML::MetalBuffer, input_offset : Int64,
                                    output : ML::MetalBuffer, output_offset : Int64, rows : Int32,
                                    pair_output_channels : Bool) : Nil
        if rows == 1 || pair_output_channels
          if pair_output_channels
            name = "inkling2_resident_decode_q8_pair_rows4"
            output_tile = 8
          else
            name = weight.type.f32? ? "simd_mv_f32_f32" : "simd_mv_q8_0_f32"
            {% if flag?(:aarch64) %}
              shape = {weight.in_dim, weight.out_dim}
              if weight.type.f32? && (shape == {2304, 128} || shape == {4608, 64})
                name = "inkling2_resident_f32_projection_u8"
              end
            {% end %}
            output_tile = 4
          end
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, SOURCE))
          encoder.set_buffer(@model, 0, offset: weight_offset)
          encoder.set_buffer(input, 1, offset: input_offset)
          encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write, offset: output_offset)
          encoder.set_value(weight.in_dim.to_u32, 3)
          encoder.set_value(weight.out_dim.to_u32, 4)
          encoder.set_value(1_u32, 5) unless pair_output_channels
          encoder.dispatch_threadgroups({(weight.out_dim + output_tile - 1) // output_tile, 1, 1}, {128, 1, 1})
          return
        end

        name = weight.type.f32? ? "inkling2_resident_gemm_f32" : "inkling2_resident_gemm_q8_0"
        source = SOURCE
        tile = BATCH_TILE
        output_tile = BATCH_TILE
        {% if flag?(:aarch64) %}
          if weight.type.q8_0? && rows >= MIN_GROUPED_ROWS
            name = "inkling2_resident_gemm_q8_0_simd"
            source = Q8_MATRIX_SOURCE
            tile = Q8_MATRIX_TILE
            output_tile = Q8_MATRIX_TILE
            if @fast_prefill && rows >= 512 && rows % Q8_MATRIX_TILE == 0 &&
               weight.out_dim % 64 == 0 && prefill_blocked_q8?
              name = "inkling2_resident_gemm_q8_0_blocked"
              output_tile = 64
            end
          end
        {% end %}
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, source))
        encoder.set_buffer(@model, 0, offset: weight_offset)
        encoder.set_buffer(input, 1, offset: input_offset)
        encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write, offset: output_offset)
        encoder.set_value(weight.in_dim.to_u32, 3)
        encoder.set_value(weight.out_dim.to_u32, 4)
        encoder.set_value(rows.to_u32, 5) unless output_tile == 64
        encoder.dispatch_threadgroups(
          {(weight.out_dim + output_tile - 1) // output_tile, (rows + tile - 1) // tile, 1},
          {128, 1, 1},
        )
      end

      private def prefill_blocked_q8? : Bool
        true
      end

      private def encode_route(encoder : ML::Metal::ComputeEncoder,
                               logits : Inkling2View, bias : Inkling2View,
                               has_bias : Bool,
                               ids : Inkling2View, weights : Inkling2View,
                               n_experts : Int32, k : Int32, rows : Int32,
                               scale : Float32) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile("inkling2_resident_moe_route", SOURCE)
        scratch_bytes = n_experts.to_i64 * 2_i64 * sizeof(Float32).to_i64
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(logits.buffer, 0, offset: logits.offset)
        encoder.set_buffer(bias.buffer, 1, offset: bias.offset)
        encoder.set_buffer(ids.buffer, 2, ML::Metal::BufferAccess::Write, offset: ids.offset)
        encoder.set_buffer(weights.buffer, 3, ML::Metal::BufferAccess::Write, offset: weights.offset)
        encoder.set_value(n_experts.to_u32, 4)
        encoder.set_value(k.to_u32, 5)
        encoder.set_value(scale, 6)
        encoder.set_value(has_bias ? 1_u32 : 0_u32, 7)
        encoder.set_value(rows.to_u32, 8)
        encoder.set_threadgroup_memory(((scratch_bytes + 15) // 16 * 16).to_i32, 0)

        row_base = 0_i32
        while row_base < rows
          count = Math.min(MAX_ROWS_PER_GRID, rows - row_base)
          encoder.set_value(row_base.to_u32, 9)
          encoder.dispatch_threadgroups({1, count, 1}, {32, 1, 1})
          row_base += count
        end
      end

      private def encode_experts(encoder : ML::Metal::ComputeEncoder,
                                 weight : Inkling2ExpertWeights,
                                 input : Inkling2View, ids : Inkling2View,
                                 output : Inkling2View, top_k : Int32,
                                 routed_rows : Int32, grouping : ExpertGrouping?,
                                 *, input_is_routed : Bool) : Nil
        if grouping
          encode_grouped_experts(encoder, weight, input, output, grouping, input_is_routed ? 1_i32 : top_k,
            purpose: input_is_routed ? :down : :gate_up)
          return
        end

        name, threads, output_tile = expert_kernel(weight.type)
        pipeline = ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(@model, 0, offset: model_offset(weight.raw))
        encoder.set_buffer(input.buffer, 1, offset: input.offset)
        encoder.set_buffer(ids.buffer, 2, offset: ids.offset)
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(weight.in_dim.to_u32, 4)
        encoder.set_value(weight.out_dim.to_u32, 5)
        encoder.set_value(weight.expert_bytes.to_u32, 6)
        encoder.set_value(weight.in_dim.to_u32, 7)
        encoder.set_value(top_k.to_u32, 8)
        encoder.set_value(input_is_routed ? 1_u32 : 0_u32, 9)

        routed_base = 0_i32
        while routed_base < routed_rows
          count = Math.min(MAX_ROWS_PER_GRID, routed_rows - routed_base)
          encoder.set_value(routed_base.to_u32, 10)
          encoder.dispatch_threadgroups({(weight.out_dim + output_tile - 1) // output_tile, count, 1}, {threads, 1, 1})
          routed_base += count
        end
      end

      private def decode_fused_iq4_gate_up?(_decode_block : Bool) : Bool
        true
      end

      private def encode_experts_decode_situ(encoder : ML::Metal::ComputeEncoder,
                                             weight : Inkling2ExpertWeights,
                                             input : Inkling2View, ids : Inkling2View,
                                             output : Inkling2View, top_k : Int32,
                                             routed_rows : Int32, situ : {Float32, Float32},
                                             pair_plan : Inkling2View?) : Nil
        width = weight.out_dim // 2
        name = "inkling2_resident_moe_matvec_situ_iq4_nl"
        unless pair_plan
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, DECODE_EXPERT_SOURCE))
        end
        encoder.set_buffer(@model, 0, offset: model_offset(weight.raw))
        encoder.set_buffer(input.buffer, 1, offset: input.offset)
        encoder.set_buffer(ids.buffer, 2, offset: ids.offset)
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(weight.in_dim.to_u32, 4)
        encoder.set_value(width.to_u32, 5)
        encoder.set_value(weight.expert_bytes.to_u32, 6)
        encoder.set_value(top_k.to_u32, 7)
        encoder.set_value(situ[0], 9)
        encoder.set_value(situ[1], 10)
        if pair_plan
          dispatch_decode_expert_pairs(encoder, pair_plan, name)
          return
        end

        routed_base = 0_i32
        while routed_base < routed_rows
          count = Math.min(MAX_ROWS_PER_GRID, routed_rows - routed_base)
          encoder.set_value(routed_base.to_u32, 8)
          encoder.dispatch_threadgroups({(width - 1) // 2 + 1, count, 1}, {64, 1, 1})
          routed_base += count
        end
      end

      private def encode_decode_expert_pairs(encoder : ML::Metal::ComputeEncoder,
                                             ids : Inkling2View, plan : Inkling2View, columns : Int32) : Nil
        name = "inkling2_resident_moe_pair_routes"
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, DECODE_EXPERT_SOURCE))
        encoder.set_buffer(ids.buffer, 0, offset: ids.offset)
        encoder.set_buffer(plan.buffer, 1, ML::Metal::BufferAccess::Write, offset: plan.offset)
        encoder.set_value(columns.to_u32, 2)
        encoder.dispatch_threadgroups({1, 1, 1}, {32, 1, 1})
      end

      private def encode_experts_decode_down(encoder : ML::Metal::ComputeEncoder,
                                             weight : Inkling2ExpertWeights, input : Inkling2View,
                                             ids : Inkling2View, output : Inkling2View, plan : Inkling2View) : Nil
        encoder.set_buffer(@model, 0, offset: model_offset(weight.raw))
        encoder.set_buffer(input.buffer, 1, offset: input.offset)
        encoder.set_buffer(ids.buffer, 2, offset: ids.offset)
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(weight.in_dim.to_u32, 4)
        encoder.set_value(weight.out_dim.to_u32, 5)
        encoder.set_value(weight.expert_bytes.to_u32, 6)
        encoder.set_value(weight.in_dim.to_u32, 7)
        dispatch_decode_expert_pairs(encoder, plan, "inkling2_resident_moe_down_iq4_nl")
      end

      private def dispatch_decode_expert_pairs(encoder : ML::Metal::ComputeEncoder,
                                               plan : Inkling2View, kernel : String) : Nil
        encoder.set_buffer(plan.buffer, 11, offset: plan.offset)
        {"#{kernel}_single", "#{kernel}_pair"}.each_with_index do |name, index|
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, DECODE_EXPERT_SOURCE))
          offset = plan.offset + DECODE_PAIR_GRID_OFFSET + INDIRECT_GRID_BYTES * index
          encoder.dispatch_threadgroups_indirect(plan.buffer, offset, {64, 1, 1})
        end
      end

      private def grouped_experts?(rows : Int32, n_experts : Int32) : Bool
        {% if flag?(:aarch64) %}
          MIN_GROUPED_ROWS <= rows <= (@fast_prefill ? MAX_FAST_GROUPED_ROWS : MAX_GROUPED_ROWS) && n_experts <= 256
        {% else %}
          false
        {% end %}
      end

      private def group_expert_routes(encoder : ML::Metal::ComputeEncoder, scratch : Inkling2ResidentScratch,
                                      ids : Inkling2View, n_experts : Int32, rows : Int32,
                                      routed_rows : Int32, tile_routes : Int32,
                                      gate_tiles : Int32, down_tiles : Int32, *, indirect : Bool) : ExpertGrouping
        routes = scratch.take(n_experts * rows)
        # At most one partial tile per expert; every other tile is full.
        max_tiles = Math.min(routed_rows, n_experts + (routed_rows - 1) // tile_routes)
        split = tile_routes > EXPERT_TILE_ROUTES
        m64 = tile_routes == M64_EXPERT_TILE_ROUTES
        # M64 takes tails wider than M32. Each expert needs at most one
        # tail descriptor across the M16, M32 and M64 maps.
        tiles = scratch.take(1 + 3 * (split ? n_experts : max_tiles))
        wide_tiles = scratch.take(1 + 3 * (m64 ? n_experts : max_tiles)) if split
        m64_tiles = scratch.take(1 + 3 * (routed_rows // M64_EXPERT_TILE_ROUTES + n_experts)) if m64
        grids = scratch.take(m64 ? 18 : (split ? 12 : 6)) if split || indirect

        name = if m64
                 "inkling2_resident_moe_group_routes_split_m64"
               elsif split
                 "inkling2_resident_moe_group_routes_split"
               elsif indirect
                 "inkling2_resident_moe_group_routes_indirect"
               else
                 "inkling2_resident_moe_group_routes"
               end
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, GROUPED_EXPERT_SOURCE))
        encoder.set_buffer(ids.buffer, 0, offset: ids.offset)
        encoder.set_buffer(routes.buffer, 1, ML::Metal::BufferAccess::Write, offset: routes.offset)
        encoder.set_buffer(tiles.buffer, 2, ML::Metal::BufferAccess::Write, offset: tiles.offset)
        encoder.set_value(rows.to_u32, 3)
        encoder.set_value(routed_rows.to_u32, 4)
        encoder.set_value(n_experts.to_u32, 5)
        if wide_tiles
          encoder.set_buffer(wide_tiles.buffer, 6, ML::Metal::BufferAccess::Write, offset: wide_tiles.offset)
        end
        if m64_tiles
          encoder.set_buffer(m64_tiles.buffer, 10, ML::Metal::BufferAccess::Write, offset: m64_tiles.offset)
        end
        if grids
          encoder.set_buffer(grids.buffer, 7, ML::Metal::BufferAccess::Write, offset: grids.offset)
          encoder.set_value(gate_tiles.to_u32, 8)
          encoder.set_value(down_tiles.to_u32, 9)
        end
        encoder.set_threadgroup_memory(((n_experts + 3) // 4) * 16, 0)
        encoder.dispatch_threadgroups({1, 1, 1}, {((n_experts + 31) // 32) * 32, 1, 1})
        ExpertGrouping.new(routes, tiles, max_tiles, grids, wide_tiles, m64_tiles)
      end

      private def encode_grouped_experts(encoder : ML::Metal::ComputeEncoder, weight : Inkling2ExpertWeights,
                                         input : Inkling2View, output : Inkling2View, grouping : ExpertGrouping,
                                         input_route_divisor : Int32, *, purpose : Symbol = :down,
                                         situ : {Float32, Float32}? = nil) : Nil
        # The router writes the gate/up and down triples for the narrow map first.
        grid = situ ? 0 : 3
        grids = grouping.grids
        encode_expert_tiles(encoder, weight, input, output, grouping, grouping.tiles, input_route_divisor,
          situ, tile_routes: EXPERT_TILE_ROUTES, purpose: purpose, indirect_grid: grids.try(&.slice(grid)))
        if wide_tiles = grouping.wide_tiles
          encode_expert_tiles(encoder, weight, input, output, grouping, wide_tiles, input_route_divisor,
            situ, tile_routes: WIDE_EXPERT_TILE_ROUTES, purpose: purpose, indirect_grid: grids.not_nil!.slice(grid + 6))
        end
        if m64_tiles = grouping.m64_tiles
          encode_expert_tiles(encoder, weight, input, output, grouping, m64_tiles, input_route_divisor,
            situ, tile_routes: M64_EXPERT_TILE_ROUTES, purpose: purpose, indirect_grid: grids.not_nil!.slice(grid + 12))
        end
      end

      private def expert_output_tiles(weight : Inkling2ExpertWeights) : Int32
        (weight.out_dim - 1) // EXPERT_TILE_OUTPUTS + 1
      end

      private def encode_expert_tiles(encoder : ML::Metal::ComputeEncoder, weight : Inkling2ExpertWeights,
                                      input : Inkling2View, output : Inkling2View, grouping : ExpertGrouping,
                                      tiles : Inkling2View, input_route_divisor : Int32,
                                      situ : {Float32, Float32}?, *,
                                      tile_routes : Int32, purpose : Symbol = :down,
                                      indirect_grid : Inkling2View? = nil) : Nil
        names = case tile_routes
                when M64_EXPERT_TILE_ROUTES
                  {"inkling2_resident_moe_gemm_q8_0_m64", "inkling2_resident_moe_gemm_situ_q8_0_m64",
                   "inkling2_resident_moe_gemm_iq4_nl_m64", "inkling2_resident_moe_gemm_situ_iq4_nl_m64"}
                when WIDE_EXPERT_TILE_ROUTES
                  {"inkling2_resident_moe_gemm_q8_0_m32", "inkling2_resident_moe_gemm_situ_q8_0_m32",
                   "inkling2_resident_moe_gemm_iq4_nl_m32", "inkling2_resident_moe_gemm_situ_iq4_nl_m32"}
                else
                  {"inkling2_resident_moe_gemm_q8_0", "inkling2_resident_moe_gemm_situ_q8_0",
                   "inkling2_resident_moe_gemm_iq4_nl", "inkling2_resident_moe_gemm_situ_iq4_nl"}
                end
        base = weight.type.iq4_nl? ? 2 : 0
        name = names[base + (situ ? 1 : 0)]
        if @fast_prefill
          name += "_fp16"
          if tile_routes == M64_EXPERT_TILE_ROUTES && situ && weight.type.iq4_nl?
            name += "_bytes"
          end
          name += "_situhalf" if purpose == :gate_up && situ != nil
          name += "_inputhalf" if purpose == :down
          name += "_ping_pong" if tile_routes == M64_EXPERT_TILE_ROUTES
        end
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, GROUPED_EXPERT_SOURCE))
        encoder.set_buffer(@model, 0, offset: model_offset(weight.raw))
        encoder.set_buffer(input.buffer, 1, offset: input.offset)
        encoder.set_buffer(grouping.routes.buffer, 2, offset: grouping.routes.offset)
        encoder.set_buffer(tiles.buffer, 3, offset: tiles.offset)
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(weight.in_dim.to_u32, 5)
        encoder.set_value(weight.out_dim.to_u32, 6)
        encoder.set_value(weight.expert_bytes.to_u32, 7)
        encoder.set_value(input_route_divisor.to_u32, 8)
        if situ
          encoder.set_value(situ[0], 9)
          encoder.set_value(situ[1], 10)
        end
        if indirect_grid
          threads = tile_routes == M64_EXPERT_TILE_ROUTES ? 256 : 128
          encoder.dispatch_threadgroups_indirect(indirect_grid.buffer, indirect_grid.offset, {threads, 1, 1})
        else
          encoder.dispatch_threadgroups({expert_output_tiles(weight), grouping.max_tiles, 1}, {128, 1, 1})
        end
      end

      # Exact low-row grouped matvec for decode blocks. Each expert's selected
      # routes stay independent, but share the packed weight/codebook loads;
      # output scatter uses original flattened route indices to preserve top-k
      # rank order for the later combine.
      private def encode_grouped_experts_decode(encoder : ML::Metal::ComputeEncoder,
                                                weight : Inkling2ExpertWeights,
                                                input : Inkling2View, output : Inkling2View,
                                                grouping : ExpertGrouping,
                                                input_route_divisor : Int32,
                                                *, situ : {Float32, Float32}? = nil) : Nil
        name, threads, output_tile = if situ
                                       {"inkling2_resident_moe_decode_grouped_situ_iq4_nl", 64, 2}
                                     elsif weight.type.iq4_nl?
                                       {"inkling2_resident_moe_decode_grouped_iq4_nl", 64, 4}
                                     else
                                       {"inkling2_resident_moe_decode_grouped_q8_0", 128, 4}
                                     end
        output_dim = situ ? weight.out_dim // 2 : weight.out_dim
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, DECODE_EXPERT_SOURCE))
        encoder.set_buffer(@model, 0, offset: model_offset(weight.raw))
        encoder.set_buffer(input.buffer, 1, offset: input.offset)
        encoder.set_buffer(grouping.routes.buffer, 2, offset: grouping.routes.offset)
        encoder.set_buffer(grouping.tiles.buffer, 3, offset: grouping.tiles.offset)
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(weight.in_dim.to_u32, 5)
        encoder.set_value(output_dim.to_u32, 6)
        encoder.set_value(weight.expert_bytes.to_u32, 7)
        encoder.set_value(input_route_divisor.to_u32, 8)
        if situ
          encoder.set_value(situ[0], 9)
          encoder.set_value(situ[1], 10)
        end
        encoder.dispatch_threadgroups({(output_dim - 1) // output_tile + 1, grouping.max_tiles, 1}, {threads, 1, 1})
      end

      private def encode_situ(encoder : ML::Metal::ComputeEncoder,
                              gate_up : Inkling2View, gated : Inkling2View,
                              width : Int32, routed_rows : Int32,
                              beta : Float32, linear_beta : Float32) : Nil
        total = checked_product(routed_rows.to_i64, width.to_i64, "SiTU elements")
        raise ArgumentError.new("Inkling 2 resident SiTU element count exceeds UInt32") if total > UInt32::MAX.to_i64
        pipeline = ML::Metal::PipelineCache.get_or_compile("inkling2_resident_moe_situ", SOURCE)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(gate_up.buffer, 0, offset: gate_up.offset)
        encoder.set_buffer(gated.buffer, 1, ML::Metal::BufferAccess::Write, offset: gated.offset)
        encoder.set_value(width.to_u32, 2)
        encoder.set_value(total.to_u32, 3)
        encoder.set_value(beta, 5)
        encoder.set_value(linear_beta, 6)

        element_base = 0_i64
        while element_base < total
          count = Math.min(MAX_LINEAR_ELEMENTS_PER_GRID.to_i64, total - element_base)
          encoder.set_value(element_base.to_u32, 4)
          encoder.dispatch_1d(count.to_i32)
          element_base += count
        end
      end

      private def encode_combine(encoder : ML::Metal::ComputeEncoder,
                                 values : Inkling2View, weights : Inkling2View,
                                 output : Inkling2View, dim : Int32, k : Int32,
                                 rows : Int32) : Nil
        total = checked_product(rows.to_i64, dim.to_i64, "MoE combine elements")
        raise ArgumentError.new("Inkling 2 resident MoE output exceeds UInt32 elements") if total > UInt32::MAX.to_i64
        pipeline = ML::Metal::PipelineCache.get_or_compile("inkling2_resident_moe_combine", SOURCE)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(values.buffer, 0, offset: values.offset)
        encoder.set_buffer(weights.buffer, 1, offset: weights.offset)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(dim.to_u32, 3)
        encoder.set_value(k.to_u32, 4)
        encoder.set_value(total.to_u32, 5)

        element_base = 0_i64
        while element_base < total
          count = Math.min(MAX_LINEAR_ELEMENTS_PER_GRID.to_i64, total - element_base)
          encoder.set_value(element_base.to_u32, 6)
          encoder.dispatch_1d(count.to_i32)
          element_base += count
        end
      end

      private def expert_kernel(type : TensorType) : {String, Int32, Int32}
        case type
        when .iq4_nl? then {"inkling2_resident_moe_matvec_iq4_nl", 64, 4}
        when .q8_0?   then {"inkling2_resident_moe_matvec_q8_0", 128, 4}
        else
          raise ArgumentError.new("Unsupported Inkling 2 resident expert type #{type}")
        end
      end

      private def self.expert_supported?(weight : Inkling2ExpertWeights, n_experts : Int32) : Bool
        return false unless weight.in_dim > 0 && weight.out_dim > 0 && weight.n_expert == n_experts
        return false unless weight.in_dim % 32 == 0

        bytes_per_row = (weight.in_dim // 32).to_i64 * case weight.type
                                                    when .iq4_nl? then 18_i64
                                                    when .q8_0?   then 34_i64
                                                    else               return false
                                                    end
        return false if bytes_per_row > Int64::MAX // weight.out_dim.to_i64
        bytes_per_expert = bytes_per_row * weight.out_dim.to_i64
        return false if bytes_per_expert > Int64::MAX // n_experts.to_i64
        weight.expert_bytes.to_i64 == bytes_per_expert &&
          weight.raw.size.to_i64 == bytes_per_expert * n_experts.to_i64
      end

      private def ensure_view!(view : Inkling2View, bytes : Int64) : Nil
        unless view.offset >= 0 && bytes >= 0 && view.offset <= view.buffer.size && bytes <= view.buffer.size - view.offset
          raise ArgumentError.new("Inkling 2 resident view exceeds its Metal buffer")
        end
      end

      private def view_fits?(view : Inkling2View, elements : Int64) : Bool
        return false unless elements > 0 && view.offset >= 0 && view.offset % sizeof(Float32).to_i64 == 0
        bytes = elements * sizeof(Float32).to_i64
        view.offset <= view.buffer.size && bytes <= view.buffer.size - view.offset
      end

      private def controller_down_views_supported?(input : Inkling2View, output : Inkling2View,
                                                           input_elements : Int64, output_elements : Int64) : Bool
        return false if input_elements > UInt32::MAX.to_i64 || output_elements > UInt32::MAX.to_i64
        return false unless view_fits?(input, input_elements) && view_fits?(output, output_elements)
        return false if view_overlaps?(input, input_elements, output, output_elements)
        return false if input.buffer.handle == @model.handle || output.buffer.handle == @model.handle

        true
      end

      private def encode_controller_down_rows(encoder : ML::Metal::ComputeEncoder,
                                              offsets : StaticArray(UInt64, 3),
                                              input : Inkling2View, output : Inkling2View,
                                              in_dim : Int32, out_dim : Int32, parts : Int32, rows : Int32) : Nil
        if rows == 2
          kernel = "inkling2_resident_f32_controller_down_rows2"
          groups = 1 + (out_dim - 1) // 2
          threads = 64
        else
          kernel = "inkling2_resident_f32_controller_down_rows4"
          groups = out_dim
          threads = 32
        end
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(kernel, SOURCE))
        encoder.set_buffer(@model, 0)
        encoder.set_buffer(input.buffer, 1, offset: input.offset)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_bytes(offsets.to_unsafe.as(Void*), sizeof(UInt64) * 3, 3)
        encoder.set_value(in_dim.to_u32, 4)
        encoder.set_value(out_dim.to_u32, 5)
        encoder.dispatch_threadgroups({groups, parts, 1}, {threads, 1, 1})
      end

      private def view_overlaps?(left : Inkling2View, left_elements : Int64,
                                 right : Inkling2View, right_elements : Int64) : Bool
        return false unless left.buffer.handle == right.buffer.handle
        left_end = left.offset + left_elements * sizeof(Float32).to_i64
        right_end = right.offset + right_elements * sizeof(Float32).to_i64
        left.offset < right_end && right.offset < left_end
      end

      private def checked_bytes(rows : Int32, width : Int32, label : String) : Int64
        raise ArgumentError.new("Inkling 2 resident #{label} dimensions must be positive") unless rows > 0 && width > 0
        elements = checked_product(rows.to_i64, width.to_i64, label)
        raise ArgumentError.new("Inkling 2 resident #{label} exceeds UInt32 elements") if elements > UInt32::MAX.to_i64
        checked_product(elements, sizeof(Float32).to_i64, label)
      end

      private def checked_elements(rows : Int32, width : Int32, label : String) : Int
        elements = checked_product(rows.to_i64, width.to_i64, label)
        raise ArgumentError.new("Inkling 2 resident #{label} exceeds UInt32 elements") if elements > UInt32::MAX.to_i64
        elements.to_i
      end

      private def checked_product(a : Int64, b : Int64, label : String) : Int64
        raise ArgumentError.new("Inkling 2 resident #{label} overflows") if a < 0 || b < 0 || (b > 0 && a > Int64::MAX // b)
        a * b
      end

      private def model_offset(raw : Bytes) : Int64
        address = raw.to_unsafe.address.to_u64
        size = raw.size.to_u64
        if address < @base || size > @file_size || address - @base > @file_size - size
          raise ArgumentError.new("Inkling 2 resident tensor is outside the mapped GGUF")
        end
        (address - @base).to_i64
      end

      private def ensure_open! : Nil
        raise "Inkling 2 resident linear backend is closed" if @closed
      end
    end
  {% end %}
end
