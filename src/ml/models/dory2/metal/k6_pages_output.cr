require "./k6_pages_pack"

module ML::Dory2::Metal
  struct K6PagesPrefix
    private OUTPUT_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/decoder.metal") }} + "\n" +
                            {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/k6_pages_output.metal") }}
    private OUTPUT_STATES_PIPELINE     = "dory2_k6_pages_output_states"
    private OUTPUT_SUFFIX_PIPELINE     = "dory2_k6_pages_output_suffix"
    private OUTPUT_GAINS_PIPELINE      = "dory2_k6_pages_output_gains"
    private OUTPUT_REDUCE_PIPELINE     = "dory2_k6_pages_output_reduce"
    private JOINT_SUFFIX_PIPELINE      = "dory2_k6_pages_joint_suffix"
    private JOINT_GAINS_PIPELINE       = "dory2_k6_pages_joint_gains"
    private JOINT_REDUCE_PIPELINE      = "dory2_k6_pages_joint_reduce"
    private JOINT_ERRORS_PIPELINE      = "dory2_k6_pages_joint_errors"
    private JOINT_HEAD_REDUCE_PIPELINE = "dory2_k6_pages_joint_head_reduce"

    private OUTPUT_QUERY_ROWS          =  8
    private OUTPUT_QUERY_HEADS         = 24
    private OUTPUT_QUERY_COUNT         = OUTPUT_QUERY_ROWS * OUTPUT_QUERY_HEADS
    private OUTPUT_QUERY_TILE          =       8
    private OUTPUT_STATE_COUNT         =       4
    private OUTPUT_STATE_VECTORS       =      33
    private OUTPUT_MAX_ROWS            = 262_144
    private OUTPUT_INPUT_BYTES_PER_ROW = 8 * 128 * 2 * sizeof(UInt16)
    private OUTPUT_QUERY_BYTES         = OUTPUT_QUERY_ROWS * 3072 * sizeof(Float32)
    private OUTPUT_STATE_BYTES         = OUTPUT_STATE_COUNT * OUTPUT_STATE_VECTORS * 4 * sizeof(Float32)

    # Bytes simultaneously held by the tiled prefix/suffix workspace, per-query
    # gains, final score readback, and finite-status word. The dense cache and
    # query views are borrowed and no full KV staging copy is allocated.
    def self.output_scratch_bytes(rows : Int32, visible : Int32) : Int64
      validate_output_dimensions!(rows, visible)
      pages = (visible.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS
      cold_pages = (rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS
      query_tile = Math.min(OUTPUT_QUERY_TILE, OUTPUT_QUERY_COUNT).to_i64
      states = query_tile * pages * OUTPUT_STATE_BYTES
      gains = OUTPUT_QUERY_COUNT.to_i64 * cold_pages * 2 * sizeof(Float32)
      scores = cold_pages * HEADS * 2 * sizeof(Float32)
      states + gains + scores + sizeof(UInt32)
    end

    # Score K4+V4 and K6+V6 replacements against exact dense FP16 attention
    # for eight captured query positions spanning the hot suffix. Results are
    # ordered by cold page, then KV head, with one {K4+V4 SSE, K6+V6 SSE} pair.
    def self.output_scores(cache : View, rows : Int32, visible : Int32,
                           queries : View, query_span : Int32 = 8) : Array(Tuple(Float32, Float32))
      validate_output_dimensions!(rows, visible, query_span)
      source_bytes = visible.to_i64 * OUTPUT_INPUT_BYTES_PER_ROW
      unless cache.buffer.valid? && cache.offset % 8 == 0 && cache.size >= source_bytes
        raise ArgumentError.new("Invalid Dory2 K6 page output source view")
      end
      unless queries.buffer.valid? && queries.offset % 16 == 0 && queries.size == OUTPUT_QUERY_BYTES
        raise ArgumentError.new("Invalid Dory2 K6 page output query view")
      end

      pages = ((visible.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
      cold_pages = ((rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
      entries = cold_pages * HEADS
      state_bytes = (Math.min(OUTPUT_QUERY_TILE, OUTPUT_QUERY_COUNT).to_i64 * pages * OUTPUT_STATE_BYTES)
      gain_bytes = OUTPUT_QUERY_COUNT.to_i64 * cold_pages * 2 * sizeof(Float32)
      score_bytes = entries.to_i64 * 2 * sizeof(Float32)

      state_pipeline = ML::Metal::PipelineCache.get_or_compile(OUTPUT_STATES_PIPELINE, OUTPUT_SOURCE)
      suffix_pipeline = ML::Metal::PipelineCache.get_or_compile(OUTPUT_SUFFIX_PIPELINE, OUTPUT_SOURCE)
      gains_pipeline = ML::Metal::PipelineCache.get_or_compile(OUTPUT_GAINS_PIPELINE, OUTPUT_SOURCE)
      reduce_pipeline = ML::Metal::PipelineCache.get_or_compile(OUTPUT_REDUCE_PIPELINE, OUTPUT_SOURCE)
      {state_pipeline, suffix_pipeline, gains_pipeline, reduce_pipeline}.each do |pipeline|
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 32
          raise "Unsupported SIMD layout for Dory2 K6 page output scoring"
        end
      end

      states : ML::MetalBuffer? = nil
      gains : ML::MetalBuffer? = nil
      output : ML::MetalBuffer? = nil
      status : ML::MetalBuffer? = nil
      begin
        states = ML::MetalBuffer.new(state_bytes, ML::StorageMode::Private)
        gains = ML::MetalBuffer.new(gain_bytes, ML::StorageMode::Private)
        output = ML::MetalBuffer.new(score_bytes, ML::StorageMode::Shared)
        status = ML::MetalBuffer.new(sizeof(UInt32).to_i64, ML::StorageMode::Shared)
        status_pointer = status.not_nil!.contents.as(UInt32*)
        status_pointer[0] = 0_u32

        ML::Metal::Dispatch.execute(state_pipeline) do |encoder|
          query_start = 0
          while query_start < OUTPUT_QUERY_COUNT
            query_tile = Math.min(OUTPUT_QUERY_TILE, OUTPUT_QUERY_COUNT - query_start)
            encoder.set_pipeline(state_pipeline)
            cache.bind(encoder, 0)
            queries.bind(encoder, 1)
            encoder.set_buffer(states.not_nil!, 2, ML::Metal::BufferAccess::Write)
            encoder.set_buffer(status.not_nil!, 3, ML::Metal::BufferAccess::ReadWrite)
            encoder.set_value(rows.to_u32, 4)
            encoder.set_value(visible.to_u32, 5)
            encoder.set_value(pages.to_u32, 6)
            encoder.set_value(query_start.to_u32, 7)
            encoder.set_value(query_span.to_u32, 8)
            encoder.dispatch_threadgroups({pages, query_tile, 1}, {32, 1, 1})

            encoder.set_pipeline(suffix_pipeline)
            encoder.set_buffer(states.not_nil!, 0, ML::Metal::BufferAccess::ReadWrite)
            encoder.set_value(pages.to_u32, 1)
            encoder.set_value(cold_pages.to_u32, 2)
            encoder.dispatch_threadgroups({query_tile, 1, 1}, {32, 1, 1})

            encoder.set_pipeline(gains_pipeline)
            encoder.set_buffer(states.not_nil!, 0)
            encoder.set_buffer(gains.not_nil!, 1, ML::Metal::BufferAccess::Write)
            encoder.set_buffer(status.not_nil!, 2, ML::Metal::BufferAccess::ReadWrite)
            encoder.set_value(pages.to_u32, 3)
            encoder.set_value(cold_pages.to_u32, 4)
            encoder.set_value(query_start.to_u32, 5)
            encoder.dispatch_threadgroups({query_tile, 1, 1}, {32, 1, 1})
            query_start += query_tile
          end

          encoder.set_pipeline(reduce_pipeline)
          encoder.set_buffer(gains.not_nil!, 0)
          encoder.set_buffer(output.not_nil!, 1, ML::Metal::BufferAccess::Write)
          encoder.set_value(cold_pages.to_u32, 2)
          encoder.dispatch_threadgroups({cold_pages, HEADS, 1}, {32, 1, 1})
        end
        errors = status_pointer[0]
        raise ArgumentError.new("Dory2 K6 page output inputs must be finite") if (errors & 1_u32) != 0
        raise ArgumentError.new("Dory2 K6 page output quantizer overflow") if (errors & 2_u32) != 0
        raise ArgumentError.new("Dory2 K6 page output attention score overflow") if (errors & 8_u32) != 0
        raise "Invalid Dory2 K6 page output status" unless errors == 0_u32

        pointer = output.not_nil!.contents.as(Float32*)
        Array(Tuple(Float32, Float32)).new(entries) do |index|
          score4 = pointer[index * 2]
          score6 = pointer[index * 2 + 1]
          unless score4.finite? && score6.finite? && score4 >= 0.0_f32 && score6 >= 0.0_f32
            raise IO::Error.new("Nonfinite or negative Dory2 K6 page output score")
          end
          {score4, score6}
        end
      ensure
        status.try(&.release)
        output.try(&.release)
        gains.try(&.release)
        states.try(&.release)
      end
    end

    # For every cold page/head, return the actual total attention SSE after
    # replacing only that entry with K4, K6, or dense FP16. Other cold entries
    # remain at `modes`; query rows are the final eight causal positions.
    def self.joint_scores(cache : View, rows : Int32, visible : Int32,
                          queries : View, modes : Array(UInt8)) : Array(Tuple(Float32, Float32, Float32))
      validate_joint_inputs!(cache, rows, visible, queries, modes)
      pages = ((visible.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
      cold_pages = ((rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
      entries = cold_pages * HEADS
      state_bytes = Math.min(OUTPUT_QUERY_TILE, OUTPUT_QUERY_COUNT).to_i64 * pages * OUTPUT_STATE_BYTES
      gain_bytes = OUTPUT_QUERY_COUNT.to_i64 * cold_pages * 3 * sizeof(Float32)
      score_bytes = entries.to_i64 * 3 * sizeof(Float32)

      state_pipeline = ML::Metal::PipelineCache.get_or_compile(OUTPUT_STATES_PIPELINE, OUTPUT_SOURCE)
      suffix_pipeline = ML::Metal::PipelineCache.get_or_compile(JOINT_SUFFIX_PIPELINE, OUTPUT_SOURCE)
      gains_pipeline = ML::Metal::PipelineCache.get_or_compile(JOINT_GAINS_PIPELINE, OUTPUT_SOURCE)
      reduce_pipeline = ML::Metal::PipelineCache.get_or_compile(JOINT_REDUCE_PIPELINE, OUTPUT_SOURCE)
      {state_pipeline, suffix_pipeline, gains_pipeline, reduce_pipeline}.each do |pipeline|
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 32
          raise "Unsupported SIMD layout for Dory2 K6 joint page scoring"
        end
      end

      states : ML::MetalBuffer? = nil
      mode_buffer : ML::MetalBuffer? = nil
      gains : ML::MetalBuffer? = nil
      output : ML::MetalBuffer? = nil
      status : ML::MetalBuffer? = nil
      begin
        states = ML::MetalBuffer.new(state_bytes, ML::StorageMode::Private)
        mode_buffer = ML::MetalBuffer.new(modes.size.to_i64, ML::StorageMode::Shared)
        mode_buffer.not_nil!.contents.as(UInt8*).copy_from(modes.to_unsafe, modes.size)
        gains = ML::MetalBuffer.new(gain_bytes, ML::StorageMode::Private)
        output = ML::MetalBuffer.new(score_bytes, ML::StorageMode::Shared)
        status = ML::MetalBuffer.new(sizeof(UInt32).to_i64, ML::StorageMode::Shared)
        status_pointer = status.not_nil!.contents.as(UInt32*)
        status_pointer[0] = 0_u32

        ML::Metal::Dispatch.execute(state_pipeline) do |encoder|
          query_start = 0
          while query_start < OUTPUT_QUERY_COUNT
            query_tile = Math.min(OUTPUT_QUERY_TILE, OUTPUT_QUERY_COUNT - query_start)
            encoder.set_pipeline(state_pipeline)
            cache.bind(encoder, 0)
            queries.bind(encoder, 1)
            encoder.set_buffer(states.not_nil!, 2, ML::Metal::BufferAccess::Write)
            encoder.set_buffer(status.not_nil!, 3, ML::Metal::BufferAccess::ReadWrite)
            encoder.set_value(rows.to_u32, 4)
            encoder.set_value(visible.to_u32, 5)
            encoder.set_value(pages.to_u32, 6)
            encoder.set_value(query_start.to_u32, 7)
            encoder.set_value(OUTPUT_QUERY_ROWS.to_u32, 8)
            encoder.dispatch_threadgroups({pages, query_tile, 1}, {32, 1, 1})

            encoder.set_pipeline(suffix_pipeline)
            encoder.set_buffer(states.not_nil!, 0, ML::Metal::BufferAccess::ReadWrite)
            encoder.set_buffer(mode_buffer.not_nil!, 1)
            encoder.set_value(pages.to_u32, 2)
            encoder.set_value(cold_pages.to_u32, 3)
            encoder.set_value(query_start.to_u32, 4)
            encoder.dispatch_threadgroups({query_tile, 1, 1}, {32, 1, 1})

            encoder.set_pipeline(gains_pipeline)
            encoder.set_buffer(states.not_nil!, 0)
            encoder.set_buffer(mode_buffer.not_nil!, 1)
            encoder.set_buffer(gains.not_nil!, 2, ML::Metal::BufferAccess::Write)
            encoder.set_buffer(status.not_nil!, 3, ML::Metal::BufferAccess::ReadWrite)
            encoder.set_value(pages.to_u32, 4)
            encoder.set_value(cold_pages.to_u32, 5)
            encoder.set_value(query_start.to_u32, 6)
            encoder.dispatch_threadgroups({query_tile, 1, 1}, {32, 1, 1})
            query_start += query_tile
          end

          encoder.set_pipeline(reduce_pipeline)
          encoder.set_buffer(gains.not_nil!, 0)
          encoder.set_buffer(output.not_nil!, 1, ML::Metal::BufferAccess::Write)
          encoder.set_value(cold_pages.to_u32, 2)
          encoder.dispatch_threadgroups({cold_pages, HEADS, 1}, {32, 1, 1})
        end

        errors = status_pointer[0]
        raise ArgumentError.new("Dory2 K6 joint page inputs must be finite") if (errors & 1_u32) != 0
        raise ArgumentError.new("Dory2 K6 joint page quantizer overflow") if (errors & 2_u32) != 0
        raise ArgumentError.new("Dory2 K6 joint attention score overflow") if (errors & 8_u32) != 0
        raise "Invalid Dory2 K6 joint page status" unless errors == 0_u32

        pointer = output.not_nil!.contents.as(Float32*)
        Array(Tuple(Float32, Float32, Float32)).new(entries) do |index|
          score4 = pointer[index * 3]
          score6 = pointer[index * 3 + 1]
          score16 = pointer[index * 3 + 2]
          unless score4.finite? && score6.finite? && score16.finite? &&
                 score4 >= 0.0_f32 && score6 >= 0.0_f32 && score16 >= 0.0_f32
            raise IO::Error.new("Nonfinite or negative Dory2 K6 joint page score")
          end
          {score4, score6, score16}
        end
      ensure
        status.try(&.release)
        output.try(&.release)
        gains.try(&.release)
        mode_buffer.try(&.release)
        states.try(&.release)
      end
    end

    # Return the eight KV-head SSE pairs for fully mixed baseline and proposal
    # maps. Each frame is merged left-to-right in page order against dense FP16.
    def self.joint_errors(cache : View, rows : Int32, visible : Int32,
                          queries : View, baseline : Array(UInt8),
                          proposal : Array(UInt8)) : Array(Tuple(Float32, Float32))
      validate_joint_inputs!(cache, rows, visible, queries, baseline)
      validate_joint_modes!(proposal, ((rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32 * HEADS)
      pages = ((visible.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
      cold_pages = ((rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
      state_bytes = Math.min(OUTPUT_QUERY_TILE, OUTPUT_QUERY_COUNT).to_i64 * pages * OUTPUT_STATE_BYTES
      partial_bytes = OUTPUT_QUERY_COUNT.to_i64 * 2 * sizeof(Float32)
      score_bytes = HEADS.to_i64 * 2 * sizeof(Float32)

      state_pipeline = ML::Metal::PipelineCache.get_or_compile(OUTPUT_STATES_PIPELINE, OUTPUT_SOURCE)
      errors_pipeline = ML::Metal::PipelineCache.get_or_compile(JOINT_ERRORS_PIPELINE, OUTPUT_SOURCE)
      reduce_pipeline = ML::Metal::PipelineCache.get_or_compile(JOINT_HEAD_REDUCE_PIPELINE, OUTPUT_SOURCE)
      {state_pipeline, errors_pipeline, reduce_pipeline}.each do |pipeline|
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 32
          raise "Unsupported SIMD layout for Dory2 K6 joint error scoring"
        end
      end

      states : ML::MetalBuffer? = nil
      baseline_buffer : ML::MetalBuffer? = nil
      proposal_buffer : ML::MetalBuffer? = nil
      partials : ML::MetalBuffer? = nil
      output : ML::MetalBuffer? = nil
      status : ML::MetalBuffer? = nil
      begin
        states = ML::MetalBuffer.new(state_bytes, ML::StorageMode::Private)
        baseline_buffer = ML::MetalBuffer.new(baseline.size.to_i64, ML::StorageMode::Shared)
        baseline_buffer.not_nil!.contents.as(UInt8*).copy_from(baseline.to_unsafe, baseline.size)
        proposal_buffer = ML::MetalBuffer.new(proposal.size.to_i64, ML::StorageMode::Shared)
        proposal_buffer.not_nil!.contents.as(UInt8*).copy_from(proposal.to_unsafe, proposal.size)
        partials = ML::MetalBuffer.new(partial_bytes, ML::StorageMode::Private)
        output = ML::MetalBuffer.new(score_bytes, ML::StorageMode::Shared)
        status = ML::MetalBuffer.new(sizeof(UInt32).to_i64, ML::StorageMode::Shared)
        status_pointer = status.not_nil!.contents.as(UInt32*)
        status_pointer[0] = 0_u32

        ML::Metal::Dispatch.execute(state_pipeline) do |encoder|
          query_start = 0
          while query_start < OUTPUT_QUERY_COUNT
            query_tile = Math.min(OUTPUT_QUERY_TILE, OUTPUT_QUERY_COUNT - query_start)
            encoder.set_pipeline(state_pipeline)
            cache.bind(encoder, 0)
            queries.bind(encoder, 1)
            encoder.set_buffer(states.not_nil!, 2, ML::Metal::BufferAccess::Write)
            encoder.set_buffer(status.not_nil!, 3, ML::Metal::BufferAccess::ReadWrite)
            encoder.set_value(rows.to_u32, 4)
            encoder.set_value(visible.to_u32, 5)
            encoder.set_value(pages.to_u32, 6)
            encoder.set_value(query_start.to_u32, 7)
            encoder.set_value(OUTPUT_QUERY_ROWS.to_u32, 8)
            encoder.dispatch_threadgroups({pages, query_tile, 1}, {32, 1, 1})

            encoder.set_pipeline(errors_pipeline)
            encoder.set_buffer(states.not_nil!, 0)
            encoder.set_buffer(baseline_buffer.not_nil!, 1)
            encoder.set_buffer(proposal_buffer.not_nil!, 2)
            encoder.set_buffer(partials.not_nil!, 3, ML::Metal::BufferAccess::Write)
            encoder.set_buffer(status.not_nil!, 4, ML::Metal::BufferAccess::ReadWrite)
            encoder.set_value(pages.to_u32, 5)
            encoder.set_value(cold_pages.to_u32, 6)
            encoder.set_value(query_start.to_u32, 7)
            encoder.dispatch_threadgroups({query_tile, 1, 1}, {32, 1, 1})
            query_start += query_tile
          end

          encoder.set_pipeline(reduce_pipeline)
          encoder.set_buffer(partials.not_nil!, 0)
          encoder.set_buffer(output.not_nil!, 1, ML::Metal::BufferAccess::Write)
          encoder.dispatch_threadgroups({HEADS, 1, 1}, {32, 1, 1})
        end

        errors = status_pointer[0]
        raise ArgumentError.new("Dory2 K6 joint page inputs must be finite") if (errors & 1_u32) != 0
        raise ArgumentError.new("Dory2 K6 joint page quantizer overflow") if (errors & 2_u32) != 0
        raise ArgumentError.new("Dory2 K6 joint attention score overflow") if (errors & 8_u32) != 0
        raise "Invalid Dory2 K6 joint page status" unless errors == 0_u32

        pointer = output.not_nil!.contents.as(Float32*)
        Array(Tuple(Float32, Float32)).new(HEADS) do |head|
          baseline_error = pointer[head * 2]
          proposal_error = pointer[head * 2 + 1]
          unless baseline_error.finite? && proposal_error.finite? &&
                 baseline_error >= 0.0_f32 && proposal_error >= 0.0_f32
            raise IO::Error.new("Nonfinite or negative Dory2 K6 joint head score")
          end
          {baseline_error, proposal_error}
        end
      ensure
        status.try(&.release)
        output.try(&.release)
        partials.try(&.release)
        proposal_buffer.try(&.release)
        baseline_buffer.try(&.release)
        states.try(&.release)
      end
    end

    # Peak bytes for joint scoring/error buffers, including the existing output
    # scorer's peak as a lower bound. Borrowed dense cache/query views are not
    # included, and no dense KV staging allocation is made.
    def self.joint_scratch_bytes(rows : Int32, visible : Int32) : Int64
      validate_output_dimensions!(rows, visible)
      pages = (visible.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS
      cold_pages = (rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS
      query_tile = Math.min(OUTPUT_QUERY_TILE, OUTPUT_QUERY_COUNT).to_i64
      states = query_tile * pages * OUTPUT_STATE_BYTES
      entries = cold_pages * HEADS
      mode_bytes = entries * sizeof(UInt8)
      joint_gains = OUTPUT_QUERY_COUNT.to_i64 * cold_pages * 3 * sizeof(Float32)
      joint_scores = entries * 3 * sizeof(Float32)
      score_peak = states + mode_bytes + joint_gains + joint_scores + sizeof(UInt32)
      error_modes = mode_bytes * 2
      error_partials = OUTPUT_QUERY_COUNT.to_i64 * 2 * sizeof(Float32)
      head_scores = HEADS.to_i64 * 2 * sizeof(Float32)
      error_peak = states + error_modes + error_partials + head_scores + sizeof(UInt32)
      Math.max(output_scratch_bytes(rows, visible), Math.max(score_peak, error_peak))
    end

    private def self.validate_output_dimensions!(rows : Int32, visible : Int32,
                                                 query_span : Int32 = OUTPUT_QUERY_ROWS) : Nil
      unless rows.in?(1..OUTPUT_MAX_ROWS) && visible.in?(8..OUTPUT_MAX_ROWS) &&
             visible - rows >= OUTPUT_QUERY_ROWS && query_span.in?(OUTPUT_QUERY_ROWS..(visible - rows))
        raise ArgumentError.new("Dory2 K6 page output requires a query span from eight through the hot suffix length")
      end
    end

    private def self.validate_joint_inputs!(cache : View, rows : Int32, visible : Int32,
                                            queries : View, modes : Array(UInt8)) : Nil
      validate_output_dimensions!(rows, visible)
      cold_pages = ((rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
      validate_joint_modes!(modes, cold_pages * HEADS)
      source_bytes = visible.to_i64 * OUTPUT_INPUT_BYTES_PER_ROW
      unless cache.buffer.valid? && cache.offset % 8 == 0 && cache.size >= source_bytes
        raise ArgumentError.new("Invalid Dory2 K6 joint page output source view")
      end
      unless queries.buffer.valid? && queries.offset % 16 == 0 && queries.size == OUTPUT_QUERY_BYTES
        raise ArgumentError.new("Invalid Dory2 K6 joint page output query view")
      end
    end

    private def self.validate_joint_modes!(modes : Array(UInt8), entries : Int32) : Nil
      unless modes.size == entries && modes.all? { |mode| mode.in?(4_u8, 6_u8, 16_u8) }
        raise ArgumentError.new("Dory2 K6 joint page modes must contain one 4, 6, or 16 per cold page/head")
      end
    end
  end
end
