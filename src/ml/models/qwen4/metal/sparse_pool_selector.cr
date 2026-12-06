require "./expert_projection"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # Exact, stable top-k selection for a single long-context query.
    struct SparsePoolSelector
      alias View = ExpertProjection::View

      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/attention_sparse_select.metal") }}
      private MIN_POOLS = 6_144
      private MAX_POOLS = 262_144
      private TILE = 1_024
      private THREADS = 128
      private BINS = 256
      private STATE_BYTES = 2_i64 * sizeof(UInt32)

      @histogram : ML::Metal::ComputePipeline
      @cutoff : ML::Metal::ComputePipeline
      @count : ML::Metal::ComputePipeline
      @scatter : ML::Metal::ComputePipeline

      def self.supports?(pools : Int32) : Bool
        pools.in?(MIN_POOLS..MAX_POOLS)
      end

      def self.workspace_bytes(capacity : Int32) : Int64
        return 0_i64 if capacity < MIN_POOLS
        blocks = (Math.min(capacity, MAX_POOLS) + TILE - 1) // TILE
        blocks.to_i64 * BINS * sizeof(UInt32) + STATE_BYTES
      end

      def initialize
        @histogram = pipeline("qwen4_qsa_wide_histogram", THREADS)
        @cutoff = pipeline("qwen4_qsa_wide_radix_cutoff", BINS)
        @count = pipeline("qwen4_qsa_wide_count", THREADS)
        @scatter = pipeline("qwen4_qsa_wide_scatter", THREADS)
      end

      def encode(encoder : ML::Metal::ComputeEncoder, scores : View, selected : View, scratch : View,
                 token_count : Int32, top : Int32, ratio : Int32) : Nil
        raise ArgumentError.new("Qwen4 sparse pool ratio must be positive") unless ratio > 0
        pools, tail = token_count.divmod(ratio)
        unless self.class.supports?(pools) && top > 0 && top < pools
          raise ArgumentError.new("Unsupported Qwen4 wide sparse pool selection")
        end
        histogram_bytes = self.class.workspace_bytes(pools) - STATE_BYTES
        blocks = (histogram_bytes // (BINS * sizeof(UInt32))).to_i32
        scores.validate!(pools.to_i64 * sizeof(Float32), "Qwen4 sparse scores")
        selected.validate!((top.to_i64 * ratio + tail) * sizeof(UInt32), "Qwen4 selected tokens")
        scratch.validate!(histogram_bytes + STATE_BYTES, "Qwen4 wide sparse scratch")
        state_offset = scratch.offset + histogram_bytes

        # The first pass initializes the prefix and rank. The remaining passes
        # refine the exact FP32 cutoff one byte at a time.
        {24_u32, 16_u32, 8_u32, 0_u32}.each do |shift|
          encoder.set_pipeline(@histogram)
          encoder.set_buffer(scores.buffer, 0, offset: scores.offset)
          encoder.set_buffer(scratch.buffer, 1, ML::Metal::BufferAccess::Write, offset: scratch.offset, length: histogram_bytes)
          encoder.set_buffer(scratch.buffer, 2, offset: state_offset, length: STATE_BYTES)
          encoder.set_value(pools.to_u32, 3)
          encoder.set_value(shift, 4)
          encoder.dispatch_threadgroups({blocks, 1, 1}, {THREADS, 1, 1})

          encoder.set_pipeline(@cutoff)
          encoder.set_buffer(scratch.buffer, 0, offset: scratch.offset, length: histogram_bytes)
          encoder.set_buffer(scratch.buffer, 1, ML::Metal::BufferAccess::ReadWrite, offset: state_offset, length: STATE_BYTES)
          encoder.set_value(blocks.to_u32, 2)
          encoder.set_value(top.to_u32, 3)
          encoder.set_value(shift, 4)
          encoder.dispatch_threadgroups({1, 1, 1}, {BINS, 1, 1})
        end

        # Reuse the histogram allocation for one greater/equal count per tile.
        totals_bytes = blocks.to_i64 * 2 * sizeof(UInt32)
        encoder.set_pipeline(@count)
        encoder.set_buffer(scores.buffer, 0, offset: scores.offset)
        encoder.set_buffer(scratch.buffer, 1, ML::Metal::BufferAccess::Write, offset: scratch.offset, length: totals_bytes)
        encoder.set_buffer(scratch.buffer, 2, offset: state_offset, length: STATE_BYTES)
        encoder.set_value(pools.to_u32, 3)
        encoder.dispatch_threadgroups({blocks, 1, 1}, {THREADS, 1, 1})

        encoder.set_pipeline(@scatter)
        encoder.set_buffer(scores.buffer, 0, offset: scores.offset)
        encoder.set_buffer(scratch.buffer, 1, offset: scratch.offset, length: totals_bytes)
        encoder.set_buffer(scratch.buffer, 2, offset: state_offset, length: STATE_BYTES)
        encoder.set_buffer(selected.buffer, 3, ML::Metal::BufferAccess::Write, offset: selected.offset)
        encoder.set_value(pools.to_u32, 4)
        encoder.set_value(top.to_u32, 5)
        encoder.set_value(ratio.to_u32, 6)
        encoder.set_value(token_count.to_u32, 7)
        encoder.dispatch_threadgroups({blocks, 1, 1}, {THREADS, 1, 1})
      end

      private def pipeline(name : String, threads : Int32) : ML::Metal::ComputePipeline
        pipeline = ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= threads
          raise "Unsupported Metal SIMD layout for Qwen4 wide sparse pool selection"
        end
        pipeline
      end
    end

    # Exact stable top-k selection for full W32 sparse rows. Each row is
    # split into pool tiles so long-context radix passes use the GPU broadly.
    struct BatchedSparsePoolSelector
      alias View = ExpertProjection::View

      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/attention_sparse_select_grouped.metal") }}
      private MIN_POOLS = 8_192
      private MAX_POOLS = 262_144
      private ROWS = 32
      private TILE = 1_024
      private THREADS = 128
      private BINS = 256
      private STATE_BYTES = 2_i64 * sizeof(UInt32)

      @histogram : ML::Metal::ComputePipeline
      @cutoff : ML::Metal::ComputePipeline
      @count : ML::Metal::ComputePipeline
      @scatter : ML::Metal::ComputePipeline

      def self.supports?(pools : Int32, rows : Int32) : Bool
        rows == ROWS && pools.in?(MIN_POOLS..MAX_POOLS)
      end

      def self.workspace_bytes(capacity : Int32, rows : Int32) : Int64
        return 0_i64 unless rows == ROWS && capacity >= MIN_POOLS

        pools = Math.min(capacity, MAX_POOLS)
        blocks = (pools + TILE - 1) // TILE
        histogram_bytes = rows.to_i64 * blocks * BINS * sizeof(UInt32)
        totals_bytes = rows.to_i64 * blocks * 2 * sizeof(UInt32)
        state_bytes = rows.to_i64 * STATE_BYTES
        # A scratch view can begin at any four-byte aligned offset. Reserve
        # enough room to align the uint2 totals region to Metal's eight-byte
        # device_uint2 alignment.
        histogram_bytes + sizeof(UInt32) + totals_bytes + state_bytes
      end

      def initialize
        @histogram = pipeline("qwen4_qsa_grouped_radix_histogram", THREADS)
        @cutoff = pipeline("qwen4_qsa_grouped_radix_cutoff", BINS)
        @count = pipeline("qwen4_qsa_grouped_radix_count", THREADS)
        @scatter = pipeline("qwen4_qsa_grouped_radix_scatter", THREADS)
      end

      def encode(encoder : ML::Metal::ComputeEncoder, scores : View, selected : View, scratch : View,
                 first_count : Int32, max_pool_count : Int32, top : Int32, ratio : Int32, rows : Int32) : Nil
        unless ratio > 0 && first_count > 0 && top > 0 &&
               self.class.supports?(max_pool_count, rows) && first_count // ratio > top &&
               (first_count + rows - 1) // ratio == max_pool_count
          raise ArgumentError.new("Unsupported Qwen4 grouped sparse pool selection")
        end

        blocks = (max_pool_count + TILE - 1) // TILE
        histogram_bytes = rows.to_i64 * blocks * BINS * sizeof(UInt32)
        totals_bytes = rows.to_i64 * blocks * 2 * sizeof(UInt32)
        state_bytes = rows.to_i64 * STATE_BYTES
        required_scratch_bytes = histogram_bytes + sizeof(UInt32) + totals_bytes + state_bytes
        output_stride = top.to_i64 * ratio + ratio - 1
        scores.validate!(rows.to_i64 * max_pool_count * sizeof(Float32), "Qwen4 grouped sparse scores")
        selected.validate!(rows.to_i64 * output_stride * sizeof(UInt32), "Qwen4 grouped selected tokens")
        scratch.validate!(required_scratch_bytes, "Qwen4 grouped sparse scratch")

        histogram_offset = scratch.offset
        totals_offset = ((histogram_offset + histogram_bytes + 7) // 8) * 8
        state_offset = totals_offset + totals_bytes

        # Four byte passes select the exact radix cutoff. The count and scatter
        # passes preserve pool order, so equal scores keep ascending pool IDs.
        {24_u32, 16_u32, 8_u32, 0_u32}.each do |shift|
          encoder.set_pipeline(@histogram)
          encoder.set_buffer(scores.buffer, 0, offset: scores.offset)
          encoder.set_buffer(scratch.buffer, 1, ML::Metal::BufferAccess::Write,
            offset: histogram_offset, length: histogram_bytes)
          encoder.set_buffer(scratch.buffer, 2, offset: state_offset, length: state_bytes)
          {first_count, max_pool_count, top, rows, ratio, blocks}.each_with_index do |value, index|
            encoder.set_value(value.to_u32, index + 3)
          end
          encoder.set_value(shift, 9)
          encoder.dispatch_threadgroups({blocks, rows, 1}, {THREADS, 1, 1})

          encoder.set_pipeline(@cutoff)
          encoder.set_buffer(scratch.buffer, 0, offset: histogram_offset, length: histogram_bytes)
          encoder.set_buffer(scratch.buffer, 1, ML::Metal::BufferAccess::ReadWrite,
            offset: state_offset, length: state_bytes)
          {first_count, max_pool_count, top, ratio, blocks}.each_with_index do |value, index|
            encoder.set_value(value.to_u32, index + 2)
          end
          encoder.set_value(shift, 7)
          encoder.dispatch_threadgroups({rows, 1, 1}, {BINS, 1, 1})
        end

        encoder.set_pipeline(@count)
        encoder.set_buffer(scores.buffer, 0, offset: scores.offset)
        encoder.set_buffer(scratch.buffer, 1, ML::Metal::BufferAccess::Write,
          offset: totals_offset, length: totals_bytes)
        encoder.set_buffer(scratch.buffer, 2, offset: state_offset, length: state_bytes)
        {first_count, max_pool_count, top, ratio, blocks}.each_with_index do |value, index|
          encoder.set_value(value.to_u32, index + 3)
        end
        encoder.dispatch_threadgroups({blocks, rows, 1}, {THREADS, 1, 1})

        encoder.set_pipeline(@scatter)
        encoder.set_buffer(scores.buffer, 0, offset: scores.offset)
        encoder.set_buffer(scratch.buffer, 1, offset: totals_offset, length: totals_bytes)
        encoder.set_buffer(scratch.buffer, 2, offset: state_offset, length: state_bytes)
        encoder.set_buffer(selected.buffer, 3, ML::Metal::BufferAccess::Write, offset: selected.offset)
        {first_count, max_pool_count, top, ratio, blocks}.each_with_index do |value, index|
          encoder.set_value(value.to_u32, index + 4)
        end
        encoder.dispatch_threadgroups({blocks, rows, 1}, {THREADS, 1, 1})
      end

      private def pipeline(name : String, threads : Int32) : ML::Metal::ComputePipeline
        pipeline = ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= threads
          raise "Unsupported Metal SIMD layout for Qwen4 grouped sparse pool selection"
        end
        pipeline
      end
    end
  end
{% end %}
