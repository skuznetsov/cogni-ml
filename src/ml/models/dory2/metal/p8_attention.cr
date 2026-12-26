require "./ops"
require "./p8_gpu_pack"

module ML::Dory2::Metal
  # Borrowed views. The packed length defines the absolute origin of the
  # FP16 suffix. All subsequent writes go to that suffix.
  struct P8Prefix
    getter packed : View
    getter levels : View
    getter? compact : Bool
    # Scheduling hint only. Both wide kernels decode the same packed bytes.
    getter? refined : Bool
    getter repaired_heads = 0

    private def stride : Int32
      @compact ? P8Codec::COMPACT_ROW_BYTES : P8Codec::ROW_BYTES
    end

    def rows : Int32
      (packed.size // stride).to_i32
    end

    def initialize(@packed, @levels, *, @compact = false, @refined = false)
      unless @packed.offset % 16 == 0 && @packed.size % stride == 0 &&
             @packed.size < Config::CONTEXT_4B.to_i64 * stride &&
             @levels.offset % 4 == 0 && @levels.size == 256 * 4
        raise ArgumentError.new("Invalid Dory2 P8 prefix")
      end
    end

    # The caller owns the returned packed buffer. A single head with more
    # than four exceptions widens only its logical slot. Retrying from the
    # intact FP16 source keeps both layouts fixed-stride on the GPU. Force
    # wide for layout comparisons without changing the reconstruction.
    def self.pack(cache : View, levels : View, rows : Int32, *, refine : Bool = false,
                  gpu : Bool = true, force_wide : Bool = false) : self
      raise ArgumentError.new("Invalid Dory2 P8 row count") unless rows.in?(1...Config::CONTEXT_4B)
      compact = !force_wide
      loop do
        stride = compact ? P8Codec::COMPACT_ROW_BYTES : P8Codec::ROW_BYTES
        cold = ML::MetalBuffer.new(rows.to_i64 * stride)
        begin
          prefix = new(View.new(cold), levels, compact: compact)
          prefix.pack_from!(cache, refine: refine, gpu: gpu)
          return prefix
        rescue ex : P8Codec::NeedsWide
          cold.release
          raise ex unless compact
          compact = false
        rescue ex
          cold.release
          raise ex
        end
      end
    end

    # Only pack a completed prompt. GPU writes cover the entire destination,
    # apart from the ambiguous heads completed by the CPU before returning.
    def pack_from!(cache : View, *, refine : Bool = false, gpu : Bool = true) : Int32
      row_bytes = Ops::KV_BYTES_PER_TOKEN
      unless cache.size >= rows.to_i64 * row_bytes && cache.offset <= Int32::MAX - rows.to_i64 * row_bytes &&
             cache.offset % 8 == 0 && packed.offset <= Int32::MAX - packed.size &&
             (packed.buffer.storage_mode.shared? || (gpu && packed.buffer.storage_mode.private?)) &&
             cache.buffer.valid? && packed.buffer.valid? && levels.buffer.valid? &&
             packed.buffer.handle != cache.buffer.handle && packed.buffer.handle != levels.buffer.handle
        raise ArgumentError.new("Invalid Dory2 P8 packing buffers")
      end
      if gpu
        @repaired_heads = pack_gpu!(cache, refine)
      else
        pack_cpu!(cache, refine)
        @repaired_heads = 0
      end
      @refined = refine
      @repaired_heads
    end

    private def pack_cpu!(cache : View, refine : Bool) : Nil
      row_bytes = Ops::KV_BYTES_PER_TOKEN
      staging = ML::MetalBuffer.new(256_i64 * row_bytes)
      begin
        dest = packed.buffer.contents.as(UInt8*) + packed.offset
        first = 0
        while first < rows
          count = Math.min(rows - first, 256)
          ML::Metal::Dispatch.execute_blit do |blit|
            blit.copy_buffer(cache.buffer, cache.offset.to_i32 + first * row_bytes, staging, 0, count * row_bytes)
          end
          source = Slice.new(staging.contents.as(UInt16*), count * row_bytes // 2)
          P8Codec.pack!(source, Bytes.new(dest + first * stride, count * stride), compact: @compact, refine: refine)
          first += count
        end
      ensure
        staging.release
      end
    end
  end

  struct Ops
    private P8_KERNEL         = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/attention_p8.metal") }}
    private P8_SOURCE         = SOURCE + "\n" + P8_KERNEL
    private P8_COMPACT_SOURCE = SOURCE + "\n#define DORY2_P8_COMPACT 1\n" + P8_KERNEL
    private P8_SINGLE_SOURCE  = SOURCE + "\n#define DORY2_P8_COMPACT 1\n#define DORY2_P8_SINGLE 1\n" + P8_KERNEL
    private P8_SPARSE_SOURCE  = SOURCE + "\n#define DORY2_P8_SPARSE 1\n#define DORY2_P8_SINGLE 1\n" + P8_KERNEL
    private P8_REDUCE_SOURCE  = SOURCE + "\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/attention_p8_reduce.metal") }}
    private P8_REDUCE_KEY     = "dory2_p8_reduce_selected"
    private P8_FUSED_KERNEL   = "dory2_attention_gqa_fold_merge"

    # Keep plane zero available for GPUs that cannot run 16 SIMD groups
    # together. Cache the choice, including an unavailable optional kernel.
    private def reduce_p8(blocks : View, partials : View, output : View, pos : Int32) : Nil
      # With at most 256 keys per partition, the fold would only copy.
      return merge_attention(blocks, output, 1) if pos < 4096

      pipeline = ML::Metal::PipelineCache.get(P8_REDUCE_KEY) do
        candidate = begin
          ML::Metal::PipelineCache.get_or_compile(P8_FUSED_KERNEL, P8_REDUCE_SOURCE)
        rescue
          nil
        end
        if candidate && candidate.thread_execution_width == 32 && candidate.max_total_threads_per_threadgroup >= 512
          candidate
        else
          ML::Metal::PipelineCache.get_or_compile("dory2_attention_gqa_fold", SOURCE)
        end
      end
      if pipeline.name == P8_FUSED_KERNEL
        @encoder.set_pipeline(pipeline)
        blocks.bind(@encoder, 0)
        output.bind(@encoder, 1, ML::Metal::BufferAccess::Write)
        @encoder.set_value(pos.to_u32, 2)
        @encoder.dispatch_threadgroups({24, 1, 1}, {512, 1, 1})
      else
        fold_attention(blocks, partials, pos)
        merge_attention(partials, output, 1)
      end
    end

    # Only one row is legal. The prefix is read directly by the three
    # queries sharing each KV head. Never materialize dense cold KV.
    def attention_p8(q : Rows, k : Rows, v : Rows, hot : View, prefix : P8Prefix, pos : Int32,
                     output : Rows, scratch : View) : Nil
      unless !@strict_prefill && q.count == 1 && pos.in?(ATTENTION_SPLIT_MIN_POS...Config::CONTEXT_4B) &&
             prefix.rows <= pos && hot.size % KV_BYTES_PER_TOKEN == 0
        raise ArgumentError.new("Invalid Dory2 P8 decode position or mode")
      end
      local_pos = pos - prefix.rows
      validate_attention(q, k, v, hot, local_pos, output)
      planes = (pos + 4096) // 4096
      inputs = {q.storage, k.storage, v.storage, prefix.packed, prefix.levels}
      writers = {hot, output.storage, scratch}
      if scratch.offset % 16 != 0 || scratch.size < (planes + 1) * ATTENTION_PARTIAL_FLOATS * 4 ||
         writers.any? { |dst| inputs.any? { |src| src.buffer.same?(dst.buffer) } } ||
         hot.buffer.same?(output.storage.buffer) || hot.buffer.same?(scratch.buffer) || output.storage.buffer.same?(scratch.buffer)
        raise ArgumentError.new("Invalid Dory2 P8 scratch or aliased buffers")
      end
      partials = scratch.slice(0, ATTENTION_PARTIAL_FLOATS)
      blocks = scratch.slice(ATTENTION_PARTIAL_FLOATS, ATTENTION_PARTIAL_FLOATS * planes)
      kernel("dory2_kv_append", k.storage, v.storage, hot)
      @encoder.set_value(local_pos.to_u32, 3)
      @encoder.dispatch_1d(1024)
      # The grouped schedule lost at 32K Compact on M2 Max. Select on the
      # immutable prefix so a growing FP16 suffix cannot change pipelines.
      if prefix.compact? && (!prefix.refined? || prefix.rows < 32_768)
        set_attention_pipeline("dory2_attention_p8_compact_single_split", P8_SINGLE_SOURCE)
      elsif prefix.compact?
        set_attention_pipeline("dory2_attention_p8_compact_split", P8_COMPACT_SOURCE)
      elsif prefix.refined?
        set_attention_pipeline("dory2_attention_p8_split", P8_SOURCE)
      else
        set_attention_pipeline("dory2_attention_p8_sparse_split", P8_SPARSE_SOURCE)
      end
      q[0].bind(@encoder, 0)
      hot.bind(@encoder, 1)
      blocks.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
      @encoder.set_value(pos.to_u32, 3)
      prefix.packed.bind(@encoder, 4)
      prefix.levels.bind(@encoder, 5)
      @encoder.set_value(prefix.rows.to_u32, 6)
      @encoder.dispatch_threadgroups({8, 16, planes}, {32, 1, 1})
      reduce_p8(blocks, partials, output[0], pos)
    end
  end
end
