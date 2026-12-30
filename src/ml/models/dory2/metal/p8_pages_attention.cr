require "./ops"
require "./p8_attention"
require "./p8_pages_candidates"

module ML::Dory2::Metal
  # Immutable, validated view of the original-row header and mixed
  # native P8 pages. The directory is validated once during initialization.
  struct PagedP8Prefix
    getter packed : View
    getter levels : View
    getter rows : Int32

    # Only accept bytes produced by the candidate packer. The caller owns
    # the returned packed buffer. Raw streams require the full CPU validator.
    def initialize(candidates : PagedP8Candidates, plan : Array(Int32))
      @levels = candidates.levels
      @rows = candidates.rows
      @packed = candidates.assemble(plan)
      begin
        bytes = Bytes.new(@packed.buffer.contents.as(UInt8*), @packed.size.to_i32)
        PagedP8Codec.validate_directory!(bytes, @rows)
      rescue ex
        @packed.buffer.release
        raise ex
      end
    end
  end

  struct Ops
    private P8_PAGES_KERNEL          = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/attention_p8_pages.metal") }}
    private P8_PAGES_SOURCE          = P8_SINGLE_SOURCE + "\n" + P8_PAGES_KERNEL
    private P8_PAGES_PIPELINE        = "dory2_attention_p8_pages_split"
    private P8_PAGES_UNPACK_PIPELINE = "dory2_p8_pages_unpack"

    # Diagnostic decode into the native [K heads, V heads, 128] FP16 rows.
    # Comparing this view bitwise against the CPU codec checks every page row.
    def diagnostic_unpack_p8_pages(prefix : PagedP8Prefix, output : View) : Nil
      unless output.size == prefix.rows.to_i64 * KV_BYTES_PER_TOKEN && output.offset % 16 == 0 &&
             output.buffer.valid? &&
             !output.buffer.same?(prefix.packed.buffer) && !output.buffer.same?(prefix.levels.buffer)
        raise ArgumentError.new("Invalid Dory2 paged P8 diagnostic output")
      end
      set_attention_pipeline(P8_PAGES_UNPACK_PIPELINE, P8_PAGES_SOURCE)
      prefix.packed.bind(@encoder, 0)
      prefix.levels.bind(@encoder, 1)
      output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
      @encoder.dispatch_threadgroups({16, prefix.rows // 32, 32}, {32, 1, 1})
    end

    # Decode a validated mixed-format cold prefix directly from native P8
    # pages, then continue through the mutable FP16 suffix and existing fold.
    def attention_p8_pages(q : Rows, k : Rows, v : Rows, hot : View, prefix : PagedP8Prefix,
                           pos : Int32, output : Rows, scratch : View) : Nil
      unless !@strict_prefill && q.count == 1 && pos.in?(ATTENTION_SPLIT_MIN_POS...Config::CONTEXT_4B) &&
             prefix.rows <= pos && hot.size % KV_BYTES_PER_TOKEN == 0
        raise ArgumentError.new("Invalid Dory2 paged P8 decode position or mode")
      end
      local_pos = pos - prefix.rows
      validate_attention(q, k, v, hot, local_pos, output)
      planes = (pos + 4096) // 4096
      inputs = {q.storage, k.storage, v.storage, prefix.packed, prefix.levels}
      writers = {hot, output.storage, scratch}
      if scratch.offset % 16 != 0 || scratch.size < (planes + 1) * ATTENTION_PARTIAL_FLOATS * 4 ||
         writers.any? { |dst| inputs.any? { |src| src.buffer.same?(dst.buffer) } } ||
         hot.buffer.same?(output.storage.buffer) || hot.buffer.same?(scratch.buffer) ||
         output.storage.buffer.same?(scratch.buffer)
        raise ArgumentError.new("Invalid Dory2 paged P8 scratch or aliased buffers")
      end

      partials = scratch.slice(0, ATTENTION_PARTIAL_FLOATS)
      blocks = scratch.slice(ATTENTION_PARTIAL_FLOATS, ATTENTION_PARTIAL_FLOATS * planes)
      kernel("dory2_kv_append", k.storage, v.storage, hot)
      @encoder.set_value(local_pos.to_u32, 3)
      @encoder.dispatch_1d(1024)

      set_attention_pipeline(P8_PAGES_PIPELINE, P8_PAGES_SOURCE)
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
