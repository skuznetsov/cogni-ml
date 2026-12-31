require "./k6_attention"
require "./k6_pages_pack"

module ML::Dory2::Metal
  struct Ops
    private K6_PAGES_KERNEL   = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/attention_k6_pages.metal") }}
    private K6_PAGES_SOURCE   = K6_SOURCE + "\n" + K6_PAGES_KERNEL
    private K6_PAGES_PIPELINE = "dory2_attention_k6_pages_split"

    # Decode the immutable mixed-format prefix directly and continue through
    # the mutable FP16 suffix using the existing split attention reducer.
    def attention_k6_pages(q : Rows, k : Rows, v : Rows, hot : View, prefix : K6PagesPrefix,
                           pos : Int32, output : Rows, scratch : View) : Nil
      unless !@strict_prefill && q.count == 1 && pos.in?(ATTENTION_SPLIT_MIN_POS...Config::CONTEXT_4B) &&
             prefix.rows <= pos && hot.size % KV_BYTES_PER_TOKEN == 0
        raise ArgumentError.new("Invalid Dory2 K6 pages decode position or mode")
      end
      local_pos = pos - prefix.rows
      validate_attention(q, k, v, hot, local_pos, output)
      planes = (pos + 4096) // 4096
      inputs = {q.storage, k.storage, v.storage, prefix.packed}
      writers = {hot, output.storage, scratch}
      if scratch.offset % 16 != 0 || scratch.size < (planes + 1) * ATTENTION_PARTIAL_FLOATS * 4 ||
         writers.any? { |dst| inputs.any? { |src| src.buffer.same?(dst.buffer) } } ||
         hot.buffer.same?(output.storage.buffer) || hot.buffer.same?(scratch.buffer) ||
         output.storage.buffer.same?(scratch.buffer)
        raise ArgumentError.new("Invalid Dory2 K6 pages scratch or aliased buffers")
      end

      partials = scratch.slice(0, ATTENTION_PARTIAL_FLOATS)
      blocks = scratch.slice(ATTENTION_PARTIAL_FLOATS, ATTENTION_PARTIAL_FLOATS * planes)
      kernel("dory2_kv_append", k.storage, v.storage, hot)
      @encoder.set_value(local_pos.to_u32, 3)
      @encoder.dispatch_1d(1024)

      set_attention_pipeline(K6_PAGES_PIPELINE, K6_PAGES_SOURCE)
      q[0].bind(@encoder, 0)
      hot.bind(@encoder, 1)
      blocks.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
      @encoder.set_value(pos.to_u32, 3)
      prefix.packed.bind(@encoder, 4)
      @encoder.set_value(prefix.rows.to_u32, 5)
      @encoder.dispatch_threadgroups({8, 16, planes}, {32, 1, 1})
      reduce_p8(blocks, partials, output[0], pos)
    end
  end
end
