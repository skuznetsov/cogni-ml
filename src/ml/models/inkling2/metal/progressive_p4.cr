module ML::GGUF
  class Inkling2ResidentAttention
    private MAX_PROGRESSIVE_HOT_SCORES = 8_160_i32
    private PROGRESSIVE_SHORTLIST      =   128_i32
    private PROGRESSIVE_BUDGET         =    64_i32
    private PROGRESSIVE_LUT_ENTRIES    =   513_i32
    private PROGRESSIVE_P4_SOURCE      = SOURCE + "\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_cold_p4_progressive.metal") }}

    def begin_progressive_p4_decode_at(position : Int32) : Nil
      @cold_p4.try { |cache| cache.progressive_p4_decode_start = position }
    end

    def progressive_p4_stats : {Int64, Int64, Int32, Int64}
      cache = @cold_p4
      return {0_i64, 0_i64, 0_i32, 0_i64} unless cache && cache.bitplane_keys?

      tiles = cache.cold_rows // Inkling2P4Bitplanes::TILE_ROWS
      bytes = tiles.to_i64 * Inkling2P4Bitplanes::TILE_ROWS * Inkling2P4Bitplanes::HEADS * Inkling2ColdP4Codec::ROW_BYTES
      calibrated = cache.progressive_p4_affine ? 1_i32 : 0_i32
      {bytes, (calibrated * sizeof(Inkling2P4Bitplanes::Affine)).to_i64, calibrated, cache.progressive_p4_calls}
    end

    private def encode_progressive_p4(
      encoder : ML::Metal::ComputeEncoder,
      scratch : Inkling2ResidentScratch,
      q : Inkling2View,
      k : Inkling2View,
      v : Inkling2View,
      q_rel : Inkling2View,
      gate : Inkling2View,
      sink : Inkling2View,
      relative_bias : Inkling2View,
      output : Inkling2View,
      start : Int32,
      relative_extent : Int32,
      cache : Inkling2ColdP4Cache,
      affine : Inkling2P4Bitplanes::Affine,
    ) : Nil
      heads = Inkling2P4Bitplanes::HEADS
      cold_rows = cache.cold_rows
      hot_rows = start + 1 - cold_rows
      pages = cold_rows // Inkling2P4Bitplanes::PAGE_ROWS
      partitions = PROGRESSIVE_BUDGET + 1
      partitions += 1 unless cold_rows % Inkling2P4Bitplanes::PAGE_ROWS == 0
      partials = scratch.take(partitions * @config.n_head * (@config.head_dim + 2))
      lut = scratch.take(heads * PROGRESSIVE_LUT_ENTRIES * 4)
      coarse = scratch.take(heads * pages * 8)
      shortlist = scratch.take(heads * PROGRESSIVE_SHORTLIST)
      mask = scratch.take(heads * pages)
      refined = scratch.take(heads * PROGRESSIVE_SHORTLIST * 8)
      selected = scratch.take(heads * PROGRESSIVE_BUDGET)

      # The hot partition supplies the softmax baseline to the selector.
      # The row being evaluated still lives in the current K and V tile.
      bind_attention_inputs(encoder, q, k, v, q_rel, gate, sink, relative_bias,
        start, 1, relative_extent, 0)
      encoder.set_pipeline(progressive_p4_pipeline("p4_selected_split"))
      encoder.set_buffer(partials.buffer, 9, ML::Metal::BufferAccess::Write, offset: partials.offset)
      encoder.set_value(partitions.to_u32, 21)
      encoder.set_value(0_u32, 22)
      encoder.set_value(0_u32, 23)
      encoder.set_buffer(selected.buffer, 24, offset: selected.offset)
      encoder.set_threadgroup_memory(((3 * hot_rows + 3) // 4) * 16, 0)
      encoder.dispatch_threadgroups({1, 1, heads}, {256, 1, 1})

      encoder.set_pipeline(progressive_p4_pipeline("p4_make_lut"))
      encoder.set_buffer(q.buffer, 0, offset: q.offset)
      encoder.set_bytes(affine.to_unsafe.as(Void*), sizeof(Inkling2P4Bitplanes::Affine), 1)
      encoder.set_buffer(sink.buffer, 2, offset: sink.offset)
      encoder.set_buffer(lut.buffer, 3, ML::Metal::BufferAccess::Write, offset: lut.offset)
      encoder.dispatch_threadgroups({1, 1, heads}, {128, 1, 1})

      encoder.set_pipeline(progressive_p4_pipeline("p4_coarse_stats"))
      encoder.set_buffer(cache.keys, 0)
      encoder.set_buffer(lut.buffer, 1, offset: lut.offset)
      encoder.set_buffer(coarse.buffer, 2, ML::Metal::BufferAccess::Write, offset: coarse.offset)
      encoder.set_value(cold_rows.to_u32, 3)
      encoder.dispatch_threadgroups({(pages + 3) // 4, 1, heads}, {128, 1, 1})

      encoder.set_pipeline(progressive_p4_pipeline("p4_coarse_select"))
      encoder.set_buffer(coarse.buffer, 0, offset: coarse.offset)
      encoder.set_buffer(partials.buffer, 1, offset: partials.offset)
      encoder.set_buffer(shortlist.buffer, 2, ML::Metal::BufferAccess::Write, offset: shortlist.offset)
      encoder.set_buffer(mask.buffer, 3, ML::Metal::BufferAccess::Write, offset: mask.offset)
      encoder.set_value(pages.to_u32, 4)
      encoder.set_value(partitions.to_u32, 5)
      encoder.dispatch_threadgroups({1, 1, heads}, {256, 1, 1})

      encoder.set_pipeline(progressive_p4_pipeline("p4_refine_stats"))
      encoder.set_buffer(cache.keys, 0)
      encoder.set_buffer(lut.buffer, 1, offset: lut.offset)
      encoder.set_buffer(shortlist.buffer, 2, offset: shortlist.offset)
      encoder.set_buffer(refined.buffer, 3, ML::Metal::BufferAccess::Write, offset: refined.offset)
      encoder.set_value(cold_rows.to_u32, 4)
      encoder.dispatch_threadgroups({PROGRESSIVE_SHORTLIST // 4, 1, heads}, {128, 1, 1})

      encoder.set_pipeline(progressive_p4_pipeline("p4_refine_select"))
      encoder.set_buffer(coarse.buffer, 0, offset: coarse.offset)
      encoder.set_buffer(partials.buffer, 1, offset: partials.offset)
      encoder.set_buffer(shortlist.buffer, 2, offset: shortlist.offset)
      encoder.set_buffer(refined.buffer, 3, offset: refined.offset)
      encoder.set_buffer(mask.buffer, 4, offset: mask.offset)
      encoder.set_buffer(selected.buffer, 5, ML::Metal::BufferAccess::Write, offset: selected.offset)
      encoder.set_value(pages.to_u32, 6)
      encoder.set_value(partitions.to_u32, 7)
      encoder.dispatch_threadgroups({1, 1, heads}, {256, 1, 1})

      bind_attention_inputs(encoder, q, k, v, q_rel, gate, sink, relative_bias,
        start, 1, relative_extent, 0)
      encoder.set_pipeline(progressive_p4_pipeline("p4_selected_split"))
      encoder.set_buffer(partials.buffer, 9, ML::Metal::BufferAccess::ReadWrite, offset: partials.offset)
      encoder.set_value(partitions.to_u32, 21)
      encoder.set_value(0_u32, 22)
      encoder.set_value(1_u32, 23)
      encoder.set_buffer(selected.buffer, 24, offset: selected.offset)
      encoder.set_threadgroup_memory(3 * Inkling2P4Bitplanes::PAGE_ROWS * sizeof(Float32), 0)
      encoder.dispatch_threadgroups({partitions - 1, 1, heads}, {256, 1, 1})

      encode_attention_combine(encoder, partials, gate, output, 1, partitions)
    end

    private def progressive_p4_pipeline(name : String) : ML::Metal::ComputePipeline
      ML::Metal::PipelineCache.get_or_compile(name, PROGRESSIVE_P4_SOURCE)
    end
  end

  class Inkling2Resident
    def begin_progressive_p4_decode_at(position : Int32) : Nil
      @visits.each { |visit| visit.attention.begin_progressive_p4_decode_at(position) }
    end

    def progressive_p4_stats : NamedTuple(bitplane_bytes: Int64, calibration_bytes: Int64, selected_visits: Int32, calls: Int64)
      bitplane_bytes = 0_i64
      calibration_bytes = 0_i64
      selected_visits = 0_i32
      calls = 0_i64
      @visits.each do |visit|
        bytes, calibration, calibrated, count = visit.attention.progressive_p4_stats
        bitplane_bytes += bytes
        calibration_bytes += calibration
        selected_visits += calibrated
        calls += count
      end
      {bitplane_bytes: bitplane_bytes, calibration_bytes: calibration_bytes, selected_visits: selected_visits, calls: calls}
    end
  end
end
