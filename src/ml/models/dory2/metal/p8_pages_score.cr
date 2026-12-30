require "./ops"
require "./p8_pages_rank"

module ML::Dory2::Metal
  struct Ops
    private PAGE_SCORE_SOURCE = SOURCE + "\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/p8_pages_rank.metal") }}

    def self.page_score_pipeline(name : String)
      pipeline = ML::Metal::PipelineCache.get_or_compile(name, PAGE_SCORE_SOURCE)
      raise "Unsupported Dory2 calibration SIMD layout" unless pipeline.thread_execution_width == 32
      pipeline
    end
  end

  # Each query uses its own causal boundary. The score for a page is the
  # gain from changing that page alone in the mandatory-Wide baseline.
  module PagedP8Score
    extend self

    private STATE_BYTES             = 4_i64 * 33 * 16
    private BATCH_BYTES             = 64_i64 * 1024 * 1024
    private RECONSTRUCTION_MAX_ROWS = ((UInt32::MAX.to_i64 + 1) // 512).to_i32

    private def batch_rows(prefix : Int32, queries : Int32) : Int32
      per_query = 24 * ((prefix + 31) // 32) * STATE_BYTES
      (BATCH_BYTES // per_query).clamp(1_i64, queries.to_i64).to_i32
    end

    def working_bytes(prefix : Int32, queries : Int32) : Int64
      batch_rows(prefix, queries).to_i64 * 24 * ((prefix + 31) // 32) * (STATE_BYTES + 4)
    end

    def scores(original : View, base : View, wide : View, q : View, prefix : Int32,
               mandatory : Array(Int32)) : Array(Float64)
      rows = (base.size // 4096).to_i32
      queries = (q.size // (3072 * 4)).to_i32
      cold_pages = rows // 32
      unless prefix.in?(33...Config::CONTEXT_4B) && queries.in?(1..(prefix - rows)) &&
             rows >= 32 && rows % 32 == 0 && base.size == rows.to_i64 * 4096 &&
             wide.size == base.size && original.size >= prefix.to_i64 * 4096 &&
             q.size == queries.to_i64 * 3072 * 4 && mandatory.all?(&.in?(0...cold_pages)) &&
             {original, base, wide, q}.all? { |v| v.buffer.valid? && v.offset % 16 == 0 }
        raise ArgumentError.new("Invalid Dory2 calibration views or causal range")
      end
      first = Ops.page_score_pipeline("dory2_page_states")
      reduce = Ops.page_score_pipeline("dory2_page_gains")
      batch = batch_rows(prefix, queries)
      pages = (prefix + 31) // 32
      scores = Array(Float64).new(cold_pages, 0.0)
      states = ML::MetalBuffer.new(batch * 24 * pages * STATE_BYTES, ML::StorageMode::Private)
      begin
        gains = ML::MetalBuffer.new(batch.to_i64 * 24 * cold_pages * 4, ML::StorageMode::Shared)
        begin
          offset = 0
          while offset < queries
            count = Math.min(batch, queries - offset)
            visible = prefix - queries + offset + 1
            ML::Metal::Dispatch.execute(first) do |encoder|
              q.slice(offset * 3072, count * 3072).bind(encoder, 0)
              original.bind(encoder, 1)
              base.bind(encoder, 2)
              wide.bind(encoder, 3)
              encoder.set_buffer(states, 4, ML::Metal::BufferAccess::Write)
              encoder.set_value(cold_pages.to_u32, 5)
              encoder.set_value(visible.to_u32, 6)
              encoder.set_value(pages.to_u32, 7)
              encoder.dispatch_threadgroups({pages, count * 24, 1}, {32, 1, 1})
            end
            ML::Metal::Dispatch.execute(reduce) do |encoder|
              encoder.set_buffer(states, 0, ML::Metal::BufferAccess::ReadWrite)
              encoder.set_buffer(gains, 1, ML::Metal::BufferAccess::Write)
              encoder.set_value(cold_pages.to_u32, 2)
              encoder.set_value(visible.to_u32, 3)
              encoder.set_value(pages.to_u32, 4)
              encoder.dispatch_threadgroups({count * 24, 1, 1}, {32, 1, 1})
            end
            ptr = gains.contents.as(Float32*)
            (count * 24).times do |head|
              cold_pages.times do |page|
                gain = ptr[head * cold_pages + page]
                raise IO::Error.new("Nonfinite Dory2 page gain") unless gain.finite?
                scores[page] += gain
              end
            end
            offset += count
          end
        ensure
          gains.release
        end
      ensure
        states.release
      end
      mandatory.each { |page| scores[page] = -Float64::INFINITY }
      scores
    end

    # The kernel emits four FP32 totals per page: K/V source energy and K/V
    # error reduction. This is the complete GPU scratch and readback size.
    def reconstruction_working_bytes(rows : Int32) : Int64
      unless rows >= 32 && rows % 32 == 0 && rows <= RECONSTRUCTION_MAX_ROWS
        raise ArgumentError.new("Invalid Dory2 P8 reconstruction row count")
      end
      (rows.to_i64 // 32) * 4 * sizeof(Float32)
    end

    # Query reconstruction has the same four FP32 totals per page and the same
    # O(pages) scratch bound as ordinary P8 reconstruction.
    def query_reconstruction_working_bytes(rows : Int32) : Int64
      reconstruction_working_bytes(rows)
    end

    private def normalized_reconstruction_scores(page_stats : ML::MetalBuffer, pages : Int32,
                                                 invalid_message : String) : Array(Float64)
      ptr = page_stats.contents.as(Float32*)
      energy_k = 0.0_f64
      energy_v = 0.0_f64
      gains_k = Array(Float64).new(pages, 0.0_f64)
      gains_v = Array(Float64).new(pages, 0.0_f64)
      pages.times do |page|
        offset = page * 4
        page_energy_k = ptr[offset]
        page_energy_v = ptr[offset + 1]
        page_gain_k = ptr[offset + 2]
        page_gain_v = ptr[offset + 3]
        unless page_energy_k.finite? && page_energy_v.finite? && page_gain_k.finite? && page_gain_v.finite?
          raise ArgumentError.new(invalid_message)
        end
        energy_k += page_energy_k.to_f64
        energy_v += page_energy_v.to_f64
        gains_k[page] = page_gain_k.to_f64
        gains_v[page] = page_gain_v.to_f64
      end

      Array(Float64).new(pages) do |page|
        (energy_k > 0.0_f64 ? gains_k[page] / energy_k : 0.0_f64) +
          (energy_v > 0.0_f64 ? gains_v[page] / energy_v : 0.0_f64)
      end
    end

    # Score each 32-row cold page by its reduction in squared FP16
    # reconstruction error. K and V gains use their own total source energy.
    # Row zero is the protected P8 header and is excluded from both sums.
    def reconstruction(original : View, base : View, wide : View) : Array(Float64)
      unless base.size > 0 && base.size % (32_i64 * 4096) == 0
        raise ArgumentError.new("Invalid Dory2 P8 reconstruction shape")
      end
      rows64 = base.size // 4096
      unless rows64 >= 32 && rows64 <= RECONSTRUCTION_MAX_ROWS && rows64 <= Int32::MAX
        raise ArgumentError.new("Invalid Dory2 P8 reconstruction row count")
      end
      expected_size = rows64 * 4096
      unless {original, base, wide}.all? do |view|
               view.size == expected_size && view.offset >= 0 && view.offset % 16 == 0 &&
               view.offset <= view.buffer.size && view.size <= view.buffer.size - view.offset && view.buffer.valid?
             end
        raise ArgumentError.new("Invalid Dory2 P8 reconstruction views")
      end

      rows = rows64.to_i32
      pages = rows // 32
      pipeline = Ops.page_score_pipeline("dory2_p8_reconstruction_pages")
      page_stats = ML::MetalBuffer.new(reconstruction_working_bytes(rows), ML::StorageMode::Shared)
      begin
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          original.bind(encoder, 0)
          base.bind(encoder, 1)
          wide.bind(encoder, 2)
          encoder.set_buffer(page_stats, 3, ML::Metal::BufferAccess::Write)
          encoder.dispatch_threadgroups({pages, 1, 1}, {128, 1, 1})
        end

        normalized_reconstruction_scores(page_stats, pages,
          "Dory2 P8 reconstruction inputs must be finite FP16")
      ensure
        page_stats.release
      end
    end

    # Score each 32-row cold page by the reduction in query-projected K error
    # plus the unprojected V reconstruction gain. All query heads contribute
    # to K, with three query heads sharing each of the eight KV heads. Row zero
    # is the protected P8 header and is excluded from both sides.
    def query_reconstruction(original : View, base : View, wide : View, q : View) : Array(Float64)
      unless base.size > 0 && base.size % (32_i64 * 4096) == 0
        raise ArgumentError.new("Invalid Dory2 P8 query reconstruction shape")
      end
      rows64 = base.size // 4096
      unless rows64 >= 32 && rows64 <= RECONSTRUCTION_MAX_ROWS && rows64 <= Int32::MAX
        raise ArgumentError.new("Invalid Dory2 P8 query reconstruction row count")
      end
      expected_size = rows64 * 4096
      query_row_bytes = 24_i64 * 128 * sizeof(Float32)
      query_rows64 = q.size // query_row_bytes
      max_query_rows = (UInt32::MAX.to_i64 + 1) // (24 * 32)
      unless q.size > 0 && q.size % query_row_bytes == 0 &&
             query_rows64 >= 1 && query_rows64 <= max_query_rows &&
             {original, base, wide}.all? do |view|
               view.size == expected_size && view.offset >= 0 && view.offset % 16 == 0 &&
               view.offset <= view.buffer.size && view.size <= view.buffer.size - view.offset && view.buffer.valid?
             end && q.offset >= 0 && q.offset % 16 == 0 && q.offset <= q.buffer.size &&
             q.size <= q.buffer.size - q.offset && q.buffer.valid?
        raise ArgumentError.new("Invalid Dory2 P8 query reconstruction views")
      end

      rows = rows64.to_i32
      pages = rows // 32
      query_rows = query_rows64.to_i32
      pipeline = Ops.page_score_pipeline("dory2_p8_query_reconstruction_pages")
      page_stats = ML::MetalBuffer.new(query_reconstruction_working_bytes(rows), ML::StorageMode::Shared)
      begin
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          original.bind(encoder, 0)
          base.bind(encoder, 1)
          wide.bind(encoder, 2)
          q.bind(encoder, 3)
          encoder.set_buffer(page_stats, 4, ML::Metal::BufferAccess::Write)
          encoder.set_value(query_rows.to_u32, 5)
          encoder.dispatch_threadgroups({pages, 1, 1}, {256, 1, 1})
        end

        normalized_reconstruction_scores(page_stats, pages,
          "Dory2 P8 query reconstruction inputs must be finite FP16/FP32")
      ensure
        page_stats.release
      end
    end
  end
end
