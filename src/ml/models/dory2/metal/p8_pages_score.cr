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

    private STATE_BYTES = 4_i64 * 33 * 16
    private BATCH_BYTES = 64_i64 * 1024 * 1024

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
  end
end
