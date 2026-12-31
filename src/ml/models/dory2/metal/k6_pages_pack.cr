require "../view"

module ML::Dory2::Metal
  # Packed asymmetric K4/K6 or raw-FP16 64-row head pages. The private stream
  # begins with one UInt32 per page/head: byte offset in the upper bits and
  # mode tag in the low two bits (0=K4, 1=K6, 2=FP16).
  struct K6PagesPrefix
    private SOURCE         = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/pack_k6_pages.metal") }}
    private PACK_PIPELINE  = "dory2_pack_k6_pages"
    private SCORE_PIPELINE = "dory2_score_k6_pages"

    private HEADS               =          8
    private PAGE_ROWS           =         64
    private K4_PAGE_BYTES       =  9_728_i64
    private K6_PAGE_BYTES       = 13_824_i64
    private FP16_PAGE_BYTES     = 32_768_i64
    private INPUT_BYTES_PER_ROW = 2 * HEADS * 128 * sizeof(UInt16)
    private MAX_ROWS            = 262_144

    getter packed : View
    getter rows : Int32

    private def initialize(@packed, @rows)
      map_bytes = ((@rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS) * HEADS * sizeof(UInt32)
      unless @rows.in?(1..MAX_ROWS) && @packed.size > map_bytes && @packed.offset % 4 == 0 &&
             @packed.buffer.valid? && @packed.buffer.storage_mode.private?
        raise ArgumentError.new("Invalid Dory2 K6 paged prefix")
      end
    end

    # Total stream size, including the unpadded per-head-page map.
    def self.bytes_for(rows : Int32, modes : Array(UInt8)) : Int64
      layout_for(rows, modes).last
    end

    # The caller owns the returned private buffer. Only the small mode map is
    # copied from CPU memory; raw KV data remains in its source Metal buffer.
    def self.pack(cache : View, rows : Int32, modes : Array(UInt8)) : self
      map, total_bytes = layout_for(rows, modes)
      source_bytes = rows.to_i64 * INPUT_BYTES_PER_ROW
      unless cache.buffer.valid? && cache.offset % 8 == 0 && cache.size >= source_bytes
        raise ArgumentError.new("Invalid Dory2 K6 paged source view")
      end

      packed = ML::MetalBuffer.new(total_bytes, ML::StorageMode::Private)
      map_stage : ML::MetalBuffer? = nil
      status : ML::MetalBuffer? = nil
      begin
        pipeline = ML::Metal::PipelineCache.get_or_compile(PACK_PIPELINE, SOURCE)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 32
          raise "Unsupported SIMD layout for Dory2 K6 page packing"
        end

        map_bytes = map.size.to_i64 * sizeof(UInt32)
        map_stage = ML::MetalBuffer.new(map_bytes, ML::StorageMode::Shared)
        map_stage.not_nil!.contents.as(UInt32*).copy_from(map.to_unsafe, map.size)
        ML::Metal::Dispatch.execute_blit do |blit|
          blit.copy_buffer(map_stage.not_nil!, 0, packed, 0, map_bytes.to_i32)
        end

        status = ML::MetalBuffer.new(sizeof(UInt32).to_i64, ML::StorageMode::Shared)
        status_pointer = status.not_nil!.contents.as(UInt32*)
        status_pointer[0] = 0_u32
        pages = ((rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          cache.bind(encoder, 0)
          encoder.set_buffer(packed, 1, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_buffer(status.not_nil!, 2, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(rows.to_u32, 3)
          encoder.dispatch_threadgroups({pages, HEADS, 1}, {32, 1, 1})
        end

        errors = status_pointer[0]
        raise ArgumentError.new("Dory2 K6 page source values must be finite") if (errors & 1_u32) != 0
        raise ArgumentError.new("Dory2 K6 page scale, code, or FP16 reconstruction overflow") if (errors & 2_u32) != 0
        raise "Invalid Dory2 K6 page packing status" unless errors == 0_u32
        new(View.new(packed), rows)
      rescue ex
        packed.release
        raise ex
      ensure
        map_stage.try(&.release)
        status.try(&.release)
      end
    end

    # Per valid page/head, returns (K4+V4 error, K6+V6 error). Errors are sums
    # of squared FP32 reconstruction deltas against the original FP16 values.
    # With eight queries, weight K by projected logit error and V energy.
    def self.scores(cache : View, rows : Int32, queries : View? = nil) : Array(Tuple(Float32, Float32))
      validate_rows!(rows)
      source_bytes = rows.to_i64 * INPUT_BYTES_PER_ROW
      unless cache.buffer.valid? && cache.offset % 8 == 0 && cache.size >= source_bytes
        raise ArgumentError.new("Invalid Dory2 K6 page score source view")
      end

      if queries && (!queries.buffer.valid? || queries.offset % 16 != 0 || queries.size != 8 * 3072 * sizeof(Float32))
        raise ArgumentError.new("Invalid Dory2 K6 page calibration view")
      end
      name = queries ? "dory2_score_k6_pages_query" : SCORE_PIPELINE
      pipeline = ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
      unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 32
        raise "Unsupported SIMD layout for Dory2 K6 page scoring"
      end
      pages = ((rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
      entries = pages * HEADS
      output = ML::MetalBuffer.new(entries.to_i64 * 2 * sizeof(Float32), ML::StorageMode::Shared)
      status : ML::MetalBuffer? = nil
      begin
        status = ML::MetalBuffer.new(sizeof(UInt32).to_i64, ML::StorageMode::Shared)
        status_pointer = status.not_nil!.contents.as(UInt32*)
        status_pointer[0] = 0_u32
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          cache.bind(encoder, 0)
          encoder.set_buffer(output, 1, ML::Metal::BufferAccess::Write)
          encoder.set_buffer(status.not_nil!, 2, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(rows.to_u32, 3)
          queries.try(&.bind(encoder, 4))
          encoder.dispatch_threadgroups({pages, HEADS, 1}, {32, 1, 1})
        end
        errors = status_pointer[0]
        raise ArgumentError.new("Dory2 K6 page score source values must be finite") if (errors & 1_u32) != 0
        raise ArgumentError.new("Dory2 K6 page score scale or FP16 reconstruction overflow") if (errors & 2_u32) != 0
        raise ArgumentError.new("Nonfinite Dory2 page query") if (errors & 4_u32) != 0
        raise "Invalid Dory2 K6 page scoring status" unless errors == 0_u32

        pointer = output.contents.as(Float32*)
        Array(Tuple(Float32, Float32)).new(entries) do |index|
          score4 = pointer[index * 2]
          score6 = pointer[index * 2 + 1]
          unless score4.finite? && score6.finite? && score4 >= 0.0_f32 && score6 >= 0.0_f32
            raise IO::Error.new("Nonfinite or negative Dory2 K6 page score")
          end
          {score4, score6}
        end
      ensure
        output.release
        status.try(&.release)
      end
    end

    private def self.layout_for(rows : Int32, modes : Array(UInt8)) : Tuple(Array(UInt32), Int64)
      validate_rows!(rows)
      pages = ((rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
      entries = pages * HEADS
      unless modes.size == entries
        raise ArgumentError.new("Dory2 K6 page mode count must equal pages times heads")
      end

      map_bytes = entries.to_i64 * sizeof(UInt32)
      cursor = map_bytes
      map = Array(UInt32).new(entries, 0_u32)
      modes.each_with_index do |mode, index|
        page_bytes, tag = case mode
                          when  4_u8 then {K4_PAGE_BYTES, 0_u32}
                          when  6_u8 then {K6_PAGE_BYTES, 1_u32}
                          when 16_u8 then {FP16_PAGE_BYTES, 2_u32}
                          else
                            raise ArgumentError.new("Dory2 K6 page mode must be 4, 6, or 16")
                          end
        unless cursor <= UInt32::MAX.to_i64 - page_bytes
          raise ArgumentError.new("Dory2 K6 paged stream exceeds its UInt32 map range")
        end
        map[index] = cursor.to_u32 | tag
        cursor += page_bytes
      end
      {map, cursor}
    end

    private def self.validate_rows!(rows : Int32) : Nil
      unless rows.in?(1..MAX_ROWS)
        raise ArgumentError.new("Invalid Dory2 K6 page row count")
      end
    end
  end
end
