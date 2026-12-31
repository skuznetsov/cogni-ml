require "./p8_attention"
require "./p8_pages_codec"

module ML::Dory2::Metal
  # Retained GPU-generated Paged P8 candidates. The source and levels are borrowed.
  class PagedP8Candidates
    ROWS_PER_PAGE = PagedP8Codec::ROWS_PER_PAGE
    HEADER_BYTES  = PagedP8Codec::HEADER_BYTES

    private CANDIDATE_SOURCE   = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/p8_pages_candidates.metal") }}
    private CANDIDATE_PIPELINE = "dory2_p8_candidates"

    @base : View?
    @wide : View?
    @mandatory : Array(Int32)

    def base : View
      ensure_open!
      @base || raise IO::Error.new("Dory2 P8 candidate score buffers were released")
    end

    def wide : View
      ensure_open!
      @wide || raise IO::Error.new("Dory2 P8 candidate score buffers were released")
    end

    def mandatory : Array(Int32)
      @mandatory.dup
    end

    @source : View
    getter levels : View
    getter rows : Int32
    @compact : View
    @wide_packed : View
    @owned : Array(ML::MetalBuffer)
    @closed : Bool

    def initialize(@source : View, @levels : View, @rows : Int32)
      validate_inputs!
      @owned = [] of ML::MetalBuffer
      @closed = false
      @mandatory = [] of Int32

      begin
        compact_buffer = allocate_buffer(@rows.to_i64 * P8Codec::COMPACT_ROW_BYTES)
        wide_buffer = allocate_buffer(@rows.to_i64 * P8Codec::ROW_BYTES)
      rescue ex
        close
        raise ex
      end
      @compact = View.new(compact_buffer)
      @wide_packed = View.new(wide_buffer)
      begin
        # Row zero is represented only by the exact 4096-byte header.
        suffix = View.new(@source.buffer, @source.offset + HEADER_BYTES, @source.size - HEADER_BYTES)
        native = P8Prefix.pack(suffix, @levels, @rows - 1,
          refine: true, gpu: true, force_wide: true)
        flags_buffer : ML::MetalBuffer? = nil
        begin
          page_flags = scan_mandatory!(native)
          flags_buffer = ML::MetalBuffer.new(page_flags.size.to_i64 * sizeof(UInt32), ML::StorageMode::Shared)
          flags_buffer.not_nil!.contents.as(UInt32*).copy_from(page_flags.to_unsafe, page_flags.size)
          # P8Prefix.pack has released its queue and repair staging by return.
          # Keep the large decode buffers out of that earlier allocation phase.
          @base = View.new(allocate_buffer(@rows.to_i64 * Ops::KV_BYTES_PER_TOKEN))
          @wide = View.new(allocate_buffer(@rows.to_i64 * Ops::KV_BYTES_PER_TOKEN))
          dispatch_candidates(native, View.new(flags_buffer.not_nil!))
        ensure
          flags_buffer.try(&.release)
          native.packed.buffer.release
        end
      rescue ex
        close
        raise ex
      end
    end

    # Scoring is complete before assembly; its decoded buffers are not needed
    # by the packer and can be reclaimed before allocating the final stream.
    def release_score_buffers! : Nil
      ensure_open!
      base_view = @base
      wide_view = @wide
      return if base_view.nil? && wide_view.nil?
      base_buffer = base_view.not_nil!.buffer
      wide_buffer = wide_view.not_nil!.buffer
      @owned.reject! { |buffer| buffer.same?(base_buffer) || buffer.same?(wide_buffer) }
      @base = nil
      @wide = nil
      base_buffer.release
      wide_buffer.release
    end

    # The returned Shared buffer is owned by the caller and survives close.
    def assemble(plan : Array(Int32)) : View
      ensure_open!
      page_count = @rows // ROWS_PER_PAGE
      use_wide = Array(Bool).new(page_count, false)
      plan.each do |page|
        unless page >= 0 && page < page_count
          raise ArgumentError.new("Paged P8 Wide page index is out of range")
        end
        raise ArgumentError.new("Paged P8 Wide page index is duplicated") if use_wide[page]
        use_wide[page] = true
      end

      raise ArgumentError.new("Missing mandatory Wide page") unless @mandatory.all? { |page| use_wide[page] }

      directory_end = PagedP8Codec::DIRECTORY_OFFSET.to_i64 + page_count.to_i64 * sizeof(UInt32)
      data_start = align16(directory_end)
      total_bytes = data_start
      page_count.times do |page|
        total_bytes += use_wide[page] ? PagedP8Codec::WIDE_PAGE_BYTES : PagedP8Codec::COMPACT_PAGE_BYTES
      end
      raise ArgumentError.new("Paged P8 stream is too large") if total_bytes > Int32::MAX

      packed = ML::MetalBuffer.new(total_bytes, ML::StorageMode::Shared)
      begin
        ML::Metal::Dispatch.execute_blit do |blit|
          blit.copy_buffer(@source.buffer, @source.offset.to_i32, packed, 0, HEADER_BYTES.to_i32)
        end

        output = packed.contents.as(UInt8*)
        (output + directory_end).clear((data_start - directory_end).to_i32)
        compact_source = @compact.buffer.contents.as(UInt8*) + @compact.offset
        wide_source = @wide_packed.buffer.contents.as(UInt8*) + @wide_packed.offset
        cursor = data_start
        page_count.times do |page|
          wide_page = use_wide[page]
          page_bytes = wide_page ? PagedP8Codec::WIDE_PAGE_BYTES : PagedP8Codec::COMPACT_PAGE_BYTES
          write_u32(output, PagedP8Codec::DIRECTORY_OFFSET.to_i64 + page.to_i64 * sizeof(UInt32),
            cursor.to_u32 | (wide_page ? 1_u32 : 0_u32))
          source = wide_page ? wide_source : compact_source
          source_offset = page.to_i64 * page_bytes
          (output + cursor).copy_from(source + source_offset, page_bytes.to_i32)
          cursor += page_bytes
        end
        View.new(packed)
      rescue ex
        packed.release
        raise ex
      end
    end

    # Peak of the native pack and candidate dispatch phases. Score scratch and
    # final assembly are accounted for by the caller using the phase helpers.
    def self.working_bytes(rows : Int32) : Int64
      validate_rows!(rows)
      rows64 = rows.to_i64
      page_count = rows // ROWS_PER_PAGE
      native = (rows64 - 1) * P8Codec::ROW_BYTES
      flags = page_count.to_i64 * sizeof(UInt32)
      packed = packed_working_bytes(rows)
      decoded = score_working_bytes(rows)
      pack_phase = packed + native + P8Prefix.gpu_working_bytes(rows - 1)
      dispatch_phase = packed + decoded + native + flags
      Math.max(pack_phase, dispatch_phase)
    end

    # Candidate packed buffers remain live through assembly; decoded buffers
    # are used only by page scoring.
    def self.packed_working_bytes(rows : Int32) : Int64
      validate_rows!(rows)
      rows.to_i64 * (P8Codec::COMPACT_ROW_BYTES + P8Codec::ROW_BYTES)
    end

    def self.score_working_bytes(rows : Int32) : Int64
      validate_rows!(rows)
      rows.to_i64 * 2 * Ops::KV_BYTES_PER_TOKEN
    end

    def close : Nil
      return if @closed
      @owned.each(&.release)
      @owned.clear
      @closed = true
    end

    private def validate_inputs! : Nil
      required = @rows.to_i64 * Ops::KV_BYTES_PER_TOKEN
      unless @rows >= PagedP8Codec::MIN_ROWS && @rows <= PagedP8Codec::MAX_ROWS &&
             @rows % ROWS_PER_PAGE == 0 && @source.buffer.valid? &&
             (@source.buffer.storage_mode.private? || @source.buffer.storage_mode.shared?) && @source.offset % 8 == 0 &&
             @source.offset <= Int32::MAX.to_i64 - required && @source.size >= required &&
             @levels.buffer.valid? && @levels.buffer.storage_mode.shared? &&
             @levels.offset % sizeof(Float32) == 0 && @levels.size == 256 * sizeof(Float32) &&
             !@source.buffer.same?(@levels.buffer)
        raise ArgumentError.new("Invalid Dory2 paged P8 candidate source or levels")
      end
    end

    private def allocate_buffer(size : Int64) : ML::MetalBuffer
      buffer = ML::MetalBuffer.new(size, ML::StorageMode::Shared)
      @owned << buffer
      buffer
    end

    private def scan_mandatory!(native : P8Prefix) : Array(UInt32)
      page_count = @rows // ROWS_PER_PAGE
      page_flags = Array(UInt32).new(page_count, 0_u32)
      records = native.packed.buffer.contents.as(UInt8*) + native.packed.offset
      row = 1
      while row < @rows
        page = row // ROWS_PER_PAGE
        head = 0
        while head < 16
          record = ((row - 1).to_i64 * P8Codec::ROW_BYTES) + head.to_i64 * P8Codec::HEAD_BYTES
          if records[record + 140] != 255_u8
            page_flags[page] = 1_u32
            break
          end
          head += 1
        end
        row += 1
      end
      page_count.times { |page| @mandatory << page if page_flags[page] != 0_u32 }
      page_flags
    end

    private def dispatch_candidates(native : P8Prefix, flags : View) : Nil
      pipeline = ML::Metal::PipelineCache.get_or_compile(CANDIDATE_PIPELINE, CANDIDATE_SOURCE)
      unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 32
        raise "Unsupported SIMD layout for Dory2 paged P8 candidates"
      end
      ML::Metal::Dispatch.execute(pipeline) do |encoder|
        @source.bind(encoder, 0)
        native.packed.bind(encoder, 1)
        @levels.bind(encoder, 2)
        flags.bind(encoder, 3)
        @compact.bind(encoder, 4, ML::Metal::BufferAccess::Write)
        @wide_packed.bind(encoder, 5, ML::Metal::BufferAccess::Write)
        base.bind(encoder, 6, ML::Metal::BufferAccess::Write)
        wide.bind(encoder, 7, ML::Metal::BufferAccess::Write)
        encoder.dispatch_threadgroups({16, @rows // ROWS_PER_PAGE, ROWS_PER_PAGE}, {32, 1, 1})
      end
    end

    private def ensure_open! : Nil
      raise IO::Error.new("Dory2 paged P8 candidates are closed") if @closed
    end

    private def self.validate_rows!(rows : Int32) : Nil
      unless rows >= PagedP8Codec::MIN_ROWS && rows <= PagedP8Codec::MAX_ROWS && rows % ROWS_PER_PAGE == 0
        raise ArgumentError.new("Paged P8 rows must be a supported multiple of 32")
      end
    end

    private def align16(value : Int64) : Int64
      (value + 15_i64) & ~15_i64
    end

    private def write_u32(output : UInt8*, offset : Int64, value : UInt32) : Nil
      4.times { |i| output[offset + i] = ((value >> (i * 8)) & 0xff_u32).to_u8 }
    end
  end
end
