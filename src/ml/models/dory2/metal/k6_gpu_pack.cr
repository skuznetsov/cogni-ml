require "../view"

module ML::Dory2::Metal
  struct K6Prefix
    private SOURCE   = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/pack_k6.metal") }}
    private PIPELINE = "dory2_pack_k6"

    private HEADS               =      8
    private PAGE_ROWS           =     64
    private PAGE_BYTES          = 13_824
    private INPUT_BYTES_PER_ROW = 2 * HEADS * 128 * sizeof(UInt16)
    private MAX_ROWS            = 262_144

    getter packed : View
    getter rows : Int32

    def initialize(@packed, @rows)
      unless @rows > 0 && @packed.size == self.class.bytes_for(@rows) &&
             @packed.offset % 16 == 0 && @packed.buffer.valid?
        raise ArgumentError.new("Invalid Dory2 K6 prefix")
      end
    end

    def self.bytes_for(rows : Int32) : Int64
      raise ArgumentError.new("Invalid Dory2 K6 row count") unless rows.in?(1..MAX_ROWS)
      pages = (rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS
      pages * HEADS * PAGE_BYTES
    end

    # The caller owns the returned buffer. The source view remains borrowed
    # until the synchronous encode and status readback have completed.
    def self.pack(cache : View, rows : Int32) : self
      raise ArgumentError.new("Invalid Dory2 K6 row count") unless rows.in?(1..MAX_ROWS)
      source_bytes = rows.to_i64 * INPUT_BYTES_PER_ROW
      unless cache.buffer.valid? && cache.offset % 8 == 0 && cache.size >= source_bytes
        raise ArgumentError.new("Invalid Dory2 K6 source view")
      end

      packed = ML::MetalBuffer.new(bytes_for(rows), ML::StorageMode::Private)
      status : ML::MetalBuffer? = nil
      begin
        pipeline = ML::Metal::PipelineCache.get_or_compile(PIPELINE, SOURCE)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 32
          raise "Unsupported SIMD layout for Dory2 K6 packing"
        end

        status = ML::MetalBuffer.new(sizeof(UInt32).to_i64, ML::StorageMode::Shared)
        status_pointer = status.not_nil!.contents.as(UInt32*)
        status_pointer[0] = 0_u32

        pages = ((rows.to_i64 + PAGE_ROWS - 1) // PAGE_ROWS).to_i32
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          cache.bind(encoder, 0)
          encoder.set_buffer(packed, 1, ML::Metal::BufferAccess::Write)
          encoder.set_buffer(status.not_nil!, 2, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(rows.to_u32, 3)
          encoder.dispatch_threadgroups({pages, HEADS, 1}, {32, 1, 1})
        end

        errors = status_pointer[0]
        raise ArgumentError.new("Dory2 K6 source values must be finite") if (errors & 1_u32) != 0
        raise ArgumentError.new("Dory2 K6 affine scale or code overflow") if (errors & 2_u32) != 0
        raise "Invalid Dory2 K6 packing status" unless errors == 0_u32
        new(View.new(packed), rows)
      rescue ex
        packed.release
        raise ex
      ensure
        status.try(&.release)
      end
    end
  end
end
