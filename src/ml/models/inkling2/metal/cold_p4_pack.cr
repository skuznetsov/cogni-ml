require "./cold_p4_codec"
require "../../../metal/device"
require "../../../metal/dispatch"
require "../../../core/buffer"

module ML::GGUF
  # Synchronous, exclusive-use packer for a completed FP16 global cache.
  # Keep the source alive through GPU completion and any CPU row repairs.
  class Inkling2ColdP4Pack
    private KERNEL      = "inkling2_cold_p4_pack_f16"
    private SOURCE      = {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_cold_p4_pack.metal") }}
    private SIMD_WIDTH  = 32
    private INPUT_BYTES = Inkling2ColdP4Codec::VALUES * sizeof(UInt16)

    getter gpu_seconds = 0.0_f64
    getter repaired_rows = 0_i64
    getter verification_seconds = 0.0_f64

    @repairs : ML::MetalBuffer? = nil

    def initialize(*, @verify_cpu : Bool = false)
      @pipeline = ML::Metal::PipelineCache.get_or_compile(KERNEL, SOURCE)
      unless @pipeline.thread_execution_width == SIMD_WIDTH
        raise "Cold P4 GPU packing requires 32 lanes per SIMD group"
      end
      @status = ML::MetalBuffer.new(2_i64 * sizeof(UInt32))
    end

    def pack(source : ML::MetalBuffer, destination : ML::MetalBuffer, head_rows : Int32) : Nil
      raise "Cold P4 GPU packer is closed" unless @status.valid?
      unless head_rows > 0 && head_rows <= UInt32::MAX.to_i64 // Inkling2ColdP4Codec::VALUES + 1 &&
             source.valid? && destination.valid? && source.storage_mode.shared? && destination.storage_mode.shared? &&
             source.handle != destination.handle && source.size >= head_rows.to_i64 * INPUT_BYTES &&
             destination.size >= head_rows.to_i64 * Inkling2ColdP4Codec::ROW_BYTES
        raise ArgumentError.new("Cold P4 GPU packing requires disjoint shared buffers for all input and output rows")
      end

      repairs = repair_buffer(head_rows)
      status = @status.contents.as(UInt32*)
      status[0] = status[1] = 0_u32
      command = ML::Metal::Dispatch.execute_async(@pipeline) do |encoder|
        encoder.set_buffer(source, 0)
        encoder.set_buffer(destination, 1, ML::Metal::BufferAccess::Write)
        encoder.set_buffer(@status, 2, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_value(head_rows.to_u32, 3)
        encoder.set_buffer(repairs, 4, ML::Metal::BufferAccess::Write)
        encoder.dispatch_threadgroups({head_rows, 1, 1}, {Inkling2ColdP4Codec::VALUES, 1, 1})
      end
      @gpu_seconds += command.wait_gpu_elapsed_seconds? || 0.0_f64
      raise ArgumentError.new("QBit state values must be finite") unless status[0] == 0

      count = status[1]
      raise "Invalid Cold P4 GPU repair count" if count > head_rows
      input = source.contents.as(UInt16*)
      output = destination.contents.as(UInt32*)
      repair_rows = repairs.contents.as(UInt32*)
      count.times do |index|
        head = repair_rows[index].to_i64
        raise "Invalid Cold P4 GPU repair row" if head >= head_rows
        Inkling2ColdP4Codec.encode(input + head * Inkling2ColdP4Codec::VALUES,
          output + head * Inkling2ColdP4Codec::ROW_WORDS, 1)
      end
      @repaired_rows += count
      verify_packed(input, output, head_rows) if @verify_cpu
    end

    def working_bytes : Int64
      return 0_i64 unless @status.valid?
      @status.size + (@repairs.try(&.size) || 0_i64)
    end

    def close : Nil
      @status.release
      @repairs.try(&.release)
      @repairs = nil
    end

    private def repair_buffer(head_rows : Int32) : ML::MetalBuffer
      bytes = head_rows.to_i64 * sizeof(UInt32)
      old = @repairs
      return old if old && old.size >= bytes

      replacement = ML::MetalBuffer.new(bytes)
      @repairs = replacement
      old.try(&.release)
      replacement
    end

    private def verify_packed(input : UInt16*, output : UInt32*, head_rows : Int32) : Nil
      started = Time.instant
      reference = Slice(UInt32).new(Inkling2ColdP4Codec::ROW_WORDS)
      head_rows.times do |row|
        expected_source = input + row.to_i64 * Inkling2ColdP4Codec::VALUES
        actual = output + row.to_i64 * Inkling2ColdP4Codec::ROW_WORDS
        Inkling2ColdP4Codec.encode(expected_source, reference.to_unsafe, 1)
        if word = (0...Inkling2ColdP4Codec::ROW_WORDS).find { |index| reference[index] != actual[index] }
          raise "Cold P4 GPU row #{row}, word #{word} differs from CPU (0x#{actual[word].to_s(16)} vs 0x#{reference[word].to_s(16)})"
        end
      end
      @verification_seconds += (Time.instant - started).total_seconds
    end
  end
end
