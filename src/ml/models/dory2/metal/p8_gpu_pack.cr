require "./p8_codec"
require "../view"

module ML::Dory2::Metal
  struct P8Prefix
    private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/p8_moments.metal") }} + "\n" +
                     {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/pack_p8.metal") }}
    private BOUNDARIES   = ML::GGUF::QwenQBitGaussianCodec.raw_code_boundaries
    private HEAD_BYTES   = P8Codec::VALUES * sizeof(UInt16)
    private REPAIR_BATCH = 1024
    private STATUS_BYTES = 2 * sizeof(UInt32)

    # One queue entry per head is sufficient even if every head is ambiguous.
    # The bounded repair workspace is released before the next slot is packed.
    def self.gpu_working_bytes(rows : Int32) : Int64
      STATUS_BYTES.to_i64 + rows.to_i64 * 16 * sizeof(UInt32) +
        REPAIR_BATCH * (HEAD_BYTES + P8Codec::HEAD_BYTES)
    end

    # The caller validates the views and keeps the dense source alive until
    # every retry and readback succeeds. No packed bytes are published on error.
    private def pack_gpu!(cache : View, refine : Bool) : Int32
      pipeline = ML::Metal::PipelineCache.get_or_compile("dory2_pack_p8", SOURCE)
      unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 128
        raise "Unsupported SIMD layout for Dory2 P8 packing"
      end
      heads = rows * 16
      flags = (@compact ? 1_u32 : 0_u32) | (refine ? 2_u32 : 0_u32)
      queue = ML::MetalBuffer.new(STATUS_BYTES.to_i64 + heads.to_i64 * sizeof(UInt32))
      begin
        status = queue.contents.as(UInt32*)
        status[0] = status[1] = 0_u32
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          cache.bind(encoder, 0)
          packed.bind(encoder, 1, ML::Metal::BufferAccess::Write)
          levels.bind(encoder, 2)
          encoder.set_bytes(BOUNDARIES.to_unsafe.as(Void*), BOUNDARIES.size * sizeof(Float32), 3)
          encoder.set_buffer(queue, 4, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(flags, 5)
          encoder.set_buffer(queue, 6, ML::Metal::BufferAccess::Write, offset: STATUS_BYTES.to_i64)
          encoder.set_value(heads.to_u32, 7)
          encoder.dispatch_threadgroups({heads // 4, 1, 1}, {128, 1, 1})
        end
        errors = status[0]
        raise ArgumentError.new("QBit state values must be finite") if (errors & 2) != 0
        raise ArgumentError.new("QBit reconstruction overflows FP16") if (errors & 4) != 0
        raise ArgumentError.new("Dory2 P8 has more than eight outliers") if (errors & 8) != 0
        raise P8Codec::NeedsWide.new("Dory2 compact P8 has more than four outliers") if @compact && errors == 1
        raise "Invalid Dory2 P8 packing status" unless errors == 0 && status[1] <= heads
        count = status[1].to_i32
        if count > 0
          indices = Slice.new(status + 2, count)
          raise "Invalid Dory2 P8 repair index" unless indices.all? { |i| i < heads }
          repair!(cache, packed, indices, @compact, refine)
        end
        count
      ensure
        queue.release
      end
    end

    # Gather only ambiguous heads from the original (usually private) cache.
    # The CPU reference resolves the final rounding and exception decisions.
    private def repair!(cache : View, packed : View, indices : Slice(UInt32), compact : Bool, refine : Bool) : Nil
      stride = compact ? P8Codec::COMPACT_HEAD_BYTES : P8Codec::HEAD_BYTES
      capacity = Math.min(indices.size, REPAIR_BATCH)
      staging = ML::MetalBuffer.new(capacity.to_i64 * (HEAD_BYTES + stride))
      begin
        src = staging.contents.as(UInt16*)
        dst = staging.contents.as(UInt8*) + capacity * HEAD_BYTES
        first = 0
        while first < indices.size
          batch = indices[first, Math.min(indices.size - first, capacity)]
          ML::Metal::Dispatch.execute_blit do |blit|
            batch.each_with_index do |head, i|
              blit.copy_buffer(cache.buffer, cache.offset.to_i32 + head.to_i32 * HEAD_BYTES,
                staging, i * HEAD_BYTES, HEAD_BYTES)
            end
          end
          P8Codec.pack!(Slice.new(src, batch.size * P8Codec::VALUES), Bytes.new(dst, batch.size * stride),
            compact: compact, refine: refine)
          if packed.buffer.storage_mode.shared?
            base = packed.buffer.contents.as(UInt8*) + packed.offset
            batch.each_with_index do |head, i|
              (base + head.to_i32 * stride).copy_from(dst + i * stride, stride)
            end
          else
            ML::Metal::Dispatch.execute_blit do |blit|
              batch.each_with_index do |head, i|
                blit.copy_buffer(staging, capacity * HEAD_BYTES + i * stride,
                  packed.buffer, packed.offset.to_i32 + head.to_i32 * stride, stride)
              end
            end
          end
          first += batch.size
        end
      ensure
        staging.release
      end
    end
  end
end
