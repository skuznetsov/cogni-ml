require "../../../metal/device"
require "../../../metal/dispatch"

module ML::GGUF
  # The storage tile is smaller than a selection page so it fits in the
  # shader validator's threadgroup memory budget. Both layouts use 72 bytes
  # per KV head, including the two affine parameters.
  module Inkling2P4Bitplanes
    HEADS        =    8_i32
    TILE_ROWS    =   16_i32
    PAGE_ROWS    =   64_i32
    MIN_PAGES    =  496_i32
    MAX_PAGES    = 2048_i32
    private TILE_WORDS   = TILE_ROWS * HEADS * Inkling2ColdP4Codec::ROW_WORDS
    private AFFINE_WORDS = TILE_ROWS * HEADS * 4 * 4
    SOURCE       = {{ read_file("#{__DIR__}/../../../metal/kernels/inkling2/inkling2_cold_p4_bitplanes.metal") }}

    alias Affine = StaticArray(Float32, 16)

    def self.calibration_workspace(cold_rows : Int32) : Slice(Float32)?
      return unless (cold_rows // PAGE_ROWS).in?(MIN_PAGES..MAX_PAGES)

      Slice(Float32).new(cold_rows)
    end

    def self.calibrate(keys : ML::MetalBuffer, workspace : Slice(Float32)) : Affine
      words = keys.contents.as(Float32*)
      row_words = HEADS * Inkling2ColdP4Codec::ROW_WORDS
      Affine.new do |index|
        offset = (index // 2) * Inkling2ColdP4Codec::ROW_WORDS + index % 2
        row = words + offset
        workspace.size.times do |i|
          value = row.value
          raise ArgumentError.new("Progressive P4 affine parameters must be finite") unless value.finite?
          workspace.unsafe_put(i, value)
          row += row_words
        end
        middle = workspace.size // 2
        upper = nth_value(workspace, middle)
        workspace.size.odd? ? upper : (nth_value(workspace, middle - 1) + upper) * 0.5_f32
      end
    end

    def self.transpose(keys : ML::MetalBuffer, cold_rows : Int32, *, inverse : Bool = false) : Nil
      tiles = cold_rows // TILE_ROWS
      return if tiles == 0

      pipeline = ML::Metal::PipelineCache.get_or_compile("inkling2_cold_p4_transpose_k", SOURCE)
      ML::Metal::Dispatch.execute(pipeline) do |encoder|
        encoder.set_buffer(keys, 0, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_value(inverse ? 1_u32 : 0_u32, 1)
        encoder.dispatch_threadgroups({tiles, 1, 1}, {128, 1, 1})
      end
    end

    def self.decode_row(keys : ML::MetalBuffer, row : Int32) : Array(Float32)
      tile = keys.contents.as(UInt32*) + (row // TILE_ROWS).to_i64 * TILE_WORDS
      lane = row % TILE_ROWS
      Array(Float32).new(HEADS * Inkling2ColdP4Codec::VALUES) do |index|
        head = index // Inkling2ColdP4Codec::VALUES
        channel = index % Inkling2ColdP4Codec::VALUES
        affine = AFFINE_WORDS + (head * TILE_ROWS + lane) * 2
        word = (head * TILE_ROWS + lane) * 4 + channel // 32
        shift = channel % 32
        code = 0_i32
        4.times do |plane|
          code |= (((tile[word + plane * HEADS * TILE_ROWS * 4] >> shift) & 1_u32).to_i32 << plane)
        end
        Inkling2ColdP4Codec.decode_code(code, tile[affine].unsafe_as(Float32), tile[affine + 1].unsafe_as(Float32))
      end
    end

    # Partition in place so calibration needs only one column of temporary
    # values. Bound the cost on adversarially ordered snapshot contents.
    private def self.nth_value(values : Slice(Float32), index : Int32) : Float32
      lo = 0
      hi = values.size - 1
      32.times do
        return values.unsafe_fetch(lo) if lo == hi
        left = lo
        right = hi
        pivot = values.unsafe_fetch((lo + hi) // 2)
        while left <= right
          while values.unsafe_fetch(left) < pivot
            left += 1
          end
          while values.unsafe_fetch(right) > pivot
            right -= 1
          end
          if left <= right
            low = values.unsafe_fetch(left)
            values.unsafe_put(left, values.unsafe_fetch(right))
            values.unsafe_put(right, low)
            left += 1
            right -= 1
          end
        end
        if index <= right
          hi = right
        elsif index >= left
          lo = left
        else
          return values.unsafe_fetch(index)
        end
      end
      values.sort!
      values[index]
    end
  end
end
