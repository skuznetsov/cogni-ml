require "../../src/ml/models/dory2/metal/p8_attention"

module Dory2Reference::KVMixAttention
  HEADS           =   8
  CHANNELS        = 128
  SIDES           =   2
  BLOCK_ROWS      =  32
  EXACT_ROW_BYTES = HEADS * CHANNELS * SIDES * 2
  P4_RECORD_BYTES =  76
  P6_RECORD_BYTES = 108
  P8_RECORD_BYTES = 140
  LEVELS_P4       =  16
  LEVELS_P6       =  64
  LEVELS_P8       = 256
  LEVELS_TOTAL    = LEVELS_P4 + LEVELS_P6 + LEVELS_P8
  MAX_ROWS        = ML::Dory2::Config::CONTEXT_4B

  class Payload
    getter bytes : String
    getter rows : Int32

    @data : Bytes

    def initialize(@bytes : String, @rows : Int32, @label : String = "mixed-QBit")
      @data = @bytes.to_slice
      validate!
    end

    def validate_exact_row!(kv : String, kv_label : String = "slot.kv") : Nil
      expected = kv.to_slice
      unless expected.size >= EXACT_ROW_BYTES
        raise ArgumentError.new("#{kv_label} is truncated before exact row 0")
      end
      EXACT_ROW_BYTES.times do |index|
        unless @data[index] == expected[index]
          raise ArgumentError.new("#{@label} exact row 0 differs from #{kv_label} at byte #{index}")
        end
      end
    end

    private def read_u16(offset : Int32) : UInt16
      @data[offset].to_u16 | (@data[offset + 1].to_u16 << 8)
    end

    private def read_u32(offset : Int32) : UInt32
      @data[offset].to_u32 |
        (@data[offset + 1].to_u32 << 8) |
        (@data[offset + 2].to_u32 << 16) |
        (@data[offset + 3].to_u32 << 24)
    end

    private def record_bytes(kind : Int32) : Int32
      case kind
      when 0 then P4_RECORD_BYTES
      when 1 then P6_RECORD_BYTES
      when 2 then P8_RECORD_BYTES
      else
        raise ArgumentError.new("#{@label} has unsupported mixed-QBit kind #{kind}")
      end
    end

    private def validate_half!(bits : UInt16, where : String) : Nil
      if (bits & 0x7c00_u16) == 0x7c00_u16
        raise ArgumentError.new("#{@label} #{where} contains nonfinite FP16")
      end
    end

    private def validate_record!(offset : Int32, head : Int32, block : Int32,
                                 side : Int32, row : Int32) : Nil
      mean = read_u16(offset)
      scale = read_u16(offset + 2)
      validate_half!(mean, "record head=#{head} block=#{block} side=#{side} row=#{row} mean")
      validate_half!(scale, "record head=#{head} block=#{block} side=#{side} row=#{row} scale")
      if (scale & 0x8000_u16) != 0 && scale != 0x8000_u16
        raise ArgumentError.new("#{@label} record head=#{head} block=#{block} side=#{side} row=#{row} has negative scale")
      end

      previous = -1
      2.times do |patch|
        word = read_u32(offset + 4 + patch * 4)
        channel = (word & 0xff_u32).to_i
        reserved = (word >> 8) & 0xff_u32
        bits = (word >> 16).to_u16
        unless reserved == 0_u32
          raise ArgumentError.new("#{@label} record head=#{head} block=#{block} side=#{side} row=#{row} has nonzero correction reserved bits")
        end
        unless channel < CHANNELS && channel > previous
          raise ArgumentError.new("#{@label} record head=#{head} block=#{block} side=#{side} row=#{row} has invalid or unsorted correction channels")
        end
        validate_half!(bits, "record head=#{head} block=#{block} side=#{side} row=#{row} correction #{patch}")
        previous = channel
      end
    end

    private def validate! : Nil
      unless @rows.in?(BLOCK_ROWS..MAX_ROWS) && @rows % BLOCK_ROWS == 0
        raise ArgumentError.new("#{@label} cold row count must be a positive multiple of #{BLOCK_ROWS} up to #{MAX_ROWS}")
      end

      blocks = @rows // BLOCK_ROWS
      entry_count = HEADS * blocks * SIDES
      directory_start = EXACT_ROW_BYTES
      directory_end = directory_start.to_i64 + entry_count.to_i64 * 4
      unless directory_end <= @data.size
        raise ArgumentError.new("#{@label} is truncated before the mixed-QBit directory")
      end

      cursor = directory_end
      entry_index = 0
      HEADS.times do |head|
        blocks.times do |block|
          SIDES.times do |side|
            directory_offset = directory_start + entry_index * 4
            tagged_offset = read_u32(directory_offset)
            kind = (tagged_offset & 3_u32).to_i
            unless kind.in?(0..2)
              raise ArgumentError.new("#{@label} directory entry #{entry_index} has invalid kind tag #{kind}")
            end
            absolute_offset = (tagged_offset & 0xffff_fffc_u32).to_i64
            unless absolute_offset % 4 == 0
              raise ArgumentError.new("#{@label} directory entry #{entry_index} has an unaligned absolute offset")
            end
            unless absolute_offset == cursor
              raise ArgumentError.new("#{@label} directory entry #{entry_index} is out of order, overlaps, or leaves a payload gap")
            end

            stride = record_bytes(kind)
            block_bytes = BLOCK_ROWS.to_i64 * stride
            block_end = cursor + block_bytes
            unless block_end <= @data.size
              raise ArgumentError.new("#{@label} block head=#{head} block=#{block} side=#{side} is truncated")
            end
            BLOCK_ROWS.times do |row|
              record_offset = (cursor + row.to_i64 * stride).to_i
              validate_record!(record_offset, head, block, side, row)
            end
            cursor = block_end
            entry_index += 1
          end
        end
      end

      unless cursor == @data.size
        raise ArgumentError.new("#{@label} has trailing bytes after the canonical mixed-QBit payloads")
      end
    end
  end
end

struct ML::Dory2::Metal::Ops
  private MIX_KERNEL = {{ read_file("#{__DIR__}/kv_mix.metal") }}
  private MIX_SOURCE = P8_SINGLE_SOURCE + "\n" + MIX_KERNEL
  MIX_PLANES = 8

  def attention_mixed_qbit(q : Rows, k : Rows, v : Rows, hot : View, packed : View,
                           mix_levels : View, cold_rows : Int32, pos : Int32,
                           output : Rows, scratch : View) : Nil
    entries = (cold_rows // Dory2Reference::KVMixAttention::BLOCK_ROWS).to_i64 * 16
    min_bytes = Dory2Reference::KVMixAttention::EXACT_ROW_BYTES + entries * 4 + entries * 32 * Dory2Reference::KVMixAttention::P4_RECORD_BYTES
    max_bytes = Dory2Reference::KVMixAttention::EXACT_ROW_BYTES + entries * 4 + entries * 32 * Dory2Reference::KVMixAttention::P8_RECORD_BYTES
    unless !@strict_prefill && q.count == 1 && pos.in?(ATTENTION_SPLIT_MIN_POS...Config::CONTEXT_4B) &&
           cold_rows == 3072 && cold_rows <= pos && packed.offset % 8 == 0 && packed.size.in?(min_bytes..max_bytes) &&
           mix_levels.offset % 4 == 0 && mix_levels.size == Dory2Reference::KVMixAttention::LEVELS_TOTAL * 4 &&
           hot.size % KV_BYTES_PER_TOKEN == 0 && packed.buffer.valid? && mix_levels.buffer.valid?
      raise ArgumentError.new("Invalid Dory2 mixed-QBit prefix or decode position")
    end

    local_pos = pos - cold_rows
    validate_attention(q, k, v, hot, local_pos, output)
    planes = MIX_PLANES
    inputs = {q.storage, k.storage, v.storage, packed, mix_levels}
    writers = {hot, output.storage, scratch}
    if scratch.offset % 16 != 0 || scratch.size < (planes + 1) * ATTENTION_PARTIAL_FLOATS * 4 ||
       writers.any? { |dst| inputs.any? { |src| src.buffer.same?(dst.buffer) } } ||
       hot.buffer.same?(output.storage.buffer) || hot.buffer.same?(scratch.buffer) ||
       output.storage.buffer.same?(scratch.buffer)
      raise ArgumentError.new("Invalid Dory2 mixed-QBit scratch or aliased buffers")
    end

    partials = scratch.slice(0, ATTENTION_PARTIAL_FLOATS)
    blocks = scratch.slice(ATTENTION_PARTIAL_FLOATS, ATTENTION_PARTIAL_FLOATS * planes)
    kernel("dory2_kv_append", k.storage, v.storage, hot)
    @encoder.set_value(local_pos.to_u32, 3)
    @encoder.dispatch_1d(1024)
    set_attention_pipeline("dory2_attention_mixed_qbit_split", MIX_SOURCE)
    q[0].bind(@encoder, 0)
    hot.bind(@encoder, 1)
    blocks.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
    @encoder.set_value(pos.to_u32, 3)
    packed.bind(@encoder, 4)
    mix_levels.bind(@encoder, 5)
    @encoder.set_value(cold_rows.to_u32, 6)
    @encoder.dispatch_threadgroups({8, 16, planes}, {32, 1, 1})
    # The reducer uses this value only to count the eight complete partial
    # planes; KV reads above still use the true absolute position.
    reduce_p8(blocks, partials, output[0], planes * 4096 - 1)
  end

  # Diagnostic path: reconstruct every [row, side, head, channel] FP16 value.
  def mixed_qbit_unpack(packed : View, mix_levels : View, rows : Int32, output : View) : Nil
    entries = (rows // Dory2Reference::KVMixAttention::BLOCK_ROWS).to_i64 * 16
    min_bytes = Dory2Reference::KVMixAttention::EXACT_ROW_BYTES + entries * 4 + entries * 32 * Dory2Reference::KVMixAttention::P4_RECORD_BYTES
    max_bytes = Dory2Reference::KVMixAttention::EXACT_ROW_BYTES + entries * 4 + entries * 32 * Dory2Reference::KVMixAttention::P8_RECORD_BYTES
    unless rows == 3072 && rows % Dory2Reference::KVMixAttention::BLOCK_ROWS == 0 &&
           packed.offset % 8 == 0 && packed.size.in?(min_bytes..max_bytes) &&
           mix_levels.offset % 4 == 0 && mix_levels.size == Dory2Reference::KVMixAttention::LEVELS_TOTAL * 4 &&
           output.offset % 8 == 0 && output.size == rows.to_i64 * Dory2Reference::KVMixAttention::SIDES * Dory2Reference::KVMixAttention::HEADS * Dory2Reference::KVMixAttention::CHANNELS * 2 &&
           {packed, mix_levels}.all?(&.buffer.valid?) &&
           {packed, mix_levels}.all? { |view| !view.buffer.same?(output.buffer) }
      raise ArgumentError.new("Invalid Dory2 mixed-QBit diagnostic buffers")
    end

    set_attention_pipeline("dory2_mixed_qbit_unpack", MIX_SOURCE)
    packed.bind(@encoder, 0)
    mix_levels.bind(@encoder, 1)
    output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
    @encoder.set_value(rows.to_u32, 3)
    @encoder.dispatch_threadgroups({rows * Dory2Reference::KVMixAttention::SIDES * Dory2Reference::KVMixAttention::HEADS, 1, 1}, {32, 1, 1})
  end
end
