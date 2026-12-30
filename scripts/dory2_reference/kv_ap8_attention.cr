require "../../src/ml/models/dory2/metal/p8_attention"

module Dory2Reference::KVAP8Attention
  HEADS                 =   8
  CHANNELS              = 128
  SIDES                 =   2
  BLOCK_ROWS            =  64
  MAX_ROWS              = ML::Dory2::Config::CONTEXT_4B
  CODE_BYTES_PER_VECTOR = CHANNELS

  record DirectoryEntry,
    head : Int32,
    block : Int32,
    side : Int32,
    offset : Int32,
    exact_exceptions : Int32

  class Payload
    getter bytes : String
    getter rows : Int32
    getter directory : Array(DirectoryEntry)

    def initialize(@bytes : String, @rows : Int32, @label : String = "AP8")
      @directory = [] of DirectoryEntry
      validate!
    end

    private def read_u16(data : Bytes, offset : Int32) : UInt16
      data[offset].to_u16 | (data[offset + 1].to_u16 << 8)
    end

    private def read_u32(data : Bytes, offset : Int32) : UInt32
      data[offset].to_u32 |
        (data[offset + 1].to_u32 << 8) |
        (data[offset + 2].to_u32 << 16) |
        (data[offset + 3].to_u32 << 24)
    end

    private def validate_record!(data : Bytes, offset : Int32, head : Int32, block : Int32,
                                 side : Int32, position : Int32, exact_exceptions : Int32) : Nil
      mean = read_u16(data, offset)
      sigma = read_u16(data, offset + 2)
      # All-ones exponents are nonfinite. Either signed zero is legal.
      if (mean & 0x7c00_u16) == 0x7c00_u16 || (sigma >= 0x7c00_u16 && sigma != 0x8000_u16)
        raise ArgumentError.new("#{@label} block head=#{head} block=#{block} side=#{side} position=#{position} has invalid half moments")
      end

      previous = -1
      exact_exceptions.times do |exception|
        word_offset = offset + 4 + (exception // 2) * 4
        word = read_u32(data, word_offset)
        slot = exception % 2
        channel = ((word >> (slot * 8)) & 0xff_u32).to_i
        if channel >= CHANNELS || channel <= previous
          raise ArgumentError.new("#{@label} block head=#{head} block=#{block} side=#{side} position=#{position} has invalid or unsorted exact exception channels")
        end
        if ((word >> (16 + slot * 8)) & 0x7c_u32) == 0x7c_u32
          raise ArgumentError.new("#{@label} block head=#{head} block=#{block} side=#{side} position=#{position} has a nonfinite exact value")
        end
        previous = channel
      end
    end

    private def validate! : Nil
      unless @rows.in?(1..MAX_ROWS) && @rows % BLOCK_ROWS == 0
        raise ArgumentError.new("#{@label} cold row count must be a positive multiple of #{BLOCK_ROWS} up to #{MAX_ROWS}")
      end

      data = @bytes.to_slice
      code_bytes = @rows.to_i64 * HEADS * SIDES * CHANNELS
      blocks = @rows // BLOCK_ROWS
      entry_count = HEADS * blocks * SIDES
      directory_bytes = entry_count.to_i64 * 4
      metadata_start = code_bytes + directory_bytes
      unless metadata_start <= data.size
        raise ArgumentError.new("#{@label} is truncated before the AP8 directory")
      end

      cursor = metadata_start.to_i64
      entry_index = 0
      HEADS.times do |head|
        blocks.times do |block|
          SIDES.times do |side|
            directory_offset = (code_bytes + entry_index.to_i64 * 4).to_i
            tagged_offset = read_u32(data, directory_offset)
            exact_exceptions = (tagged_offset & 1_u32) == 1_u32 ? 4 : 2
            absolute_offset = (tagged_offset & 0xffff_fffe_u32).to_i64
            unless absolute_offset % 16 == 0
              raise ArgumentError.new("#{@label} directory entry #{entry_index} has a non-16-byte-aligned absolute offset")
            end
            unless absolute_offset == cursor
              raise ArgumentError.new("#{@label} directory entry #{entry_index} is out of order, overlaps, or leaves a metadata gap")
            end

            record_bytes = if exact_exceptions == 4
                             12
                           else
                             8
                           end
            block_bytes = BLOCK_ROWS * record_bytes
            block_end = cursor + block_bytes
            unless block_end <= data.size
              raise ArgumentError.new("#{@label} block head=#{head} block=#{block} side=#{side} is truncated")
            end

            BLOCK_ROWS.times do |position|
              record_offset = (cursor + position * record_bytes).to_i
              validate_record!(data, record_offset, head, block, side, position, exact_exceptions)
            end
            @directory << DirectoryEntry.new(head, block, side, absolute_offset.to_i, exact_exceptions)
            cursor = block_end
            entry_index += 1
          end
        end
      end

      unless cursor == data.size
        raise ArgumentError.new("#{@label} has trailing bytes after the canonical AP8 metadata")
      end
    end
  end
end

struct ML::Dory2::Metal::Ops
  private AP8_KERNEL         = {{ read_file("#{__DIR__}/kv_ap8.metal") }}
  private AP8_SOURCE         = P8_SINGLE_SOURCE + "\n#define DORY2_AP8_CONTROL 0\n" + AP8_KERNEL
  private AP8_CONTROL_SOURCE = P8_SINGLE_SOURCE + "\n#define DORY2_AP8_CONTROL 1\n" + AP8_KERNEL
  AP8_PLANES         = 8

  def attention_ap8(q : Rows, k : Rows, v : Rows, hot : View, packed : View, p8_levels : View,
                    cold_rows : Int32, pos : Int32, output : Rows, scratch : View, *, control : Bool = false) : Nil
    code_bytes = cold_rows.to_i64 * KVAP8_BYTES_PER_ROW
    entries = (cold_rows // 64).to_i64 * 16
    min_bytes = code_bytes + entries * 4 + entries * 64 * 8
    max_bytes = code_bytes + entries * 4 + entries * 64 * 12
    size_valid = control ? packed.size == cold_rows.to_i64 * P8Codec::COMPACT_ROW_BYTES : packed.size.in?(min_bytes..max_bytes)
    unless !@strict_prefill && q.count == 1 && cold_rows == 3072 && pos.in?(cold_rows...4096) &&
           packed.offset % 16 == 0 && size_valid &&
           p8_levels.offset % 4 == 0 && p8_levels.size == 256 * 4 &&
           hot.size % KV_BYTES_PER_TOKEN == 0 && packed.buffer.valid? && p8_levels.buffer.valid?
      raise ArgumentError.new("Invalid Dory2 adaptive P8 prefix or decode position")
    end

    local_pos = pos - cold_rows
    validate_attention(q, k, v, hot, local_pos, output)
    planes = AP8_PLANES
    inputs = {q.storage, k.storage, v.storage, packed, p8_levels}
    writers = {hot, output.storage, scratch}
    if scratch.offset % 16 != 0 || scratch.size < (planes + 1) * ATTENTION_PARTIAL_FLOATS * 4 ||
       writers.any? { |dst| inputs.any? { |src| src.buffer.same?(dst.buffer) } } ||
       hot.buffer.same?(output.storage.buffer) || hot.buffer.same?(scratch.buffer) ||
       output.storage.buffer.same?(scratch.buffer)
      raise ArgumentError.new("Invalid Dory2 adaptive P8 scratch or aliased buffers")
    end

    partials = scratch.slice(0, ATTENTION_PARTIAL_FLOATS)
    blocks = scratch.slice(ATTENTION_PARTIAL_FLOATS, ATTENTION_PARTIAL_FLOATS * planes)
    kernel("dory2_kv_append", k.storage, v.storage, hot)
    @encoder.set_value(local_pos.to_u32, 3)
    @encoder.dispatch_1d(1024)
    if control
      set_attention_pipeline("dory2_attention_p8_control_split", AP8_CONTROL_SOURCE)
    else
      set_attention_pipeline("dory2_attention_ap8_split", AP8_SOURCE)
    end
    q[0].bind(@encoder, 0)
    hot.bind(@encoder, 1)
    blocks.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
    @encoder.set_value(pos.to_u32, 3)
    packed.bind(@encoder, 4)
    p8_levels.bind(@encoder, 5)
    @encoder.set_value(cold_rows.to_u32, 6)
    @encoder.dispatch_threadgroups({8, 16, planes}, {32, 1, 1})
    # The reducer uses pos solely to count 256-key planes per partition.
    # Supply the shape of our eight complete partial planes. KV reads and
    # appends above use the true position.
    reduce_p8(blocks, partials, output[0], planes * 4096 - 1)
  end

  # One SIMD32 threadgroup reconstructs each canonical [row,side,head] vector.
  def ap8_unpack(packed : View, p8_levels : View, rows : Int32, output : View) : Nil
    code_bytes = rows.to_i64 * KVAP8_BYTES_PER_ROW
    entries = (rows // 64).to_i64 * 16
    min_bytes = code_bytes + entries * 4 + entries * 64 * 8
    max_bytes = code_bytes + entries * 4 + entries * 64 * 12
    unless rows.in?(64..Config::CONTEXT_4B) && rows % 64 == 0 &&
           packed.offset % 16 == 0 && packed.size.in?(min_bytes..max_bytes) &&
           p8_levels.offset % 4 == 0 && p8_levels.size == 256 * 4 &&
           output.offset % 8 == 0 && output.size == rows.to_i64 * 16 * 128 * 2 &&
           {packed, p8_levels}.all?(&.buffer.valid?) &&
           {packed, p8_levels}.all? { |view| !view.buffer.same?(output.buffer) }
      raise ArgumentError.new("Invalid Dory2 adaptive P8 diagnostic buffers")
    end

    set_attention_pipeline("dory2_ap8_unpack", AP8_SOURCE)
    packed.bind(@encoder, 0)
    p8_levels.bind(@encoder, 1)
    output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
    @encoder.set_value(rows.to_u32, 3)
    @encoder.dispatch_threadgroups({rows * 16, 1, 1}, {32, 1, 1})
  end

  private KVAP8_BYTES_PER_ROW = 16 * 128
end
