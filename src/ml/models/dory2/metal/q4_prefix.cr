# Lossless three-plane Q4 code packets for Dory2 Metal. Each wave either stores
# a prefix-coded 3-bit representation with compact tails, or the original lane
# payload when the tails would exceed the fixed raw wave size.
module ML::Dory2::Metal::Q4Prefix
  extend self

  BLOCK_BYTES              = 144
  HEADER_BYTES             =  16
  BLOCKS_PER_ROW           =  12
  NATIVE_ROW_BYTES         = BLOCK_BYTES * BLOCKS_PER_ROW
  WAVES_PER_ROW            =  3
  LANES_PER_WAVE           = 32
  BLOCKS_PER_WAVE          =  4
  DIRECTORY_WORDS          = WAVES_PER_ROW
  DIRECTORY_BYTES          = 4
  DIRECTORY_ROW_BYTES      = DIRECTORY_WORDS * DIRECTORY_BYTES
  WAVE_HEADERS_BYTES       = BLOCKS_PER_WAVE * HEADER_BYTES
  WAVE_PLANES_BYTES        = 3 * LANES_PER_WAVE * 4
  WAVE_RAW_CODES_BYTES     = LANES_PER_WAVE * 16
  WAVE_RAW_BYTES           = WAVE_HEADERS_BYTES + WAVE_RAW_CODES_BYTES
  WAVE_TAIL_START          = WAVE_HEADERS_BYTES + WAVE_PLANES_BYTES
  MAX_COMPRESSED_TAIL_BITS =             992
  GUARD_BYTES              =               8
  RAW_DIRECTORY_FLAG       = 0x8000_0000_u32

  # Per input byte, store the two-nibble plane masks, compact tail bits, and
  # the number of selected bits for each tail. This keeps nibble decoding out
  # of the matrix-sized hot loops.
  private PAIR_LUT = StaticArray(UInt16, 256).new do |byte_index|
    p0 = 0_u16
    p1 = 0_u16
    p2 = 0_u16
    low_tail = 0_u16
    high_tail = 0_u16
    low_count = 0_u16
    high_count = 0_u16
    byte = byte_index.to_u8
    2.times do |nibble|
      q = nibble == 0 ? byte & 0x0f_u8 : byte >> 4
      sign = q >= 8_u8
      m = sign ? q - 8_u8 : 7_u8 - q
      bit = 1_u16 << nibble
      p0 |= bit if sign
      if m >= 2_u8
        p1 |= bit
        if (m & 1_u8) != 0
          low_tail |= 1_u16 << low_count
        end
        low_count += 1_u16
      end
      if m == 1_u8 || m >= 4_u8
        p2 |= bit
        if m >= 4_u8
          if (m & 2_u8) != 0
            high_tail |= 1_u16 << high_count
          end
          high_count += 1_u16
        end
      end
    end
    p0 | (p1 << 2) | (p2 << 4) | (low_tail << 6) | (high_tail << 8) |
      (low_count << 12) | (high_count << 14)
  end

  # Return the complete packed matrix size, including its directory and guard.
  # A positive source extent must contain whole width-3072 Q4_K rows.
  def packed_bytes(source : Bytes) : Int32
    rows = validate_source_size!(source)
    source_ptr = source.to_unsafe
    total = rows.to_i64 * DIRECTORY_ROW_BYTES + GUARD_BYTES
    row = 0
    while row < rows
      source_row = source_ptr + row * NATIVE_ROW_BYTES
      wave = 0
      while wave < WAVES_PER_ROW
        tail_bits = wave_tail_bits(source_row, wave)
        total += wave_bytes(tail_bits)
        if total > Int32::MAX
          raise ArgumentError.new("Packed Dory2 Q4 prefix matrix exceeds Int32 size")
        end
        wave += 1
      end
      row += 1
    end
    total.to_i32
  end

  # Pack one or more width-3072 Q4_K rows. All validation, including the
  # content-dependent destination size, finishes before the first write.
  def pack!(source : Bytes, target : Bytes) : Nil
    expected_bytes = packed_bytes(source)
    unless target.size == expected_bytes
      raise ArgumentError.new("Invalid Dory2 Q4 prefix destination size")
    end
    raise ArgumentError.new("Read-only Dory2 Q4 prefix destination") if target.read_only?

    src_address = source.to_unsafe.address
    dst_address = target.to_unsafe.address
    source_bytes = source.size.to_u64
    target_bytes = target.size.to_u64
    if src_address <= dst_address ? dst_address - src_address < source_bytes : src_address - dst_address < target_bytes
      raise ArgumentError.new("Overlapping Dory2 Q4 prefix buffers")
    end

    rows = source.size // NATIVE_ROW_BYTES
    source_ptr = source.to_unsafe
    target_ptr = target.to_unsafe
    target.fill(0_u8)

    cursor = rows * DIRECTORY_ROW_BYTES
    rows.times do |row|
      source_row = source_ptr + row * NATIVE_ROW_BYTES
      WAVES_PER_ROW.times do |wave|
        tail_bits = wave_tail_bits(source_row, wave)
        raw = tail_bits > MAX_COMPRESSED_TAIL_BITS
        directory_offset = (row * WAVES_PER_ROW + wave) * DIRECTORY_BYTES
        directory_word = cursor.to_u32
        directory_word |= RAW_DIRECTORY_FLAG if raw
        write_u32(target_ptr, directory_offset, directory_word)

        if raw
          pack_raw_wave!(source_row, wave, target_ptr + cursor)
          cursor += WAVE_RAW_BYTES
        else
          pack_compressed_wave!(source_row, wave, target_ptr + cursor)
          cursor += wave_bytes(tail_bits)
        end
      end
    end
  end

  private def validate_source_size!(source : Bytes) : Int32
    unless source.size > 0 && source.size % NATIVE_ROW_BYTES == 0
      raise ArgumentError.new("Invalid Dory2 Q4 prefix source size")
    end
    source.size // NATIVE_ROW_BYTES
  end

  private def wave_bytes(tail_bits : Int32) : Int32
    return WAVE_RAW_BYTES if tail_bits > MAX_COMPRESSED_TAIL_BITS
    tail_bytes = ((tail_bits + 31) // 32) * 4
    WAVE_TAIL_START + tail_bytes
  end

  # Count the variable suffix bits in the wave's 32 native lanes. Nibble order
  # is low then high within each byte, over the first and second 64-byte halves.
  private def wave_tail_bits(source_row : Pointer(UInt8), wave : Int32) : Int32
    total = 0
    LANES_PER_WAVE.times do |lane|
      block = wave * BLOCKS_PER_WAVE + lane // 8
      segment = source_row + block * BLOCK_BYTES + HEADER_BYTES + (lane % 8) * 8
      8.times do |byte_index|
        pair = PAIR_LUT[segment[byte_index].to_i32]
        total += ((pair >> 12) & 3_u16).to_i32
        total += ((pair >> 14) & 3_u16).to_i32

        pair = PAIR_LUT[segment[64 + byte_index].to_i32]
        total += ((pair >> 12) & 3_u16).to_i32
        total += ((pair >> 14) & 3_u16).to_i32
      end
    end
    total
  end

  private def pack_raw_wave!(source_row : Pointer(UInt8), wave : Int32,
                             target_wave : Pointer(UInt8)) : Nil
    BLOCKS_PER_WAVE.times do |block_in_wave|
      source_block = source_row + (wave * BLOCKS_PER_WAVE + block_in_wave) * BLOCK_BYTES
      (target_wave + block_in_wave * HEADER_BYTES).copy_from(source_block, HEADER_BYTES)
    end

    LANES_PER_WAVE.times do |lane|
      block = wave * BLOCKS_PER_WAVE + lane // 8
      segment = source_row + block * BLOCK_BYTES + HEADER_BYTES + (lane % 8) * 8
      target_segment = target_wave + WAVE_HEADERS_BYTES + lane * 16
      target_segment.copy_from(segment, 8)
      (target_segment + 8).copy_from(segment + 64, 8)
    end
  end

  private def pack_compressed_wave!(source_row : Pointer(UInt8), wave : Int32,
                                    target_wave : Pointer(UInt8)) : Nil
    BLOCKS_PER_WAVE.times do |block_in_wave|
      source_block = source_row + (wave * BLOCKS_PER_WAVE + block_in_wave) * BLOCK_BYTES
      (target_wave + block_in_wave * HEADER_BYTES).copy_from(source_block, HEADER_BYTES)
    end

    plane0 = target_wave + WAVE_HEADERS_BYTES
    plane1 = plane0 + LANES_PER_WAVE * 4
    plane2 = plane1 + LANES_PER_WAVE * 4
    tail_start = target_wave + WAVE_TAIL_START
    tail_bit = 0

    LANES_PER_WAVE.times do |lane|
      block = wave * BLOCKS_PER_WAVE + lane // 8
      segment = source_row + block * BLOCK_BYTES + HEADER_BYTES + (lane % 8) * 8
      p0 = 0_u32
      p1 = 0_u32
      p2 = 0_u32
      low_tail = 0_u32
      low_count = 0
      high_tail = 0_u32
      high_count = 0

      16.times do |byte_index|
        byte = byte_index < 8 ? segment[byte_index] : segment[64 + byte_index - 8]
        pair = PAIR_LUT[byte.to_i32]
        shift = byte_index * 2
        p0 |= (pair & 3_u16).to_u32 << shift
        p1 |= ((pair >> 2) & 3_u16).to_u32 << shift
        p2 |= ((pair >> 4) & 3_u16).to_u32 << shift

        pair_low_count = ((pair >> 12) & 3_u16).to_i32
        if pair_low_count > 0
          low_tail |= ((pair >> 6) & 3_u16).to_u32 << low_count
          low_count += pair_low_count
        end

        pair_high_count = ((pair >> 14) & 3_u16).to_i32
        if pair_high_count > 0
          high_tail |= ((pair >> 8) & 3_u16).to_u32 << high_count
          high_count += pair_high_count
        end
      end

      write_u32(plane0, lane * 4, p0)
      write_u32(plane1, lane * 4, p1)
      write_u32(plane2, lane * 4, p2)
      tail_bit = append_bits!(tail_start, tail_bit, low_tail, low_count)
      tail_bit = append_bits!(tail_start, tail_bit, high_tail, high_count)
    end
  end

  private def append_bits!(target : Pointer(UInt8), start_bit : Int32,
                           values : UInt32, count : Int32) : Int32
    return start_bit if count == 0
    byte_offset = start_bit // 8
    bit_shift = start_bit % 8
    word = values.to_u64 << bit_shift
    byte_count = (count + bit_shift + 7) // 8
    byte_count.times do |byte|
      target[byte_offset + byte] |= ((word >> (byte * 8)) & 0xff_u64).to_u8
    end
    start_bit + count
  end

  private def write_u32(target : Pointer(UInt8), offset : Int32, value : UInt32) : Nil
    4.times do |byte|
      target[offset + byte] = ((value >> (byte * 8)) & 0xff_u32).to_u8
    end
  end
end
