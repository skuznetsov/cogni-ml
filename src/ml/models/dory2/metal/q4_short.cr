# A lossless 1712-byte row for the Dory model's Q4_K weights.
module ML::Dory2::Metal::Q4Short
  extend self

  BLOCK_BYTES       = 144
  BLOCKS_PER_ROW    =  12
  NATIVE_ROW_BYTES  = BLOCK_BYTES * BLOCKS_PER_ROW
  CODES_BYTES       = 128 * BLOCKS_PER_ROW
  DESCRIPTORS_BYTES = 135
  SCALE_PAIRS_BYTES =  39
  BASES_BYTES       =   1
  ROW_BYTES         = CODES_BYTES + DESCRIPTORS_BYTES + SCALE_PAIRS_BYTES + BASES_BYTES + 1

  class NeedsWide < Exception
  end

  # Pack one or more row-major width-3072 Q4_K rows. Every row is validated
  # before the target is modified, so unsupported metadata fails closed.
  def pack!(source : Bytes, target : Bytes) : Nil
    unless source.size > 0 && source.size % NATIVE_ROW_BYTES == 0
      raise ArgumentError.new("Invalid Dory2 Q4 short source size")
    end
    rows = source.size // NATIVE_ROW_BYTES
    unless target.size == rows * ROW_BYTES
      raise ArgumentError.new("Invalid Dory2 Q4 short destination size")
    end
    raise ArgumentError.new("Read-only Dory2 Q4 short destination") if target.read_only?

    src = source.to_unsafe.address
    dst = target.to_unsafe.address
    source_bytes = source.size.to_u64
    target_bytes = target.size.to_u64
    if src <= dst ? dst - src < source_bytes : src - dst < target_bytes
      raise ArgumentError.new("Overlapping Dory2 Q4 short buffers")
    end

    bases = Array(Tuple(UInt8, UInt8)).new(rows) do |row|
      validate_row!(source, row.to_i64 * NATIVE_ROW_BYTES)
    end

    rows.times do |row|
      source_row = row.to_i64 * NATIVE_ROW_BYTES
      packed_row = row.to_i64 * ROW_BYTES
      base_d, base_min = bases[row]
      target[packed_row + CODES_BYTES, DESCRIPTORS_BYTES].fill(0_u8)
      pair_offset = packed_row + CODES_BYTES + DESCRIPTORS_BYTES
      target[pair_offset, SCALE_PAIRS_BYTES].fill(0_u8)

      BLOCKS_PER_ROW.times do |block|
        source_block = source_row + block * BLOCK_BYTES
        target[packed_row + block * 128, 128].copy_from(source[source_block + 16, 128])

        scale, minimum = read_descriptors(source, source_block + 4)
        write_vector!(target, packed_row, block * 2, scale)
        write_vector!(target, packed_row, block * 2 + 1, minimum)

        d_code = scale_code(read_u16(source, source_block), base_d)
        min_code = scale_code(read_u16(source, source_block + 2), base_min)
        packed_pair = d_code | (min_code << 13)
        bit_offset = block * 26
        byte_offset = pair_offset + bit_offset // 8
        shift = bit_offset % 8
        shifted = packed_pair.to_u64 << shift
        4.times do |i|
          target[byte_offset + i] |= ((shifted >> (8 * i)) & 0xff_u64).to_u8
        end
      end

      target[packed_row + CODES_BYTES + DESCRIPTORS_BYTES + SCALE_PAIRS_BYTES] =
        (base_d | (base_min << 4)).to_u8
      target[packed_row + ROW_BYTES - 1] = 0_u8
    end
  end

  private def validate_row!(source : Bytes, row_offset : Int64) : Tuple(UInt8, UInt8)
    min_d = 31
    max_d = 0
    min_min = 31
    max_min = 0
    BLOCKS_PER_ROW.times do |block|
      source_block = row_offset + block * BLOCK_BYTES
      d_exp = validate_half!(read_u16(source, source_block))
      min_exp = validate_half!(read_u16(source, source_block + 2))
      min_d = Math.min(min_d, d_exp)
      max_d = Math.max(max_d, d_exp)
      min_min = Math.min(min_min, min_exp)
      max_min = Math.max(max_min, min_exp)

      scale, minimum = read_descriptors(source, source_block + 4)
      validate_vector!(scale)
      validate_vector!(minimum)
    end
    if min_d > 15 || max_d - min_d > 7 || min_min > 15 || max_min - min_min > 7
      raise NeedsWide.new("Dory2 Q4 short row exceeds its exact exponent window")
    end
    {min_d.to_u8, min_min.to_u8}
  end

  private def validate_half!(bits : UInt16) : Int32
    if (bits & 0x8000_u16) != 0
      raise NeedsWide.new("Dory2 Q4 short scales require nonnegative binary16 values")
    end
    exponent = ((bits >> 10) & 0x1f_u16).to_i32
    if exponent == 31
      raise NeedsWide.new("Dory2 Q4 short scales require finite binary16 values")
    end
    exponent
  end

  private def validate_vector!(values : StaticArray(UInt8, 8)) : Nil
    all_zero = true
    has_max = false
    values.each do |value|
      all_zero &&= value.zero?
      has_max ||= value == 63_u8
    end
    return if all_zero
    unless has_max
      raise NeedsWide.new("Dory2 Q4 short descriptors require a six-bit 63 maximum")
    end
  end

  private def write_vector!(target : Bytes, row_offset : Int64, vector : Int32,
                            values : StaticArray(UInt8, 8)) : Nil
    index = -1
    8.times do |i|
      if values[i] == 63_u8
        index = i
        break
      end
    end
    word = 0_u64
    if index >= 0
      word = index.to_u64
      shift = 3
      8.times do |i|
        next if i == index
        word |= values[i].to_u64 << shift
        shift += 6
      end
    else
      # Reserved word 511 expands to the all-zero descriptor vector.
      word = 7_u64 | (63_u64 << 3)
    end
    bit_offset = vector * 45
    byte_offset = row_offset + CODES_BYTES + bit_offset // 8
    shift = bit_offset % 8
    shifted = word << shift
    count = (shift + 45 + 7) // 8
    count.times do |i|
      target[byte_offset + i] |= ((shifted >> (8 * i)) & 0xff_u64).to_u8
    end
  end

  private def read_descriptors(source : Bytes, offset : Int64) : {StaticArray(UInt8, 8), StaticArray(UInt8, 8)}
    scale = StaticArray(UInt8, 8).new(0_u8)
    minimum = StaticArray(UInt8, 8).new(0_u8)
    4.times do |i|
      scale[i] = source[offset + i] & 63_u8
      minimum[i] = source[offset + 4 + i] & 63_u8
      scale[i + 4] = (source[offset + 8 + i] & 0x0f_u8) | ((source[offset + i] >> 6) << 4)
      minimum[i + 4] = (source[offset + 8 + i] >> 4) | ((source[offset + 4 + i] >> 6) << 4)
    end
    {scale, minimum}
  end

  private def scale_code(bits : UInt16, base_exponent : UInt8) : UInt32
    exponent = ((bits >> 10) & 0x1f_u16).to_i32
    delta = exponent - base_exponent.to_i32
    unless 0 <= delta <= 7
      raise "Dory2 Q4 short scale escaped its validated exponent window"
    end
    (delta.to_u32 << 10) | (bits.to_u32 & 0x03ff_u32)
  end

  private def read_u16(bytes : Bytes, offset : Int64) : UInt16
    bytes[offset].to_u16 | (bytes[offset + 1].to_u16 << 8)
  end
end
