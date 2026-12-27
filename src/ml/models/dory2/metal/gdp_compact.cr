module ML::Dory2::Metal::GDPCompact
  extend self

  Q4_BLOCK_BYTES         = 144
  Q4_BLOCKS_PER_ROW      =  12
  Q4_NATIVE_ROW_BYTES    = Q4_BLOCK_BYTES * Q4_BLOCKS_PER_ROW
  Q4_CODES_BYTES_PER_ROW = 128 * Q4_BLOCKS_PER_ROW
  Q4_SCALE_BYTES_PER_ROW = 12 * Q4_BLOCKS_PER_ROW
  Q4_SCALE_PAIRS_BYTES   = 39
  Q4_ROW_BYTES           = Q4_CODES_BYTES_PER_ROW + Q4_SCALE_BYTES_PER_ROW + Q4_SCALE_PAIRS_BYTES + 1

  # An exact compact row has an eight-exponent window for positive finite
  # binary16 scales. The original tensor is left usable when any row falls
  # outside that encoding.
  class NeedsWide < Exception
  end

  # Pack a row-major Q4_K matrix whose input dimension is 3072. Source and
  # destination extents must match exactly. All rows are checked before the
  # destination is touched, so NeedsWide never publishes a partial matrix.
  def pack_q4_k_matrix!(source : Bytes, rows : Int32, packed : Bytes) : Nil
    raise ArgumentError.new("Empty Dory2 GDP matrix") unless rows > 0
    source_bytes = rows.to_i64 * Q4_NATIVE_ROW_BYTES
    packed_bytes = rows.to_i64 * Q4_ROW_BYTES
    unless source.size.to_i64 == source_bytes && packed.size.to_i64 == packed_bytes
      raise ArgumentError.new("Invalid Dory2 GDP Q4 compact source or destination size")
    end

    raise ArgumentError.new("Read-only compact GDP destination") if packed.read_only?
    src = source.to_unsafe.address
    dst = packed.to_unsafe.address
    if src <= dst ? dst - src < source_bytes.to_u64 : src - dst < packed_bytes.to_u64
      raise ArgumentError.new("Overlapping compact GDP buffers")
    end
    bases = Array(Tuple(UInt8, UInt8)).new(rows) do |row|
      row_bases!(source, row.to_i64 * Q4_NATIVE_ROW_BYTES)
    end

    rows.times do |row|
      source_row = row.to_i64 * Q4_NATIVE_ROW_BYTES
      packed_row = row.to_i64 * Q4_ROW_BYTES
      base_d, base_min = bases[row]

      pair_offset = packed_row + Q4_CODES_BYTES_PER_ROW + Q4_SCALE_BYTES_PER_ROW
      packed[pair_offset, Q4_SCALE_PAIRS_BYTES].fill(0_u8)

      Q4_BLOCKS_PER_ROW.times do |block|
        source_block = source_row + block * Q4_BLOCK_BYTES

        code_offset = packed_row + block * 128
        packed[code_offset, 128].copy_from(source[source_block + 16, 128])

        scale_offset = packed_row + Q4_CODES_BYTES_PER_ROW + block * 12
        packed[scale_offset, 12].copy_from(source[source_block + 4, 12])

        d_bits = read_u16(source, source_block)
        min_bits = read_u16(source, source_block + 2)
        d_code = scale_code(d_bits, base_d)
        min_code = scale_code(min_bits, base_min)
        pair = d_code | (min_code << 13)
        bit_offset = block * 26
        byte_offset = pair_offset + bit_offset // 8
        shift = bit_offset % 8
        shifted = pair.to_u64 << shift
        4.times do |i|
          packed[byte_offset + i] |= ((shifted >> (8 * i)) & 0xff_u64).to_u8
        end
      end

      packed[packed_row + Q4_ROW_BYTES - 1] = (base_d.to_u16 | (base_min.to_u16 << 4)).to_u8
    end
  end

  private def row_bases!(source : Bytes, row_offset : Int64) : Tuple(UInt8, UInt8)
    min_d = 31
    max_d = 0
    min_min = 31
    max_min = 0
    Q4_BLOCKS_PER_ROW.times do |block|
      source_block = row_offset + block * Q4_BLOCK_BYTES
      d_exp = validate_half_scale!(read_u16(source, source_block))
      min_exp = validate_half_scale!(read_u16(source, source_block + 2))
      min_d = Math.min(min_d, d_exp)
      max_d = Math.max(max_d, d_exp)
      min_min = Math.min(min_min, min_exp)
      max_min = Math.max(max_min, min_exp)
    end
    if min_d > 15 || max_d - min_d > 7 || min_min > 15 || max_min - min_min > 7
      raise NeedsWide.new("Dory2 GDP Q4 row exceeds the exact compact exponent window")
    end
    {min_d.to_u8, min_min.to_u8}
  end

  private def validate_half_scale!(bits : UInt16) : Int32
    if (bits & 0x8000_u16) != 0
      raise NeedsWide.new("Dory2 GDP Q4 compact scales require nonnegative binary16 values")
    end
    exponent = ((bits >> 10) & 0x1f_u16).to_i32
    if exponent == 31
      raise NeedsWide.new("Dory2 GDP Q4 compact scales require finite binary16 values")
    end
    exponent
  end

  private def scale_code(bits : UInt16, base_exponent : UInt8) : UInt32
    exponent = ((bits >> 10) & 0x1f_u16).to_i32
    delta = exponent - base_exponent.to_i32
    unless 0 <= delta <= 7
      raise "Dory2 GDP Q4 compact scale escaped its validated exponent window"
    end
    (delta.to_u32 << 10) | (bits.to_u32 & 0x03ff_u32)
  end

  private def read_u16(bytes : Bytes, offset : Int64) : UInt16
    bytes[offset].to_u16 | (bytes[offset + 1].to_u16 << 8)
  end
end
