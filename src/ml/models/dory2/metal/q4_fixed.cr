# A lossless 1728-byte row for the Dory model's Q4_K weights with directly
# addressed code lanes and two packed six-bit descriptor groups per block.
module ML::Dory2::Metal::Q4Fixed
  extend self

  BLOCK_BYTES           = 144
  BLOCKS_PER_ROW        =  12
  NATIVE_ROW_BYTES      = BLOCK_BYTES * BLOCKS_PER_ROW
  CODES_ROW_BYTES       = 1536
  HEADERS_ROW_BYTES     =   48
  DESCRIPTORS_ROW_BYTES =  144
  DESCRIPTORS_OFFSET    = CODES_ROW_BYTES + HEADERS_ROW_BYTES
  ROW_BYTES             = CODES_ROW_BYTES + HEADERS_ROW_BYTES + DESCRIPTORS_ROW_BYTES

  # Pack one or more row-major width-3072 Q4_K rows. Metadata values are
  # copied losslessly, including arbitrary binary16 and six-bit bit patterns.
  def pack!(source : Bytes, target : Bytes) : Nil
    unless source.size > 0 && source.size % NATIVE_ROW_BYTES == 0
      raise ArgumentError.new("Invalid Dory2 Q4 fixed source size")
    end
    rows = source.size // NATIVE_ROW_BYTES
    unless target.size == rows * ROW_BYTES
      raise ArgumentError.new("Invalid Dory2 Q4 fixed destination size")
    end
    raise ArgumentError.new("Read-only Dory2 Q4 fixed destination") if target.read_only?

    src = source.to_unsafe.address
    dst = target.to_unsafe.address
    source_bytes = source.size.to_u64
    target_bytes = target.size.to_u64
    if src <= dst ? dst - src < source_bytes : src - dst < target_bytes
      raise ArgumentError.new("Overlapping Dory2 Q4 fixed buffers")
    end

    source_ptr = source.to_unsafe
    target_ptr = target.to_unsafe
    rows.times do |row|
      source_row = source_ptr + row * NATIVE_ROW_BYTES
      target_row = target_ptr + row * ROW_BYTES

      # Match Q4Wave's three 32-lane code waves exactly. Each lane owns eight
      # bytes from each 64-byte half of its native block payload.
      3.times do |wave|
        32.times do |lane|
          block = 4 * wave + lane // 8
          segment = lane % 8
          source_segment = source_row + block * BLOCK_BYTES + 16 + segment * 8
          target_segment = target_row + wave * 512 + lane * 16
          target_segment.copy_from(source_segment, 8)
          (target_segment + 8).copy_from(source_segment + 64, 8)
        end
      end

      BLOCKS_PER_ROW.times do |block|
        source_block = row.to_i64 * NATIVE_ROW_BYTES + block * BLOCK_BYTES
        target_header = row.to_i64 * ROW_BYTES + CODES_ROW_BYTES + block * 4
        target[target_header, 4].copy_from(source[source_block, 4])

        scale, minimum = read_descriptors(source, source_block + 4)
        metadata = row.to_i64 * ROW_BYTES + DESCRIPTORS_OFFSET + block * 12
        2.times do |iq|
          first = iq * 2
          packed = metadata + iq * 6
          write_four6!(target, packed,
            scale[first], scale[first + 1], scale[first + 4], scale[first + 5])
          write_four6!(target, packed + 3,
            minimum[first], minimum[first + 1], minimum[first + 4], minimum[first + 5])
        end
      end
    end
  end

  private def read_descriptors(source : Bytes, offset : Int64) : {StaticArray(UInt8, 8), StaticArray(UInt8, 8)}
    scale = StaticArray(UInt8, 8).new(0_u8)
    minimum = StaticArray(UInt8, 8).new(0_u8)
    4.times do |i|
      scale_lo = source[offset + i]
      minimum_lo = source[offset + 4 + i]
      high_nibbles = source[offset + 8 + i]
      scale[i] = scale_lo & 63_u8
      minimum[i] = minimum_lo & 63_u8
      scale[i + 4] = (high_nibbles & 15_u8) | ((scale_lo >> 6) << 4)
      minimum[i + 4] = (high_nibbles >> 4) | ((minimum_lo >> 6) << 4)
    end
    {scale, minimum}
  end

  private def write_four6!(target : Bytes, offset : Int64,
                           a : UInt8, b : UInt8, c : UInt8, d : UInt8) : Nil
    packed = a.to_u32 | (b.to_u32 << 6) | (c.to_u32 << 12) | (d.to_u32 << 18)
    target[offset] = (packed & 0xff_u32).to_u8
    target[offset + 1] = ((packed >> 8) & 0xff_u32).to_u8
    target[offset + 2] = ((packed >> 16) & 0xff_u32).to_u8
  end
end
