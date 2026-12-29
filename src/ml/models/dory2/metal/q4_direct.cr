# A lossless 1776-byte row for direct-address Dory2 Q4_K loads.
module ML::Dory2::Metal::Q4Direct
  extend self

  BLOCK_BYTES       = 144
  BLOCKS_PER_ROW    =  12
  NATIVE_ROW_BYTES  = BLOCK_BYTES * BLOCKS_PER_ROW
  CODES_BYTES       = 128 * BLOCKS_PER_ROW
  DH_BYTES          = 4 * BLOCKS_PER_ROW
  DESCRIPTORS_BYTES = 16 * BLOCKS_PER_ROW
  ROW_BYTES         = CODES_BYTES + DH_BYTES + DESCRIPTORS_BYTES

  # Pack one or more row-major width-3072 Q4_K rows. Code chunks use the
  # Q4Wave lane mapping, followed by raw d/dmin half pairs and two directly
  # addressed scale/minimum records for each block. All validation precedes
  # writes so invalid extents and overlapping buffers fail closed.
  def pack!(source : Bytes, target : Bytes) : Nil
    unless source.size > 0 && source.size % NATIVE_ROW_BYTES == 0
      raise ArgumentError.new("Invalid Dory2 Q4 direct source size")
    end
    rows = source.size // NATIVE_ROW_BYTES
    unless target.size == rows * ROW_BYTES
      raise ArgumentError.new("Invalid Dory2 Q4 direct destination size")
    end
    raise ArgumentError.new("Read-only Dory2 Q4 direct destination") if target.read_only?

    src = source.to_unsafe.address
    dst = target.to_unsafe.address
    source_bytes = source.size.to_u64
    target_bytes = target.size.to_u64
    if src <= dst ? dst - src < source_bytes : src - dst < target_bytes
      raise ArgumentError.new("Overlapping Dory2 Q4 direct buffers")
    end

    source_ptr = source.to_unsafe
    target_ptr = target.to_unsafe
    rows.times do |row|
      source_row = source_ptr + row * NATIVE_ROW_BYTES
      target_row = target_ptr + row * ROW_BYTES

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
        source_block = source_row + block * BLOCK_BYTES
        (target_row + CODES_BYTES + block * 4).copy_from(source_block, 4)
        descriptor = source_block + 4
        scales = StaticArray(UInt8, 8).new(0_u8)
        minima = StaticArray(UInt8, 8).new(0_u8)
        4.times do |i|
          scale_lo = descriptor[i]
          minimum_lo = descriptor[4 + i]
          scale_hi = descriptor[8 + i]
          scales[i] = scale_lo & 63_u8
          minima[i] = minimum_lo & 63_u8
          scales[i + 4] = (scale_hi & 0x0f_u8) | ((scale_lo >> 6) << 4)
          minima[i + 4] = (scale_hi >> 4) | ((minimum_lo >> 6) << 4)
        end

        metadata = target_row + CODES_BYTES + DH_BYTES + block * 16
        2.times do |iq|
          i = iq * 2
          output = metadata + iq * 8
          output[0] = scales[i]
          output[1] = scales[i + 1]
          output[2] = minima[i]
          output[3] = minima[i + 1]
          output[4] = scales[i + 4]
          output[5] = scales[i + 5]
          output[6] = minima[i + 4]
          output[7] = minima[i + 5]
        end
      end
    end
  end
end
