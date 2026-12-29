# Lossless paired-row Q4_K storage for Dory2 Metal. The code payloads use the
# Q4Wave lane order; each row's half-scale pair is split into 13 low/high bits.
module ML::Dory2::Metal::Q4Column
  extend self

  BLOCK_BYTES        = 144
  BLOCKS_PER_ROW     =  12
  NATIVE_ROW_BYTES   = BLOCK_BYTES * BLOCKS_PER_ROW
  CODES_ROW_BYTES    = 1536
  CODES_PAIR_BYTES   = CODES_ROW_BYTES * 2
  METADATA_ROW_BYTES = 184
  NATIVE_PAIR_BYTES  = NATIVE_ROW_BYTES * 2
  PAIR_BYTES         = CODES_PAIR_BYTES + METADATA_ROW_BYTES * 2
  ROW_BYTES          = PAIR_BYTES // 2

  private MAX_D_BITS      = 8191
  private BIASED_BASE     = 4096
  private MAX_BIASED_BITS = 8191

  # Pack adjacent row-major width-3072 Q4_K rows into 3440-byte pairs. Header
  # validation completes before any destination write, so invalid half scales
  # cannot leave a partial cache value behind.
  def pack!(source : Bytes, target : Bytes) : Nil
    unless source.size > 0 && source.size % NATIVE_PAIR_BYTES == 0
      raise ArgumentError.new("Invalid Dory2 Q4 column source size")
    end

    pairs = source.size // NATIVE_PAIR_BYTES
    unless target.size == pairs * PAIR_BYTES
      raise ArgumentError.new("Invalid Dory2 Q4 column destination size")
    end
    raise ArgumentError.new("Read-only Dory2 Q4 column destination") if target.read_only?

    src_address = source.to_unsafe.address
    dst_address = target.to_unsafe.address
    source_bytes = source.size.to_u64
    target_bytes = target.size.to_u64
    if src_address <= dst_address ? dst_address - src_address < source_bytes : src_address - dst_address < target_bytes
      raise ArgumentError.new("Overlapping Dory2 Q4 column buffers")
    end

    validate_headers!(source, pairs)

    source_ptr = source.to_unsafe
    target_ptr = target.to_unsafe
    pairs.times do |pair|
      source_pair = source_ptr + pair * NATIVE_PAIR_BYTES
      target_pair = target_ptr + pair * PAIR_BYTES

      2.times do |row_in_pair|
        source_row = source_pair + row_in_pair * NATIVE_ROW_BYTES
        code_row = target_pair + row_in_pair * CODES_ROW_BYTES
        metadata_row = target_pair + CODES_PAIR_BYTES + row_in_pair * METADATA_ROW_BYTES

        # Three waves of 32 lanes. Each lane receives eight bytes from each
        # 64-byte half of its source block payload.
        3.times do |wave|
          32.times do |lane|
            block = 4 * wave + lane // 8
            segment = lane % 8
            source_segment = source_row + block * BLOCK_BYTES + 16 + segment * 8
            target_segment = code_row + wave * 512 + lane * 16
            target_segment.copy_from(source_segment, 8)
            (target_segment + 8).copy_from(source_segment + 64, 8)
          end
        end

        4.times do |ix|
          high_word = 0_u32
          3.times do |wave|
            block = wave * 4 + ix
            header = source_row + block * BLOCK_BYTES
            d = read_u16(header)
            dmin = read_u16(header + 2)
            biased = dmin.to_i32 - d.to_i32 + BIASED_BASE

            low = (d & 0xff_u16) | ((biased.to_u16 & 0xff_u16) << 8)
            low_offset = block * 2
            metadata_row[low_offset] = (low & 0xff_u16).to_u8
            metadata_row[low_offset + 1] = (low >> 8).to_u8

            descriptor = metadata_row + 40 + block * 12
            descriptor.copy_from(header + 4, 12)

            field = (d.to_u32 >> 8) | ((biased.to_u32 >> 8) << 5)
            high_word |= field << (wave * 10)
          end
          high_offset = 24 + ix * 4
          4.times do |byte|
            metadata_row[high_offset + byte] = ((high_word >> (byte * 8)) & 0xff_u32).to_u8
          end
        end
      end
    end
  end

  private def validate_headers!(source : Bytes, pairs : Int32) : Nil
    pairs.times do |pair|
      2.times do |row_in_pair|
        row = pair * 2 + row_in_pair
        BLOCKS_PER_ROW.times do |block|
          offset = row * NATIVE_ROW_BYTES + block * BLOCK_BYTES
          d = read_u16(source.to_unsafe + offset)
          dmin = read_u16(source.to_unsafe + offset + 2)
          unless nonnegative_finite_half?(d) && d <= MAX_D_BITS
            raise ArgumentError.new("Unrepresentable Dory2 Q4 column d half header")
          end
          unless nonnegative_finite_half?(dmin)
            raise ArgumentError.new("Invalid Dory2 Q4 column d_min half header")
          end
          biased = dmin.to_i32 - d.to_i32 + BIASED_BASE
          unless biased >= 0 && biased <= MAX_BIASED_BITS
            raise ArgumentError.new("Unrepresentable Dory2 Q4 column biased half header")
          end
        end
      end
    end
  end

  private def nonnegative_finite_half?(bits : UInt16) : Bool
    return false unless (bits & 0x8000_u16) == 0
    exponent = (bits >> 10) & 0x1f_u16
    exponent != 0x1f_u16
  end

  private def read_u16(pointer : Pointer(UInt8)) : UInt16
    pointer.value.to_u16 | (pointer[1].to_u16 << 8)
  end
end
