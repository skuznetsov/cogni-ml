module ML::Dory2::Metal::GDPSlim
  extend self

  Q6_BLOCK_BYTES           = 210
  Q6_BLOCKS_PER_ROW        =  12
  Q6_NATIVE_ROW_BYTES      = Q6_BLOCK_BYTES * Q6_BLOCKS_PER_ROW
  Q6_CODE_BYTES_PER_BLOCK  = 192
  Q6_SCALE_BYTES_PER_BLOCK =  16
  Q6_D_OFFSET              = 208
  Q6_CODES_BYTES_PER_ROW   = Q6_CODE_BYTES_PER_BLOCK * Q6_BLOCKS_PER_ROW
  Q6_PACKED_SCALES_PER_ROW = 15 * Q6_BLOCKS_PER_ROW
  Q6_D_VALUES_OFFSET       = Q6_CODES_BYTES_PER_ROW + Q6_PACKED_SCALES_PER_ROW
  Q6_SCALE_INDEX_OFFSET    = Q6_D_VALUES_OFFSET + 2 * Q6_BLOCKS_PER_ROW
  Q6_ROW_BYTES             = Q6_SCALE_INDEX_OFFSET + Q6_BLOCKS_PER_ROW // 2

  # The lossless row removes one exact -128 scale from each Q6_K block and
  # stores its four-bit position after the row's code, scale, and d planes.
  # Keeping the planes separate preserves two-byte alignment for packed Q6
  # loads even though each compressed scale record is 15 bytes.
  class NeedsWide < Exception
  end

  # Pack row-major Q6_K weights whose input dimension is 3072. Every block
  # must contain at least one -128 scale. Validation completes before the
  # destination is changed, so NeedsWide leaves the original usable.
  def pack_q6_k_matrix!(source : Bytes, rows : Int32, packed : Bytes) : Nil
    raise ArgumentError.new("Empty Dory2 GDP matrix") unless rows > 0
    source_bytes = rows.to_i64 * Q6_NATIVE_ROW_BYTES
    packed_bytes = rows.to_i64 * Q6_ROW_BYTES
    unless source.size.to_i64 == source_bytes && packed.size.to_i64 == packed_bytes
      raise ArgumentError.new("Invalid Dory2 GDP Q6 slim source or destination size")
    end

    raise ArgumentError.new("Read-only slim GDP destination") if packed.read_only?
    src = source.to_unsafe.address
    dst = packed.to_unsafe.address
    if src <= dst ? dst - src < source_bytes.to_u64 : src - dst < packed_bytes.to_u64
      raise ArgumentError.new("Overlapping slim GDP buffers")
    end

    block_indices = Array(UInt8).new((rows.to_i64 * Q6_BLOCKS_PER_ROW).to_i, 0_u8)
    rows.times do |row|
      source_row = row.to_i64 * Q6_NATIVE_ROW_BYTES
      Q6_BLOCKS_PER_ROW.times do |block|
        source_block = source_row + block * Q6_BLOCK_BYTES
        scale = 0
        sentinel = -1
        while scale < Q6_SCALE_BYTES_PER_BLOCK
          if source[source_block + Q6_CODE_BYTES_PER_BLOCK + scale] == 0x80_u8
            sentinel = scale
            break
          end
          scale += 1
        end
        if sentinel < 0
          raise NeedsWide.new("Dory2 GDP Q6 block has no exact -128 scale")
        end
        block_indices[row * Q6_BLOCKS_PER_ROW + block] = sentinel.to_u8
      end
    end

    rows.times do |row|
      source_row = row.to_i64 * Q6_NATIVE_ROW_BYTES
      packed_row = row.to_i64 * Q6_ROW_BYTES
      packed[packed_row + Q6_SCALE_INDEX_OFFSET, Q6_BLOCKS_PER_ROW // 2].fill(0_u8)

      Q6_BLOCKS_PER_ROW.times do |block|
        source_block = source_row + block * Q6_BLOCK_BYTES
        block_index = block_indices[row * Q6_BLOCKS_PER_ROW + block].to_i
        code_offset = packed_row + block * Q6_CODE_BYTES_PER_BLOCK
        packed[code_offset, Q6_CODE_BYTES_PER_BLOCK].copy_from(
          source[source_block, Q6_CODE_BYTES_PER_BLOCK])

        scale_offset = packed_row + Q6_CODES_BYTES_PER_ROW + block * (Q6_SCALE_BYTES_PER_BLOCK - 1)
        out_scale = 0
        Q6_SCALE_BYTES_PER_BLOCK.times do |scale|
          next if scale == block_index
          packed[scale_offset + out_scale] = source[source_block + Q6_CODE_BYTES_PER_BLOCK + scale]
          out_scale += 1
        end

        d_offset = packed_row + Q6_D_VALUES_OFFSET + block * 2
        packed[d_offset, 2].copy_from(source[source_block + Q6_D_OFFSET, 2])

        index_offset = packed_row + Q6_SCALE_INDEX_OFFSET + block // 2
        if block.even?
          packed[index_offset] = block_index.to_u8
        else
          packed[index_offset] |= (block_index.to_u8 << 4)
        end
      end
    end
  end
end
