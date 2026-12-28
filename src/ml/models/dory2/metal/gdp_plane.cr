# Lossless Q6_K GDP V layout with matrix-wide code and metadata slabs.
module ML::Dory2::Metal::GDPPlane
  extend self

  Q6_ROWS                = 9216
  Q6_BLOCK_BYTES         =  210
  Q6_BLOCKS_PER_ROW      =   12
  Q6_NATIVE_ROW_BYTES    = Q6_BLOCK_BYTES * Q6_BLOCKS_PER_ROW
  Q6_ROW_BYTES           = Q6_NATIVE_ROW_BYTES
  Q6_CODE_WAVE_BYTES     =  384
  Q6_CODES_ROW_BYTES     = 2304
  Q6_METADATA_ROW_BYTES  =  216
  Q6_METADATA_WAVE_BYTES =   36

  # The first slab contains all code rows. Each wave contains 32 adjacent
  # words each for a, b, and h. The second slab holds eight char4 scale
  # words and the two native half d values per wave.
  def pack_q6_k_matrix!(source : Bytes, rows : Int32, packed : Bytes) : Nil
    transfer!(source, rows, packed, false)
  end

  def unpack_q6_k_matrix!(packed : Bytes, rows : Int32, native : Bytes) : Nil
    transfer!(packed, rows, native, true)
  end

  private def transfer!(source : Bytes, rows : Int32, dest : Bytes, inverse : Bool) : Nil
    raise ArgumentError.new("Empty Dory2 GDP matrix") unless rows > 0
    bytes = rows.to_i64 * Q6_ROW_BYTES
    unless source.size.to_i64 == bytes && dest.size.to_i64 == bytes
      raise ArgumentError.new("Invalid Dory2 GDP Q6 plane source or destination size")
    end
    raise ArgumentError.new("Read-only GDP plane destination") if dest.read_only?
    src = source.to_unsafe.address
    dst = dest.to_unsafe.address
    if src <= dst ? dst - src < bytes.to_u64 : src - dst < bytes.to_u64
      raise ArgumentError.new("Overlapping GDP plane buffers")
    end

    rows.times do |row|
      base = row.to_i64 * Q6_ROW_BYTES
      6.times do |wave|
        codes = row.to_i64 * Q6_CODES_ROW_BYTES + wave * Q6_CODE_WAVE_BYTES
        metadata = rows.to_i64 * Q6_CODES_ROW_BYTES + row.to_i64 * Q6_METADATA_ROW_BYTES +
                   wave * Q6_METADATA_WAVE_BYTES
        32.times do |lane|
          native = base + (wave * 2 + (lane & 1)) * Q6_BLOCK_BYTES
          ip = lane // 16
          il = (lane // 2) & 7
          lo = 64 * ip + 4 * il
          hi = 128 + 32 * ip + 4 * il
          copy!(source, dest, native + lo, codes + 4 * lane, 4, inverse)
          copy!(source, dest, native + lo + 32, codes + 128 + 4 * lane, 4, inverse)
          copy!(source, dest, native + hi, codes + 256 + 4 * lane, 4, inverse)
        end
        8.times do |word|
          block = word // 4
          sub = word % 4
          native = base + (wave * 2 + block) * Q6_BLOCK_BYTES
          index = 8 * (sub // 2) + sub % 2
          4.times do |j|
            copy!(source, dest, native + 192 + index + 2 * j, metadata + 4 * word + j, 1, inverse)
          end
        end
        2.times do |block|
          native = base + (wave * 2 + block) * Q6_BLOCK_BYTES
          copy!(source, dest, native + 208, metadata + 32 + 2 * block, 2, inverse)
        end
      end
    end
  end

  private def copy!(source : Bytes, dest : Bytes, native : Int64, plane : Int64, count : Int32, inverse : Bool) : Nil
    if inverse
      dest[native, count].copy_from(source[plane, count])
    else
      dest[plane, count].copy_from(source[native, count])
    end
  end
end
