module Dory2Reference::G32
  # Check both whole slices before either layout writes its first row.
  def self.check_pack_buffers!(source : Bytes, target : Bytes, row_bytes : Int32, layout : String, prefix_bytes : Int32 = 0) : Nil
    unless source.size > 0 && source.size % Split::SOURCE_ROW == 0 &&
           prefix_bytes >= 0 && target.size == prefix_bytes + (source.size // Split::SOURCE_ROW).to_i64 * row_bytes
      raise ArgumentError.new("Invalid G32 #{layout} buffer sizes")
    end
    raise ArgumentError.new("Read-only G32 #{layout} target") if target.read_only?
    src_address = source.to_unsafe.address
    dst_address = target.to_unsafe.address
    overlap = if src_address <= dst_address
                dst_address - src_address < source.size.to_u64
              else
                src_address - dst_address < target.size.to_u64
              end
    raise ArgumentError.new("Overlapping G32 #{layout} buffers") if overlap
  end
end

# Losslessly rearrange validated G32 rows into uniform linear and Gaussian
# streams. The caller validates the source headers before invoking pack!.
module Dory2Reference::G32::Split
  SOURCE_ROW = 1728
  ROW_BYTES  = 1872

  # Read the two six-bit values from the native Q4_K scale table.
  @[AlwaysInline]
  private def self.scale_min(block : UInt8*, group : Int32) : Tuple(Int32, Int32)
    if group < 4
      {(block[4 + group] & 63).to_i32, (block[8 + group] & 63).to_i32}
    else
      k = group - 4
      low = block[12 + k].to_i32
      {((block[4 + k].to_i32 >> 6) << 4) | (low & 15),
       ((block[8 + k].to_i32 >> 6) << 4) | (low >> 4)}
    end
  end

  # Source and destination must be disjoint. The output starts with the
  # twelve original half-scale pairs, followed by IDs, descriptors and
  # packed group nibbles in stable stream order.
  def self.pack!(source : Bytes, target : Bytes) : Nil
    Dory2Reference::G32.check_pack_buffers!(source, target, ROW_BYTES, "split")

    (source.size // SOURCE_ROW).times do |row_index|
      row = source.to_unsafe + row_index * SOURCE_ROW
      output = target.to_unsafe + row_index * ROW_BYTES

      # Count the linear groups so both streams can be written in source
      # order without a temporary row or a per-group allocation.
      linear_count = 96
      12.times do |block_index|
        block = row + block_index * 144
        next if (block[1] & 0x80) == 0
        8.times do |group|
          sc, _ = scale_min(block, group)
          linear_count -= 1 if sc < 8
        end
      end

      linear = 0
      gaussian = linear_count
      12.times do |block_index|
        block = row + block_index * 144
        (output + block_index * 4).copy_from(block, 4)
        tagged = (block[1] & 0x80) != 0
        8.times do |group|
          sc, mn = scale_min(block, group)
          if tagged && sc < 8
            index = gaussian
            gaussian += 1
          else
            index = linear
            linear += 1
          end
          output[48 + index] = (block_index * 8 + group).to_u8
          descriptor = sc | (mn << 6)
          output[144 + index * 2] = (descriptor & 255).to_u8
          output[145 + index * 2] = (descriptor >> 8).to_u8

          # Adjacent native groups share a byte as low and high nibbles.
          # Each split group instead pairs values j and j+16.
          native = block + 16 + (group // 2) * 32
          shift = (group & 1) * 4
          packed = output + 336 + index * 16
          16.times do |j|
            lo = (native[j] >> shift) & 15
            hi = (native[j + 16] >> shift) & 15
            packed[j] = lo | (hi << 4)
          end
        end
      end
      output[145] = output[145] | ((linear_count & 15) << 4).to_u8
      output[147] = output[147] | ((linear_count >> 4) << 4).to_u8
    end
    nil
  end
end
