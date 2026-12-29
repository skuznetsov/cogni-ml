require "./g32_split"

# Compact six-wave FFN-up rows without reconstructing a SIMD ID table.
# Hot rows (at least 80 linear groups) use a four-bit linear lag for the
# first five waves and direct IDs in the final wave. Cold rows use rank cuts.
module Dory2Reference::G32::SixLag
  SOURCE_ROW        = Dory2Reference::G32::Split::SOURCE_ROW
  ROW_BYTES         = 1784
  HEADER_BYTES      =   48
  RECORD_OFFSET     =   48
  CONTROL_OFFSET    =  240
  CODES_OFFSET      =  248
  HOT_PREFIX_GROUPS =   80

  def self.pack!(source : Bytes, target : Bytes) : Nil
    check_buffers!(source, target, SOURCE_ROW, "six lag")
    split = Bytes.new(Dory2Reference::G32::Split::ROW_BYTES)
    (source.size // SOURCE_ROW).times do |row|
      Dory2Reference::G32::Split.pack!(source[row * SOURCE_ROW, SOURCE_ROW], split)
      pack_split_row!(split, target[row * ROW_BYTES, ROW_BYTES])
    end
    nil
  end

  # Decode one native group ID from a Six Lag row. Used by host diagnostics
  # and by CPU round-trip tests; it mirrors the Metal row decoder.
  def self.group_id(row : Bytes, stream : Int32) : Int32
    raise ArgumentError.new("Invalid G32 Six Lag row size") unless row.size == ROW_BYTES
    raise ArgumentError.new("G32 Six Lag group index out of range") unless stream.in?(0..95)

    word = row[RECORD_OFFSET + 2 * stream].to_i | (row[RECORD_OFFSET + 2 * stream + 1].to_i << 8)
    low_id = word >> 12
    if hot_row?(row)
      count = row[246].to_i
      raise ArgumentError.new("Invalid G32 Six Lag hot count") unless count.in?(80..96)
      if stream < HOT_PREFIX_GROUPS
        lag = low_id
        if count == 80 && lag == 0 && stream + 16 > (row[247].to_i & 0x7f)
          lag = 16
        end
        stream + lag
      else
        bits = 0_u64
        8.times { |byte| bits |= row[CONTROL_OFFSET + byte].to_u64 << (8 * byte) }
        high = ((bits >> (3 * (stream - HOT_PREFIX_GROUPS))) & 7).to_i
        (high << 4) | low_id
      end
    else
      count = row[245].to_i
      raise ArgumentError.new("Invalid G32 Six Lag cold count") unless count.in?(0...80)
      linear = stream < count
      rank = linear ? stream : stream - count
      high = 0
      5.times do |bucket|
        cut = row[CONTROL_OFFSET + bucket].to_i
        threshold = linear ? cut : 16 * (bucket + 1) - cut
        high += 1 if rank >= threshold
      end
      (high << 4) | low_id
    end
  end

  def self.descriptor(row : Bytes, stream : Int32) : Int32
    raise ArgumentError.new("Invalid G32 Six Lag row size") unless row.size == ROW_BYTES
    raise ArgumentError.new("G32 Six Lag group index out of range") unless stream.in?(0..95)
    row[RECORD_OFFSET + 2 * stream].to_i | ((row[RECORD_OFFSET + 2 * stream + 1].to_i & 15) << 8)
  end

  def self.linear_count(row : Bytes) : Int32
    raise ArgumentError.new("Invalid G32 Six Lag row size") unless row.size == ROW_BYTES
    hot_row?(row) ? row[246].to_i : row[245].to_i
  end

  private def self.hot_row?(row : Bytes) : Bool
    (row[247] & 0x80) != 0
  end

  private def self.pack_split_row!(split : Bytes, output : Bytes) : Nil
    output[0, HEADER_BYTES].copy_from(split[0, HEADER_BYTES])
    linear_count = (split[145].to_i >> 4) | (split[147].to_i & 0xf0)
    hot = linear_count >= HOT_PREFIX_GROUPS
    linear_by_bucket = StaticArray(Int32, 6).new(0)
    tail_high = 0_u64

    96.times do |stream|
      id = split[48 + stream].to_i
      descriptor = split[144 + 2 * stream].to_i |
                   ((split[145 + 2 * stream].to_i & 15) << 8)
      upper = if hot && stream < HOT_PREFIX_GROUPS
                lag = id - stream
                unless lag.in?(0..15) || (linear_count == 80 && lag == 16)
                  raise ArgumentError.new("G32 Six Lag prefix bound violated")
                end
                lag & 15
              else
                id & 15
              end
      word = descriptor | (upper << 12)
      output[RECORD_OFFSET + 2 * stream] = (word & 255).to_u8
      output[RECORD_OFFSET + 2 * stream + 1] = (word >> 8).to_u8

      if hot && stream >= HOT_PREFIX_GROUPS
        tail_high |= (id.to_u64 >> 4) << (3 * (stream - HOT_PREFIX_GROUPS))
      elsif !hot && stream < linear_count
        linear_by_bucket[id >> 4] += 1
      end
    end

    output[CONTROL_OFFSET, 8].fill(0_u8)
    if hot
      6.times { |byte| output[CONTROL_OFFSET + byte] = ((tail_high >> (8 * byte)) & 255).to_u8 }
      output[246] = linear_count.to_u8
      max_gaussian_id = linear_count == 96 ? 0 : split[48 + 95].to_i
      output[247] = (0x80 | max_gaussian_id).to_u8
    else
      cumulative = 0
      5.times do |bucket|
        cumulative += linear_by_bucket[bucket]
        output[CONTROL_OFFSET + bucket] = cumulative.to_u8
      end
      output[245] = linear_count.to_u8
    end
    output[CODES_OFFSET, 1536].copy_from(split[336, 1536])
    nil
  end

  private def self.check_buffers!(source : Bytes, target : Bytes, source_row : Int32, layout : String) : Nil
    unless source.size > 0 && source.size % source_row == 0 &&
           target.size == (source.size // source_row).to_i64 * ROW_BYTES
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
