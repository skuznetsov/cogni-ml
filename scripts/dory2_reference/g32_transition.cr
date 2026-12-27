require "./g32_split"

# Compact Stripe metadata by storing five linear rank cuts instead of every
# group's upper ID bits. Linear and Gaussian streams each retain native-ID
# order, so the cuts recover the high-ID bucket for every stream position.
module Dory2Reference::G32::Transition
  SOURCE_ROW = Dory2Reference::G32::Split::SOURCE_ROW
  ROW_BYTES  = 1784

  HEADER_BYTES   =  48
  RECORD_BYTES   =  12
  CONTROL_OFFSET = 240
  CODES_OFFSET   = 248

  def self.pack!(source : Bytes, target : Bytes) : Nil
    Dory2Reference::G32.check_pack_buffers!(source, target, ROW_BYTES, "transition")
    split = Bytes.new(Dory2Reference::G32::Split::ROW_BYTES)

    (source.size // SOURCE_ROW).times do |row_index|
      row = source[row_index * SOURCE_ROW, SOURCE_ROW]
      Dory2Reference::G32::Split.pack!(row, split)
      output = target[row_index * ROW_BYTES, ROW_BYTES]
      output[0, HEADER_BYTES].copy_from(split[0, HEADER_BYTES])

      linear_count = (split[145].to_i >> 4) | (split[147].to_i & 0xf0)
      linear_by_bucket = StaticArray(Int32, 6).new(0)
      96.times do |stream_index|
        id = split[48 + stream_index].to_i
        descriptor = split[144 + 2 * stream_index].to_i |
                     ((split[145 + 2 * stream_index].to_i & 15) << 8)
        word = descriptor | ((id & 15) << 12)
        slot = stream_index & 15
        wave = stream_index >> 4
        record = HEADER_BYTES + RECORD_BYTES * slot + 2 * wave
        output[record] = (word & 255).to_u8
        output[record + 1] = ((word >> 8) & 255).to_u8
        linear_by_bucket[id >> 4] += 1 if stream_index < linear_count
      end

      output[CONTROL_OFFSET + 6, 2].fill(0_u8)
      cumulative = 0
      5.times do |bucket|
        cumulative += linear_by_bucket[bucket]
        output[CONTROL_OFFSET + bucket] = cumulative.to_u8
      end
      output[CONTROL_OFFSET + 5] = linear_count.to_u8
      output[CODES_OFFSET, 1536].copy_from(split[336, 1536])
    end
    nil
  end

  # Return the original native group ID at one linear/Gaussian stream index.
  # This small CPU decoder also gives callers a checked path for diagnostics.
  def self.group_id(row : Bytes, stream_index : Int32) : Int32
    raise ArgumentError.new("Invalid G32 transition row size") unless row.size == ROW_BYTES
    raise ArgumentError.new("G32 transition group index out of range") unless stream_index.in?(0..95)

    linear_count = row[CONTROL_OFFSET + 5].to_i32
    raise ArgumentError.new("Invalid G32 transition linear count") unless linear_count.in?(0..96)
    linear = stream_index < linear_count
    rank = linear ? stream_index : stream_index - linear_count
    high_id = 0
    5.times do |boundary|
      cut = row[CONTROL_OFFSET + boundary].to_i32
      threshold = linear ? cut : (16 * (boundary + 1) - cut)
      high_id += 1 if rank >= threshold
    end

    slot = stream_index & 15
    wave = stream_index >> 4
    record = HEADER_BYTES + RECORD_BYTES * slot + 2 * wave
    word = row[record].to_i | (row[record + 1].to_i << 8)
    (high_id << 4) | (word >> 12)
  end
end
