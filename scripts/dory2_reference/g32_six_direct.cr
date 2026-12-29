require "./g32_split"

# Six stores each stream group's descriptor and native ID in direct form.
# Every 16-byte slot record covers six waves and carries the linear count.
module Dory2Reference::G32::SixDirect
  SOURCE_ROW    = Dory2Reference::G32::Split::SOURCE_ROW
  ROW_BYTES     = 1840
  HEADER_BYTES  =   48
  RECORD_OFFSET =   48
  CODES_OFFSET  =  304

  def self.pack!(source : Bytes, target : Bytes) : Nil
    Dory2Reference::G32.check_pack_buffers!(source, target, ROW_BYTES, "six direct")
    split = Bytes.new(Dory2Reference::G32::Split::ROW_BYTES)

    (source.size // SOURCE_ROW).times do |row|
      source_row = source[row * SOURCE_ROW, SOURCE_ROW]
      Dory2Reference::G32::Split.pack!(source_row, split)
      pack_split_row!(split, target[row * ROW_BYTES, ROW_BYTES])
    end
    nil
  end

  def self.group_id(row : Bytes, stream : Int32) : Int32
    entry(row, stream).>> 12 & 0x7f
  end

  def self.descriptor(row : Bytes, stream : Int32) : Int32
    entry(row, stream) & 0xfff
  end

  def self.linear_count(row : Bytes) : Int32
    validate_row!(row)
    row[RECORD_OFFSET + 15].to_i & 0x7f
  end

  private def self.entry(row : Bytes, stream : Int32) : Int32
    validate_row!(row)
    raise ArgumentError.new("G32 Six Direct group index out of range") unless stream.in?(0..95)
    slot_offset = RECORD_OFFSET + 16 * (stream & 15)
    bit = 20 * (stream >> 4)
    byte = bit >> 3
    shift = bit & 7
    packed = 0_u32
    4.times do |index|
      packed |= row[slot_offset + byte + index].to_u32 << (8 * index)
    end
    ((packed >> shift) & 0xfffff_u32).to_i32
  end

  private def self.pack_split_row!(split : Bytes, output : Bytes) : Nil
    output[0, HEADER_BYTES].copy_from(split[0, HEADER_BYTES])
    linear_count = (split[145].to_i >> 4) | (split[147].to_i & 0xf0)
    records = StaticArray(UInt128, 16).new(0_u128)

    96.times do |stream|
      slot = stream & 15
      wave = stream >> 4
      id = split[48 + stream].to_u128
      descriptor = split[144 + 2 * stream].to_u128 |
                   ((split[145 + 2 * stream].to_u128 & 15_u128) << 8)
      entry = descriptor | (id << 12)
      records[slot] |= entry << (20 * wave)
    end

    16.times do |slot|
      record = records[slot] | (linear_count.to_u128 << 120)
      offset = RECORD_OFFSET + 16 * slot
      16.times do |byte|
        output[offset + byte] = ((record >> (8 * byte)) & 255_u128).to_u8
      end
    end
    output[CODES_OFFSET, 1536].copy_from(split[336, 1536])
    nil
  end

  private def self.validate_row!(row : Bytes) : Nil
    raise ArgumentError.new("Invalid G32 Six Direct row size") unless row.size == ROW_BYTES
  end
end
