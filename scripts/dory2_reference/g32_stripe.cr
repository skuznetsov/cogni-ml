require "./g32_split"

# Losslessly rearrange validated native G32 rows for direct striped access.
# Each 16-byte record holds six descriptors and their IDs, one per wave.
module Dory2Reference::G32::Stripe
  SOURCE_ROW = Dory2Reference::G32::Split::SOURCE_ROW
  ROW_BYTES  = 1840

  def self.pack!(source : Bytes, target : Bytes) : Nil
    Dory2Reference::G32.check_pack_buffers!(source, target, ROW_BYTES, "stripe")
    split = Bytes.new(Dory2Reference::G32::Split::ROW_BYTES)
    high_ids = StaticArray(UInt32, 16).new(0_u32)

    (source.size // SOURCE_ROW).times do |row|
      Dory2Reference::G32::Split.pack!(source[row * SOURCE_ROW, SOURCE_ROW], split)
      output = target[row * ROW_BYTES, ROW_BYTES]
      linear_count = (split[145] >> 4).to_u32 | (split[147].to_u32 & 0xf0_u32)
      output[0, 48].copy_from(split[0, 48])
      high_ids.fill(linear_count << 18)

      96.times do |stream|
        slot = stream % 16
        wave = stream // 16
        id = split[48 + stream].to_u32
        descriptor = split[144 + 2 * stream].to_u32 |
                     ((split[145 + 2 * stream].to_u32 & 15_u32) << 8)
        word = descriptor | ((id & 15_u32) << 12)
        record = 48 + 16 * slot + 2 * wave
        output[record] = (word & 255_u32).to_u8
        output[record + 1] = (word >> 8).to_u8
        high_ids[slot] |= (id >> 4) << (3 * wave)
      end

      16.times do |slot|
        bits = high_ids[slot]
        4.times do |byte|
          output[48 + 16 * slot + 12 + byte] = ((bits >> (8 * byte)) & 255_u32).to_u8
        end
      end
      output[304, 1536].copy_from(split[336, 1536])
    end
    nil
  end
end
