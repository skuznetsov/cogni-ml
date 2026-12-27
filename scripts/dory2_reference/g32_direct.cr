require "./g32_split"

# Losslessly repack validated G32 rows. The 96 descriptors retain their low
# 12 bits. Their high nibbles and the following 16 bytes encode the group IDs.
module Dory2Reference::G32::Direct
  SOURCE_ROW = Dory2Reference::G32::Split::SOURCE_ROW
  ROW_BYTES  = 1792

  def self.pack!(source : Bytes, target : Bytes) : Nil
    Dory2Reference::G32.check_pack_buffers!(source, target, ROW_BYTES, "direct")
    split = Bytes.new(Dory2Reference::G32::Split::ROW_BYTES)
    (source.size // SOURCE_ROW).times do |row|
      Dory2Reference::G32::Split.pack!(source[row * SOURCE_ROW, SOURCE_ROW], split)
      output = target[row * ROW_BYTES, ROW_BYTES]
      count = ((split[145] >> 4) | (split[147] & 0xf0_u8)).to_i
      ids = split[48, 96]
      output[0, 48].copy_from(split[0, 48])
      output[48, 192].copy_from(split[144, 192])
      output[256, 1536].copy_from(split[336, 1536])

      # In the sorted linear stream, ID minus position never decreases.
      # At count 80 the last offset can be 16, which needs the other layout.
      if count >= 80 && ids[79] - 79 <= 15
        80.times do |i|
          byte = 49 + 2 * i
          output[byte] = (output[byte] & 15_u8) | ((ids[i].to_i - i) << 4).to_u8
        end
        output[209] |= ((count & 15) << 4).to_u8
        output[211] |= (count & 0xf0).to_u8
        output[240, 16].copy_from(ids[80, 16])
        output[255] |= 0x80_u8
      else
        # Store the low ID nibbles and the linear ranks at the five
        # 16-group boundaries. Gaussian ranks follow by subtraction.
        96.times do |i|
          byte = 49 + 2 * i
          output[byte] = (output[byte] & 15_u8) | ((ids[i] & 15_u8) << 4)
        end
        rank = 0
        5.times do |i|
          while rank < count && ids[rank] < 16 * (i + 1)
            rank += 1
          end
          output[240 + i] = rank.to_u8
        end
        output[245] = count.to_u8
        output[246, 10].fill(0_u8)
      end
    end
    nil
  end
end
