require "./g32_split"

# Native-ID descriptor order with the original split payload order.
# Three 12-bit descriptors share a 32-bit word and a packed top nibble.
module Dory2Reference::G32::Dense
  SOURCE_ROW = Dory2Reference::G32::Split::SOURCE_ROW
  ROW_BYTES  = SOURCE_ROW

  def self.pack!(source : Bytes, target : Bytes) : Nil
    Dory2Reference::G32.check_pack_buffers!(source, target, ROW_BYTES, "dense")
    split = Bytes.new(Dory2Reference::G32::Split::ROW_BYTES)
    descriptors = StaticArray(UInt16, 96).new(0_u16)
    (source.size // SOURCE_ROW).times do |row|
      Dory2Reference::G32::Split.pack!(source[row * SOURCE_ROW, SOURCE_ROW], split)
      output = target[row * ROW_BYTES, ROW_BYTES]
      output[0, 48].copy_from(split[0, 48])

      # Split's first two descriptor high nibbles contain the stream count.
      # Strip them before restoring native group order.
      96.times do |index|
        id = split[48 + index].to_i
        descriptors[id] = split[144 + 2 * index].to_u16 |
                          ((split[145 + 2 * index].to_u16 & 15_u16) << 8)
      end

      32.times do |lane|
        d0 = descriptors[lane].to_u32
        d1 = descriptors[lane + 32].to_u32
        d2 = descriptors[lane + 64].to_u32
        word = d0 | (d1 << 12) | ((d2 & 255_u32) << 24)
        4.times { |byte| output[48 + 4 * lane + byte] = ((word >> (8 * byte)) & 255_u32).to_u8 }
        nibble = ((d2 >> 8) & 15_u32).to_u8
        if lane.even?
          output[176 + lane // 2] = nibble
        else
          output[176 + lane // 2] |= nibble << 4
        end
      end
      output[192, 1536].copy_from(split[336, 1536])
    end
    nil
  end
end
