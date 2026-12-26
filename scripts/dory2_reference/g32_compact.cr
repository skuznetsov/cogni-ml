require "./g32_split"

# Compact the validated native G32 rows into the mask-based offline layout.
# The split row is reused as bounded scratch, independent of matrix size.
module Dory2Reference::G32::Compact
  SOURCE_ROW = Dory2Reference::G32::Split::SOURCE_ROW
  ROW_BYTES  = 1744

  def self.pack!(source : Bytes, target : Bytes) : Nil
    Dory2Reference::G32.check_pack_buffers!(source, target, ROW_BYTES, "compact")
    split = Bytes.new(Dory2Reference::G32::Split::ROW_BYTES)
    (source.size // SOURCE_ROW).times do |row|
      Dory2Reference::G32::Split.pack!(source[row * SOURCE_ROW, SOURCE_ROW], split)
      output = target[row * ROW_BYTES, ROW_BYTES]
      output[0, 48].copy_from(split[0, 48])
      output[48, 16].fill(0_u8)
      linear_count = (split[145] >> 4) | (split[147] & 0xf0_u8)
      output[60] = linear_count

      # The split IDs are stable within each class. A bit per native group
      # preserves the permutation without storing the IDs themselves.
      (linear_count.to_i...96).each do |index|
        id = split[48 + index].to_i
        output[48 + id // 8] |= (1 << (id % 8)).to_u8
      end

      # Two 12-bit descriptors occupy three little-endian bytes. Discard
      # the split layout's count nibbles, which have moved to byte 60.
      48.times do |pair|
        src = 144 + pair * 4
        dst = 64 + pair * 3
        output[dst] = split[src]
        output[dst + 1] = (split[src + 1] & 15_u8) | ((split[src + 2] & 15_u8) << 4)
        output[dst + 2] = (split[src + 2] >> 4) | ((split[src + 3] & 15_u8) << 4)
      end
      output[208, 1536].copy_from(split[336, 1536])
    end
    nil
  end
end
