require "./g32_split"

# Six uses a direct lag for the first five waves when at most 15 groups
# are Gaussian. Other rows use the five rank cuts of Transition.
module Dory2Reference::G32::SixMask
  SOURCE_ROW = Dory2Reference::G32::Split::SOURCE_ROW
  ROW_BYTES  = 1792

  def self.pack!(source : Bytes, target : Bytes) : Nil
    Dory2Reference::G32.check_pack_buffers!(source, target, ROW_BYTES, "six mask")
    split = Bytes.new(Dory2Reference::G32::Split::ROW_BYTES)
    linear_by_bucket = StaticArray(Int32, 6).new(0)

    (source.size // SOURCE_ROW).times do |row|
      Dory2Reference::G32::Split.pack!(source[row * SOURCE_ROW, SOURCE_ROW], split)
      output = target[row * ROW_BYTES, ROW_BYTES]
      linear_count = (split[145].to_i >> 4) | (split[147].to_i & 0xf0)
      hot = linear_count >= 81
      output[0, 48].copy_from(split[0, 48])
      linear_by_bucket.fill(0)

      96.times do |stream|
        id = split[48 + stream].to_i
        descriptor = split[144 + 2 * stream].to_i |
                     ((split[145 + 2 * stream].to_i & 15) << 8)
        slot = stream & 15
        wave = stream >> 4
        upper = if hot && wave < 5
                  # The first 80 stream entries are linear; every preceding
                  # Gaussian contributes one to the native ID's lag.
                  id - stream
                else
                  id & 15
                end
        if hot && wave == 5
          output[48 + slot] = (((96 - linear_count) << 3) | (id >> 4)).to_u8
        elsif !hot && stream < linear_count
          linear_by_bucket[id >> 4] += 1
        end
        word = descriptor | (upper << 12)
        record = 64 + 12 * slot + 2 * wave
        output[record] = (word & 255).to_u8
        output[record + 1] = (word >> 8).to_u8
      end

      unless hot
        output[48, 16].fill(0_u8)
        output[48] = (0x80 | linear_count).to_u8
        cumulative = 0
        5.times do |bucket|
          cumulative += linear_by_bucket[bucket]
          output[49 + bucket] = cumulative.to_u8
        end
      end
      output[256, 1536].copy_from(split[336, 1536])
    end
    nil
  end
end
