require "./g32_stripe"

# Diagnostic inputs for the projection runner only. The caller owns a fresh
# Stripe allocation in the profiling process. Never transform mapped weights.
module Dory2Reference::G32::SixProbeData
  MODES     = {"original", "identity", "tiled"}
  TILE_ROWS = 512

  def self.prepare!(data : Bytes, mode : String) : Nil
    stride = Stripe::ROW_BYTES
    unless MODES.includes?(mode) && data.size > 0 && data.size % stride == 0
      raise ArgumentError.new("Expected a Six probe mode and complete Stripe rows")
    end
    case mode
    when "identity"
      # Preserve the upper 14 bits of the control word, including the count.
      # IDs are split between six descriptor nibbles and six high triplets.
      highs = 0_u32
      6.times { |wave| highs |= wave.to_u32 << (wave * 3) }
      (data.size // stride).times do |row|
        16.times do |slot|
          record = row * stride + 48 + slot * 16
          6.times do |wave|
            i = record + wave * 2 + 1
            data[i] = (data[i] & 15) | (slot << 4).to_u8
          end
          tail = data[record + 12, 4]
          count = IO::ByteFormat::LittleEndian.decode(UInt32, tail) & ~0x3ffff_u32
          IO::ByteFormat::LittleEndian.encode(count | highs, tail)
        end
      end
    when "tiled"
      tile = TILE_ROWS * stride
      raise ArgumentError.new("Expected complete Six probe tiles") unless data.size % tile == 0
      (1...(data.size // tile)).each { |i| data[i * tile, tile].copy_from(data[0, tile]) }
    end
  end
end
