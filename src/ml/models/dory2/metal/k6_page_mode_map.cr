module ML::Dory2::Metal
  # Compact host-side audit copy of per-page modes. Four values fit in each byte.
  # The exact-size slice keeps retained payload accounting deterministic.
  class K6PageModeMap
    getter entry_count : Int32

    @packed : Slice(UInt8)

    private def initialize(@entry_count : Int32, @packed : Slice(UInt8))
    end

    def self.pack(modes : Array(UInt8)) : self
      raise ArgumentError.new("Dory2 page mode map is too large") if modes.size > 32_768

      packed = Slice(UInt8).new((modes.size + 3) // 4, 0_u8)
      modes.each_with_index do |mode, index|
        code = case mode
               when  4_u8 then 0_u8
               when  6_u8 then 1_u8
               when 16_u8 then 2_u8
               else
                 raise ArgumentError.new("Invalid Dory2 page mode #{mode}")
               end
        shift = (index % 4) * 2
        packed[index // 4] |= code << shift
      end

      new(modes.size.to_i32, packed)
    end

    def expand : Array(UInt8)
      modes = Array(UInt8).new(@entry_count)
      @entry_count.times do |index|
        code = (@packed[index // 4] >> ((index % 4) * 2)) & 0x03_u8
        mode = case code
               when 0_u8 then 4_u8
               when 1_u8 then 6_u8
               when 2_u8 then 16_u8
               else
                 raise "Invalid packed Dory2 page mode code #{code}"
               end
        modes << mode
      end
      modes
    end

    def retained_bytes : Int64
      @packed.size.to_i64
    end
  end
end
