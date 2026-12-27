require "./g32_dense"

# Dense rows followed by a little-endian UInt32 sidecar per row. The sidecar
# stores the untagged low-code exception in bit 0 and cumulative Gaussian
# counts for native groups 0..31, 0..63 and 0..95 in bytes 1, 2 and 3.
module Dory2Reference::G32::Prime
  STORAGE_PER_ROW = Dense::ROW_BYTES + 4

  # The native scale table stores six-bit codes. Only bits 3..5 determine
  # whether a code is below eight.
  @[AlwaysInline]
  private def self.low_scale?(source : Bytes, base : Int32, group : Int32) : Bool
    if group < 4
      (source[base + 4 + group] & 0x38_u8) == 0
    else
      k = group - 4
      (source[base + 4 + k] & 0xc0_u8) == 0 && (source[base + 12 + k] & 8_u8) == 0
    end
  end

  # Source headers must have been validated by the caller, as for Dense.
  # Validate the full destination, including its sidecar, before Dense writes.
  def self.pack!(source : Bytes, target : Bytes) : Nil
    Dory2Reference::G32.check_pack_buffers!(source, target, STORAGE_PER_ROW, "prime")
    Dory2Reference::G32::Dense.pack!(source, target[0, source.size])

    (source.size // Dense::SOURCE_ROW).times do |row|
      counts = 0_u32
      metadata = 0_u32
      12.times do |block|
        base = row * Dense::SOURCE_ROW + block * 144
        tagged = (source[base + 1] & 0x80_u8) != 0
        8.times do |group|
          next unless low_scale?(source, base, group)
          if tagged
            counts += 1_u32
          else
            metadata |= 1_u32
          end
        end
        if block % 4 == 3
          metadata |= counts << (8 * (1 + block // 4))
        end
      end
      sidecar = source.size + row * 4
      4.times { |byte| target[sidecar + byte] = ((metadata >> (8 * byte)) & 255_u32).to_u8 }
    end
    nil
  end
end
