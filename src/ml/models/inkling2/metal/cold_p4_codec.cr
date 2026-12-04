require "../../../core/float16_bits"

module ML::GGUF
  # Packed P4 representation for one cold Inkling 2 KV head. The 4-bit values
  # are the signed canonical prefixes of QBit's 8-bit Gaussian codes.
  module Inkling2ColdP4Codec
    extend self

    VALUES    = 128
    ROW_BYTES =  72
    ROW_WORDS = ROW_BYTES // sizeof(UInt32)

    # Midpoints at the boundaries between the eight P4 prefixes. These are
    # computed in Float32 from the adjacent full-code Lloyd-Max levels, just
    # as QwenQBitGaussianCodec's nearest-level search computes its boundaries.
    private P4_BOUNDARY_BITS = StaticArray[
      0x3e21e5fb_u32, 0x3ea408e6_u32, 0x3efbd58c_u32, 0x3f2e0b8a_u32,
      0x3f65bf80_u32, 0x3f96f2d0_u32, 0x3fda1771_u32,
    ]

    # ClickHouse QBit's exact Float32 conditional-mean centroid bits for p4.
    private P4_CENTROID_BITS = StaticArray[
      0x3da18fb8_u32, 0x3e747262_u32, 0x3ecf6cea_u32, 0x3f158a3a_u32,
      0x3f491a06_u32, 0x3f8408fb_u32, 0x3fb45dcf_u32, 0x4007469a_u32,
    ]

    # Encode contiguous FP16 heads into 72-byte rows. Each row begins with
    # little-endian Float32 mean and sigma, followed by 128 low-nibble-first
    # signed P4 codes.
    def encode(source : Pointer(UInt16), destination : Pointer(UInt32), head_rows : Int32) : Nil
      validate_head_rows!(head_rows)
      return if head_rows == 0

      destination_bytes = destination.as(UInt8*)
      head_rows.times do |head|
        source_offset = head.to_i64 * VALUES
        row_offset = head.to_i64 * ROW_BYTES
        values = uninitialized StaticArray(Float32, VALUES)
        sum = 0.0_f64

        VALUES.times do |channel|
          half = source[source_offset + channel]
          if (half & 0x7c00_u16) == 0x7c00_u16
            raise ArgumentError.new("QBit state values must be finite")
          end
          value = fp16_to_f32(half)
          values[channel] = value
          sum += value.to_f64
        end

        mean64 = sum / VALUES
        squared = 0.0_f64
        VALUES.times do |channel|
          delta = values[channel].to_f64 - mean64
          squared += delta * delta
        end
        mean = mean64.to_f32
        sigma = Math.sqrt(squared / VALUES).to_f32

        write_u32_le(destination_bytes + row_offset, 0, mean.unsafe_as(UInt32))
        write_u32_le(destination_bytes + row_offset, 4, sigma.unsafe_as(UInt32))
        (ROW_BYTES - 2 * sizeof(Float32)).times do |byte|
          destination_bytes[row_offset + 2 * sizeof(Float32) + byte] = 0_u8
        end

        VALUES.times do |channel|
          normalized = sigma == 0.0_f32 ? 0.0_f32 : (values[channel] - mean) / sigma
          code = quantize_prefix_code(normalized)
          packed_offset = row_offset + 2 * sizeof(Float32) + channel // 2
          shift = (channel % 2) * 4
          destination_bytes[packed_offset] |= code << shift
        end
      end
    end

    # Decode contiguous packed heads into the FP16 storage convention used by
    # this repository's reconstruction paths (truncate and flush half
    # subnormals via ML::Float16Bits).
    def decode(source : Pointer(UInt32), destination : Pointer(UInt16), head_rows : Int32) : Nil
      validate_head_rows!(head_rows)
      return if head_rows == 0

      source_bytes = source.as(UInt8*)
      head_rows.times do |head|
        row = source_bytes + head.to_i64 * ROW_BYTES
        destination_offset = head.to_i64 * VALUES
        VALUES.times do |channel|
          destination[destination_offset + channel] = ML::Float16Bits.truncate_f32(decode_channel(row, channel))
        end
      end
    end

    # Decode contiguous packed heads to FP32 without passing through the
    # attention cache's FP16 store convention.
    def decode_f32(source : Pointer(UInt32), destination : Pointer(Float32), head_rows : Int32) : Nil
      validate_head_rows!(head_rows)
      return if head_rows == 0

      source_bytes = source.as(UInt8*)
      head_rows.times do |head|
        row = source_bytes + head.to_i64 * ROW_BYTES
        destination_offset = head.to_i64 * VALUES
        mean = read_u32_le(row, 0).unsafe_as(Float32)
        sigma = read_u32_le(row, 4).unsafe_as(Float32)
        VALUES.times do |channel|
          destination[destination_offset + channel] = decode_channel(row, channel, mean, sigma)
        end
      end
    end

    # Scalar Float32 decode for CPU oracles and per-channel probes.
    def decode_channel(source : Pointer(UInt32), channel : Int32) : Float32
      unless channel >= 0 && channel < VALUES
        raise ArgumentError.new("Inkling 2 cold P4 channel out of range: #{channel}")
      end
      decode_channel(source.as(UInt8*), channel)
    end

    # Scalar decode rounded to the repository's FP16 cache-store convention.
    def decode_f16_bits(source : Pointer(UInt32), channel : Int32) : UInt16
      ML::Float16Bits.truncate_f32(decode_channel(source, channel))
    end

    # Exact IEEE binary16-to-binary32 conversion, including signed zero,
    # subnormals, infinities, and the canonical NaN returned by Dequant.
    def fp16_to_f32(half : UInt16) : Float32
      bits = half.to_u32
      sign = (bits & 0x8000_u32) << 16
      exponent = (bits >> 10) & 0x1f_u32
      mantissa = bits & 0x03ff_u32

      if exponent == 0
        return sign.unsafe_as(Float32) if mantissa == 0

        highest_bit = 31 - mantissa.leading_zeros_count
        float_exponent = (103 + highest_bit).to_u32
        float_mantissa = (mantissa - (1_u32 << highest_bit)) << (23 - highest_bit)
        (sign | (float_exponent << 23) | float_mantissa).unsafe_as(Float32)
      elsif exponent == 0x1f_u32
        return (sign | 0x7f80_0000_u32).unsafe_as(Float32) if mantissa == 0
        Float32::NAN
      else
        float_exponent = exponent + 112_u32
        (sign | (float_exponent << 23) | (mantissa << 13)).unsafe_as(Float32)
      end
    end

    private def decode_channel(source : Pointer(UInt8), channel : Int32) : Float32
      mean = read_u32_le(source, 0).unsafe_as(Float32)
      sigma = read_u32_le(source, 4).unsafe_as(Float32)
      decode_channel(source, channel, mean, sigma)
    end

    private def decode_channel(source : Pointer(UInt8), channel : Int32,
                               mean : Float32, sigma : Float32) : Float32
      packed = source[2 * sizeof(Float32) + channel // 2]
      code = ((packed >> ((channel % 2) * 4)) & 0x0f_u8).to_i32
      decode_code(code, mean, sigma)
    end

    def decode_code(code : Int32, mean : Float32, sigma : Float32) : Float32
      prefix = if code < 8
                 code
               else
                 15 - code
               end
      centroid = P4_CENTROID_BITS[prefix].unsafe_as(Float32)
      centroid = -centroid if code >= 8
      mean + sigma * centroid
    end

    private def quantize_prefix_code(value : Float32) : UInt8
      negative = value.sign_bit < 0
      magnitude = value.abs
      low = 0
      high = 7
      while low < high
        mid = (low + high) // 2
        boundary = P4_BOUNDARY_BITS[mid].unsafe_as(Float32)
        if magnitude <= boundary
          high = mid
        else
          low = mid + 1
        end
      end
      code = low.to_u8
      negative ? (0x0f_u8 - code) : code
    end

    private def validate_head_rows!(head_rows : Int32) : Nil
      raise ArgumentError.new("Inkling 2 cold P4 head row count must be non-negative") if head_rows < 0
    end

    private def read_u32_le(source : Pointer(UInt8), offset : Int32) : UInt32
      source[offset].to_u32 |
        (source[offset + 1].to_u32 << 8) |
        (source[offset + 2].to_u32 << 16) |
        (source[offset + 3].to_u32 << 24)
    end

    private def write_u32_le(destination : Pointer(UInt8), offset : Int32, value : UInt32) : Nil
      destination[offset] = (value & 0xff).to_u8
      destination[offset + 1] = ((value >> 8) & 0xff).to_u8
      destination[offset + 2] = ((value >> 16) & 0xff).to_u8
      destination[offset + 3] = ((value >> 24) & 0xff).to_u8
    end
  end
end
