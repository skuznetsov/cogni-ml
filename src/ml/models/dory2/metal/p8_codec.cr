require "../../qwen35/qbit/gaussian_codec"
require "../../inkling2/metal/cold_p4_codec"

module ML::Dory2::Metal::P8Codec
  extend self

  VALUES             = 128
  HEAD_BYTES         = 160
  ROW_BYTES          = 16 * HEAD_BYTES
  COMPACT_HEAD_BYTES = 144
  COMPACT_ROW_BYTES  = 16 * COMPACT_HEAD_BYTES

  # The compact head cannot represent more than four exceptions.
  class NeedsWide < Exception
  end

  private alias Gaussian = ML::GGUF::QwenQBitGaussianCodec
  private alias Half = ML::GGUF::Inkling2ColdP4Codec

  # A fresh copy keeps callers from mutating the Gaussian codec's cached LUT.
  def levels : Array(Float32)
    Array(Float32).new(256) { |code| Gaussian.reconstruct_raw_code(code.to_u8, 8) }
  end

  # Wide heads store eight sorted exceptions. Compact heads store four, using
  # each exception's code byte for the original half's low byte. Both spans
  # must be exact. Refinement uses spare exception slots for the largest
  # positive errors after FP16 rounding. The destination is unspecified on
  # overflow or NeedsWide.
  def pack!(source : Slice(UInt16), packed : Bytes, *, compact : Bool = false, refine : Bool = false) : Nil
    head_bytes = compact ? COMPACT_HEAD_BYTES : HEAD_BYTES
    unless source.size % VALUES == 0 && packed.size.to_i64 == (source.size // VALUES).to_i64 * head_bytes
      raise ArgumentError.new("Invalid Dory2 P8 source or destination size")
    end
    # Reject invalid input before changing any output.
    source.each do |half|
      raise ArgumentError.new("QBit state values must be finite") if (half & 0x7c00_u16) == 0x7c00_u16
    end

    lut = levels
    limit = lut.max_of(&.abs)
    (source.size // VALUES).times do |head|
      source_offset = head.to_i64 * VALUES
      output_offset = head.to_i64 * head_bytes
      values = uninitialized StaticArray(Float32, VALUES)
      sum = 0.0_f64
      VALUES.times do |channel|
        value = Half.fp16_to_f32(source[source_offset + channel])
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
      write_u32(packed, output_offset + 128, mean.unsafe_as(UInt32))
      write_u32(packed, output_offset + 132, sigma.unsafe_as(UInt32))
      if compact
        packed[output_offset + 136, 4].fill(255_u8)
        packed[output_offset + 140, 4].fill(0_u8)
      else
        packed[output_offset + 136, 8].fill(255_u8)
        packed[output_offset + 144, 16].fill(0_u8)
      end

      tail_count = 0
      VALUES.times do |channel|
        normalized = sigma == 0.0_f32 ? 0.0_f32 : (values[channel] - mean) / sigma
        code = Gaussian.quantize_raw_code(normalized)
        packed[output_offset + channel] = code
        if sigma == 0.0_f32 || normalized.abs <= limit
          reconstructed = mean + sigma * lut[code]
          # 65520 is the round-to-nearest-even overflow boundary for FP16.
          if !reconstructed.finite? || reconstructed.abs >= 65520.0_f32
            raise ArgumentError.new("QBit reconstruction overflows FP16")
          end
          next
        end

        raise NeedsWide.new("Dory2 compact P8 has more than four outliers") if compact && tail_count == 4
        raise ArgumentError.new("Dory2 P8 has more than eight outliers") if tail_count == 8
        packed[output_offset + 136 + tail_count] = channel.to_u8
        tail_count += 1
      end

      if refine && tail_count < 4
        # Keep a bounded list in descending error order. Scanning channels in
        # order and inserting only on a strict increase resolves ties by index.
        capacity = 4 - tail_count
        errors = StaticArray(Float32, 4).new(0.0_f32)
        channels = StaticArray(Int32, 4).new(-1)
        next_tail = 0
        VALUES.times do |channel|
          if next_tail < tail_count && packed[output_offset + 136 + next_tail].to_i == channel
            next_tail += 1
            next
          end
          code = packed[output_offset + channel]
          reconstructed = mean + sigma * lut[code]
          rounded = Half.fp16_to_f32(round_f16(reconstructed))
          error = (values[channel] - rounded).abs
          capacity.times do |slot|
            next unless error > errors[slot]
            (capacity - 1).downto(slot + 1) do |j|
              errors[j] = errors[j - 1]
              channels[j] = channels[j - 1]
            end
            errors[slot] = error
            channels[slot] = channel
            break
          end
        end

        # Merge the selected channels into the existing sorted exception list.
        capacity.times do |slot|
          channel = channels[slot]
          next if channel < 0
          pos = tail_count
          while pos > 0 && packed[output_offset + 136 + pos - 1].to_i > channel
            packed[output_offset + 136 + pos] = packed[output_offset + 136 + pos - 1]
            pos -= 1
          end
          packed[output_offset + 136 + pos] = channel.to_u8
          tail_count += 1
        end
      end

      tail_count.times do |slot|
        channel = packed[output_offset + 136 + slot].to_i
        half = source[source_offset + channel]
        if compact
          packed[output_offset + channel] = (half & 0xff_u16).to_u8
          packed[output_offset + 140 + slot] = (half >> 8).to_u8
        else
          packed[output_offset + 144 + 2 * slot] = (half & 0xff_u16).to_u8
          packed[output_offset + 145 + 2 * slot] = (half >> 8).to_u8
        end
      end
    end
  end

  # IEEE binary16 round-to-nearest, ties-to-even, including signed zero and
  # subnormals. The same overflow boundary is checked before refinement.
  private def round_f16(value : Float32) : UInt16
    bits = value.unsafe_as(UInt32)
    sign = (bits >> 16) & 0x8000_u32
    exponent = ((bits >> 23) & 0xff_u32).to_i32
    mantissa = bits & 0x007f_ffff_u32
    raise ArgumentError.new("Nonfinite QBit reconstruction") if exponent == 255
    return sign.to_u16 if exponent == 0

    unbiased = exponent - 127
    if unbiased > 15
      raise ArgumentError.new("QBit reconstruction overflows FP16")
    elsif unbiased >= -14
      rounded = mantissa + 0xfff_u32 + ((mantissa >> 13) & 1_u32)
      magnitude = ((exponent - 112).to_u32 << 10) + (rounded >> 13)
      raise ArgumentError.new("QBit reconstruction overflows FP16") if magnitude >= 0x7c00_u32
      (sign | magnitude).to_u16
    elsif unbiased < -25
      sign.to_u16
    else
      significand = 0x0080_0000_u32 | mantissa
      shift = -unbiased - 1
      rounded = (significand + ((1_u32 << (shift - 1)) - 1_u32) +
                 ((significand >> shift) & 1_u32)) >> shift
      (sign | rounded).to_u16
    end
  end

  private def write_u32(bytes : Bytes, offset : Int64, value : UInt32) : Nil
    4.times { |i| bytes[offset + i] = ((value >> (8 * i)) & 0xff_u32).to_u8 }
  end
end
