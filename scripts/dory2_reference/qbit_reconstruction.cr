require "../../src/ml/models/qwen35/qbit/gaussian_codec"
require "../../src/ml/models/inkling2/metal/cold_p4_codec"

module Dory2Reference::QBitReconstruction
  extend self

  private alias Inkling = ML::GGUF::Inkling2ColdP4Codec
  HEAD_VALUES = ML::GGUF::Inkling2ColdP4Codec::VALUES
  private alias Gaussian = ML::GGUF::QwenQBitGaussianCodec

  record ReconstructionStats, packed_bytes : Int32, tail_exceptions : Int32

  # Each scored row comes after appending an input, so N next-token
  # predictions need N + 1 held-out tokens. The prompt stays nonempty.
  def heldout(ids : Array(Int32), steps : Int32)
    unless steps > 0 && steps < ids.size - 1
      raise ArgumentError.new("Held-out replay needs a prompt and STEPS + 1 more IDs")
    end
    start = ids.size - steps - 1
    {ids.first(start), ids[start, steps], ids[start + 1, steps]}
  end

  def mean_nll(rows : Array(Array(Float32)), labels : Array(Int32)) : Float64
    raise ArgumentError.new("Invalid held-out rows") if rows.empty? || rows.size != labels.size
    loss = rows.each_with_index.sum(0.0) do |row, i|
      label = labels[i]
      unless label.in?(0...row.size) && row.all?(&.finite?)
        raise ArgumentError.new("Invalid held-out label or logits")
      end
      peak = row.max.to_f64
      total = row.sum(0.0) { |x| Math.exp(x.to_f64 - peak) }
      (peak - row[label].to_f64) + Math.log(total)
    end
    loss / labels.size
  end

  # Metal's half stores use IEEE round-to-nearest, ties-to-even. Preserve
  # subnormals and signed zero, and reject nonfinite or overflowing results.
  def round_f16(value : Float32) : UInt16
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

  # Pack each selected head independently, decode the actual payload, and
  # write rounded halves back to the same row-strided staging buffer. Return
  # the packed byte estimate for those heads. The optional exception list
  # is modeled in memory and contributes its unpadded size only. Refinement
  # reserves up to four exceptions per P8 head, including mandatory outliers.
  def reconstruct!(source : Slice(UInt16), rows : Int32, row_heads : Int32,
                   first_head : Int32, heads_per_row : Int32, precision : Int32,
                   *, keep_outliers : Bool = false, refine : Bool = false) : Int32
    reconstruct_with_stats!(source, rows, row_heads, first_head, heads_per_row, precision,
      keep_outliers: keep_outliers, refine: refine).packed_bytes
  end

  def reconstruct_with_stats!(source : Slice(UInt16), rows : Int32, row_heads : Int32,
                              first_head : Int32, heads_per_row : Int32, precision : Int32,
                              *, keep_outliers : Bool = false, refine : Bool = false) : ReconstructionStats
    unless rows >= 0 && row_heads > 0 && first_head >= 0 && heads_per_row > 0 &&
           first_head <= row_heads - heads_per_row && precision.in?(4, 6, 8) && !(keep_outliers && precision == 4) &&
           !(refine && (precision != 8 || !keep_outliers))
      raise ArgumentError.new("Invalid QBit reconstruction shape or precision")
    end
    return ReconstructionStats.new(0, 0) if rows == 0

    if rows.to_i64 * row_heads > source.size // HEAD_VALUES
      raise ArgumentError.new("QBit staging slice is too small")
    end
    # Preserve the original P4 probe, including Inkling's FP16 truncation.
    # P6 and P8 simulate a round-to-nearest half store after Gaussian decode.
    if precision == 4
      bytes = heads_per_row * Inkling::ROW_BYTES
      codes = Slice(UInt32).new(bytes // sizeof(UInt32))
      rows.times do |row|
        half = source.to_unsafe + (row * row_heads + first_head) * HEAD_VALUES
        Inkling.encode(half, codes.to_unsafe, heads_per_row)
        Inkling.decode(codes.to_unsafe, half, heads_per_row)
      end
      return ReconstructionStats.new(rows * bytes, 0)
    end

    count = rows * heads_per_row * HEAD_VALUES
    values = Array(Float32).new(count) do |i|
      row = i // (heads_per_row * HEAD_VALUES)
      channel = i % (heads_per_row * HEAD_VALUES)
      index = (row * row_heads + first_head) * HEAD_VALUES + channel
      Inkling.fp16_to_f32(source[index])
    end
    encoded = Gaussian.encode(values, block_size: HEAD_VALUES, precision: precision)
    decoded = Gaussian.decode(encoded)
    packed_bytes = encoded.payload.size
    tail_exceptions = 0
    if keep_outliers
      # Codes mirror around 127/128. The highest numeric code is near zero.
      limit = (0...256).max_of { |raw| Gaussian.reconstruct_raw_code(raw.to_u8, precision).abs }
      (count // HEAD_VALUES).times do |block|
        mean, sigma = Gaussian.tile_moments(encoded, block)
        packed_bytes += sizeof(UInt16) # number of exceptions in this head
        tails = 0
        if sigma != 0
          HEAD_VALUES.times do |channel|
            i = block * HEAD_VALUES + channel
            next unless ((values[i] - mean) / sigma).abs > limit
            decoded[i] = values[i]
            tails += 1
          end
        end
        if refine && tails < 4
          # Compare the actual FP16 stores. Mandatory tails have zero error
          # after restoration. Strict comparison breaks ties by channel.
          errors = StaticArray(Float32, HEAD_VALUES).new do |channel|
            i = block * HEAD_VALUES + channel
            stored = Inkling.fp16_to_f32(round_f16(decoded[i]))
            (values[i] - stored).abs
          end
          (4 - tails).times do
            best = -1
            largest = 0.0_f32
            HEAD_VALUES.times do |channel|
              if errors[channel] > largest
                best = channel
                largest = errors[channel]
              end
            end
            break if best < 0
            i = block * HEAD_VALUES + best
            decoded[i] = values[i]
            errors[best] = 0.0_f32
            tails += 1
          end
        end
        tail_exceptions += tails
        packed_bytes += tails * (sizeof(UInt8) + sizeof(UInt16)) # channel and original half
      end
    end
    decoded.each_with_index do |value, i|
      row = i // (heads_per_row * HEAD_VALUES)
      channel = i % (heads_per_row * HEAD_VALUES)
      index = (row * row_heads + first_head) * HEAD_VALUES + channel
      source[index] = round_f16(value)
    end
    ReconstructionStats.new(packed_bytes, tail_exceptions)
  end
end
