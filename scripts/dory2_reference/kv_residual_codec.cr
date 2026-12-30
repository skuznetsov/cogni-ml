require "../../src/ml/models/dory2/metal/p8_codec"
require "./qbit_reconstruction"

module Dory2Reference::KVResidualCodec
  extend self

  HEAD_VALUES = 128

  private alias Gaussian = ML::GGUF::QwenQBitGaussianCodec
  private alias P8 = ML::Dory2::Metal::P8Codec
  private alias Half = ML::GGUF::Inkling2ColdP4Codec

  record P8Encoded,
    packed : Bytes,
    decoded : Array(UInt16),
    compact : Bool,
    exception_count : Int32

  record ResidualEncoded,
    packed : Bytes,
    decoded : Array(Float32),
    precision : Int32,
    exceptions_per_head : Int32

  # Encode one complete cold slot using native Dory2 P8. Compact is attempted
  # for the whole slot; one head that needs more than four tails promotes the
  # entire slot to the native 160-byte wide layout. The returned decode comes
  # from the packed bytes, including refinement exceptions.
  def encode_p8(source : Slice(UInt16), *, compact : Bool = true,
                refine : Bool = true) : P8Encoded
    requested_compact = compact
    layout_compact = requested_compact
    head_bytes = layout_compact ? P8::COMPACT_HEAD_BYTES : P8::HEAD_BYTES
    packed = Bytes.new((source.size // HEAD_VALUES) * head_bytes, 0_u8)

    begin
      P8.pack!(source, packed, compact: layout_compact, refine: refine)
    rescue ex : P8::NeedsWide
      raise ex unless layout_compact
      layout_compact = false
      head_bytes = P8::HEAD_BYTES
      packed = Bytes.new((source.size // HEAD_VALUES) * head_bytes, 0_u8)
      P8.pack!(source, packed, compact: false, refine: refine)
    end

    decoded = decode_p8(packed, compact: layout_compact)
    P8Encoded.new(packed, decoded, layout_compact, count_p8_exceptions(packed, layout_compact))
  end

  # Decode the exact compact or wide native P8 bytes emitted by P8Codec.
  def decode_p8(packed : Bytes, *, compact : Bool) : Array(UInt16)
    head_bytes = compact ? P8::COMPACT_HEAD_BYTES : P8::HEAD_BYTES
    unless packed.size % head_bytes == 0
      raise ArgumentError.new("Invalid Dory2 P8 packed byte count")
    end

    heads = packed.size // head_bytes
    decoded = Array(UInt16).new(heads * HEAD_VALUES, 0_u16)
    lut = P8.levels
    tail_capacity = compact ? 4 : 8

    heads.times do |head|
      offset = head * head_bytes
      mean = read_f32_le(packed, offset + 128)
      sigma = read_f32_le(packed, offset + 132)
      unless mean.finite? && sigma.finite? && sigma >= 0.0_f32
        raise ArgumentError.new("Invalid Dory2 P8 moments")
      end

      tails = [] of Int32
      saw_empty = false
      tail_capacity.times do |slot|
        channel = packed[offset + 136 + slot].to_i
        if channel == 255
          saw_empty = true
        else
          if saw_empty || channel >= HEAD_VALUES || (tails.last? && tails.last.not_nil! >= channel)
            raise ArgumentError.new("Invalid Dory2 P8 exception list")
          end
          tails << channel
        end
      end

      tail_index = 0
      HEAD_VALUES.times do |channel|
        if tail_index < tails.size && tails[tail_index] == channel
          half = if compact
                   low = packed[offset + channel].to_u16
                   high = packed[offset + 140 + tail_index].to_u16
                   low | (high << 8)
                 else
                   read_u16_le(packed, offset + 144 + tail_index * 2)
                 end
          decoded[head * HEAD_VALUES + channel] = half
          tail_index += 1
          next
        end

        code = packed[offset + channel]
        reconstructed = mean + sigma * lut[code]
        decoded[head * HEAD_VALUES + channel] = QBitReconstruction.round_f16(reconstructed)
      end
    end

    decoded
  end

  # Pack FP32 residuals in independent 128-value heads. Each head stores
  # little-endian FP32 mean and sigma, then the high `precision` Gaussian code
  # planes in ClickHouse QBit transposed order, then a fixed number of sorted
  # (channel, FP16 residual) exceptions. P2/P3 prefix centroids are conditional
  # normal means derived from the repository's canonical 256 Gaussian levels.
  def encode_residual(values : Slice(Float32), precision : Int32,
                      *, exceptions_per_head : Int32 = 0) : ResidualEncoded
    validate_residual_shape(values.size, precision, exceptions_per_head)
    values.each do |value|
      raise ArgumentError.new("QBit residual values must be finite") unless value.finite?
    end

    head_bytes = residual_head_bytes(precision, exceptions_per_head)
    packed = Bytes.new((values.size // HEAD_VALUES) * head_bytes, 0_u8)
    lut = levels(precision)
    planes_bytes = precision * 16

    (values.size // HEAD_VALUES).times do |head|
      input_offset = head * HEAD_VALUES
      output_offset = head * head_bytes
      mean, sigma = moments(values, input_offset)
      write_f32_le(packed, output_offset, mean)
      write_f32_le(packed, output_offset + 4, sigma)

      base = StaticArray(Float32, HEAD_VALUES).new(0.0_f32)
      HEAD_VALUES.times do |channel|
        value = values[input_offset + channel]
        normalized = sigma == 0.0_f32 ? 0.0_f32 : ((value.to_f64 - mean.to_f64) / sigma.to_f64).to_f32
        raw = Gaussian.quantize_raw_code(normalized)
        precision.times do |plane|
          next if (raw & (1_u8 << (7 - plane))) == 0
          byte_offset, bit_mask = transposed_position(channel)
          packed[output_offset + 8 + plane * 16 + byte_offset] |= bit_mask
        end
        base[channel] = mean + sigma * lut[raw]
        raise ArgumentError.new("QBit residual reconstruction is non-finite") unless base[channel].finite?
      end

      if exceptions_per_head > 0
        selected = select_exceptions(values, input_offset, base, exceptions_per_head)
        selected.sort!
        exception_offset = output_offset + 8 + planes_bytes
        selected.each_with_index do |channel, slot|
          packed[exception_offset + slot * 3] = channel.to_u8
          half = exception_half(values[input_offset + channel])
          write_u16_le(packed, exception_offset + slot * 3 + 1, half)
        end
      end
    end

    decoded = decode_residual(packed, values.size.to_i32, precision,
      exceptions_per_head: exceptions_per_head)
    ResidualEncoded.new(packed, decoded, precision, exceptions_per_head)
  end

  # Decode a residual stream when its fixed per-head exception count is known
  # from the experiment configuration.
  def decode_residual(packed : Bytes, value_count : Int32, precision : Int32,
                      *, exceptions_per_head : Int32 = 0) : Array(Float32)
    validate_residual_shape(value_count, precision, exceptions_per_head)
    head_bytes = residual_head_bytes(precision, exceptions_per_head)
    expected = (value_count // HEAD_VALUES) * head_bytes
    raise ArgumentError.new("Invalid Dory2 residual packed byte count") unless packed.size == expected

    decoded = Array(Float32).new(value_count, 0.0_f32)
    lut = levels(precision)
    planes_bytes = precision * 16
    (value_count // HEAD_VALUES).times do |head|
      offset = head * head_bytes
      mean = read_f32_le(packed, offset)
      sigma = read_f32_le(packed, offset + 4)
      unless mean.finite? && sigma.finite? && sigma >= 0.0_f32
        raise ArgumentError.new("Invalid Dory2 residual moments")
      end

      HEAD_VALUES.times do |channel|
        raw = 0_u8
        byte_offset, bit_mask = transposed_position(channel)
        precision.times do |plane|
          raw |= 1_u8 << (7 - plane) if (packed[offset + 8 + plane * 16 + byte_offset] & bit_mask) != 0
        end
        value = mean + sigma * lut[raw]
        raise ArgumentError.new("QBit residual reconstruction is non-finite") unless value.finite?
        decoded[head * HEAD_VALUES + channel] = value
      end

      exception_offset = offset + 8 + planes_bytes
      previous = -1
      exceptions_per_head.times do |slot|
        channel = packed[exception_offset + slot * 3].to_i
        unless channel > previous && channel < HEAD_VALUES
          raise ArgumentError.new("Invalid Dory2 residual exception list")
        end
        previous = channel
        half = read_u16_le(packed, exception_offset + slot * 3 + 1)
        if (half & 0x7c00_u16) == 0x7c00_u16
          raise ArgumentError.new("Non-finite Dory2 residual exception")
        end
        decoded[head * HEAD_VALUES + channel] = Half.fp16_to_f32(half)
      end
    end

    decoded
  end

  # Return all 256 decoded levels for the requested Gaussian prefix precision.
  # P4 and above use the repository's pinned ClickHouse tables; P2/P3 are
  # derived from the exact source-level quantizer decision boundaries.
  def levels(precision : Int32) : Array(Float32)
    unless precision.in?(2..8)
      raise ArgumentError.new("QBit residual precision must be between 2 and 8")
    end
    return Array(Float32).new(256) { |raw| Gaussian.reconstruct_raw_code(raw.to_u8, precision) } if precision >= 4

    positive_count = 1 << (precision - 1)
    group_width = 1 << (8 - precision)
    boundaries = Gaussian.raw_code_boundaries
    positive = Array(Float32).new(positive_count) do |prefix|
      first = prefix * group_width
      last = first + group_width - 1
      lower = first == 0 ? 0.0_f64 : boundaries[first - 1].to_f64
      upper = last == 127 ? Float64::INFINITY : boundaries[last].to_f64
      conditional_normal_mean(lower, upper).to_f32
    end
    Array(Float32).new(256) do |raw|
      prefix = raw >> (8 - precision)
      if prefix < positive_count
        positive[prefix]
      else
        -positive[positive_count * 2 - 1 - prefix]
      end
    end
  end

  private def validate_residual_shape(value_count : Int, precision : Int32,
                                      exceptions_per_head : Int32) : Nil
    unless value_count >= 0 && value_count % HEAD_VALUES == 0
      raise ArgumentError.new("QBit residual values must contain complete 128-value heads")
    end
    unless precision.in?(2..4)
      raise ArgumentError.new("QBit residual precision must be P2, P3, or P4")
    end
    unless exceptions_per_head.in?(0..120)
      raise ArgumentError.new("QBit residual exceptions per head must be between 0 and 120")
    end
  end

  private def residual_head_bytes(precision : Int32, exceptions_per_head : Int32) : Int32
    8 + precision * 16 + exceptions_per_head * 3
  end

  private def moments(values : Slice(Float32), offset : Int32) : {Float32, Float32}
    sum = 0.0_f64
    HEAD_VALUES.times { |channel| sum += values[offset + channel].to_f64 }
    mean64 = sum / HEAD_VALUES
    squared = 0.0_f64
    HEAD_VALUES.times do |channel|
      delta = values[offset + channel].to_f64 - mean64
      squared += delta * delta
    end
    mean = mean64.to_f32
    sigma = Math.sqrt(squared / HEAD_VALUES).to_f32
    raise ArgumentError.new("QBit residual moments must be finite") unless mean.finite? && sigma.finite?
    {mean, sigma}
  end

  private def select_exceptions(values : Slice(Float32), input_offset : Int32,
                                base : StaticArray(Float32, HEAD_VALUES),
                                count : Int32) : Array(Int32)
    candidates = [] of Tuple(Float32, Int32)
    HEAD_VALUES.times do |channel|
      half = exception_half?(values[input_offset + channel])
      next unless half
      error = (values[input_offset + channel] - base[channel]).abs
      candidates << {-error, channel}
    end
    if candidates.size < count
      raise ArgumentError.new("Not enough FP16-representable residuals for requested exceptions")
    end
    candidates.sort!
    selected = Array(Int32).new(count) { |i| candidates[i][1] }
    selected
  end

  private def exception_half?(value : Float32) : UInt16?
    return nil unless value.finite? && value.abs < 65520.0_f32
    QBitReconstruction.round_f16(value)
  rescue ArgumentError
    nil
  end

  private def exception_half(value : Float32) : UInt16
    exception_half?(value) || raise ArgumentError.new("Dory2 residual exception is not representable as FP16")
  end

  private def conditional_normal_mean(lower : Float64, upper : Float64) : Float64
    sqrt_two = Math.sqrt(2.0)
    lower_cdf = lower == 0.0 ? 0.5 : 0.5 * (1.0 + Math.erf(lower / sqrt_two))
    upper_cdf = upper.infinite? ? 1.0 : 0.5 * (1.0 + Math.erf(upper / sqrt_two))
    lower_pdf = Math.exp(-0.5 * lower * lower) / Math.sqrt(2.0 * Math::PI)
    upper_pdf = upper.infinite? ? 0.0 : Math.exp(-0.5 * upper * upper) / Math.sqrt(2.0 * Math::PI)
    (lower_pdf - upper_pdf) / (upper_cdf - lower_cdf)
  end

  private def transposed_position(channel : Int32) : {Int32, UInt8}
    bit_index = 127 - (channel ^ 7)
    {bit_index // 8, (1_u8 << (bit_index % 8))}
  end

  private def count_p8_exceptions(packed : Bytes, compact : Bool) : Int32
    head_bytes = compact ? P8::COMPACT_HEAD_BYTES : P8::HEAD_BYTES
    capacity = compact ? 4 : 8
    total = 0
    (packed.size // head_bytes).times do |head|
      offset = head * head_bytes + 136
      capacity.times do |slot|
        break if packed[offset + slot] == 255_u8
        total += 1
      end
    end
    total
  end

  private def read_u16_le(bytes : Bytes, offset : Int32) : UInt16
    bytes[offset].to_u16 | (bytes[offset + 1].to_u16 << 8)
  end

  private def write_u16_le(bytes : Bytes, offset : Int32, value : UInt16) : Nil
    bytes[offset] = (value & 0xff_u16).to_u8
    bytes[offset + 1] = (value >> 8).to_u8
  end

  private def read_u32_le(bytes : Bytes, offset : Int32) : UInt32
    bytes[offset].to_u32 |
      (bytes[offset + 1].to_u32 << 8) |
      (bytes[offset + 2].to_u32 << 16) |
      (bytes[offset + 3].to_u32 << 24)
  end

  private def read_f32_le(bytes : Bytes, offset : Int32) : Float32
    read_u32_le(bytes, offset).unsafe_as(Float32)
  end

  private def write_f32_le(bytes : Bytes, offset : Int32, value : Float32) : Nil
    bits = value.unsafe_as(UInt32)
    4.times { |i| bytes[offset + i] = ((bits >> (8 * i)) & 0xff_u32).to_u8 }
  end
end
