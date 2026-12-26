require "../../src/ml/models/qwen35/qbit/gaussian_codec"

# Offline rate/distortion screen. A weight error is measured before a
# projection, without making assumptions about activations or Metal speed.
module Dory2Reference::WeightCalibration
  extend self

  private alias Codec = ML::GGUF::QwenQBitGaussianCodec
  VALUES    = 256
  RAW_BYTES = VALUES * sizeof(UInt16)

  record Point, bytes : Int32, error : Float64
  record Budget, lower : Float64, upper : Int64, error : Float64, equal_bytes_error : Float64

  # A block keeps its entire base code, including positions overwritten
  # with a one-byte index and the original two-byte BF16 value. Accumulate
  # remaining errors from smallest to largest to avoid cancellation.
  def curve(source : Array(Float32), decoded : Array(Float32), base : Int32) : Array(Point)
    raise ArgumentError.new("Invalid weight block") unless source.size == VALUES && decoded.size == VALUES && base.in?(1...RAW_BYTES)
    errors = Array.new(VALUES) do |i|
      diff = source[i].to_f64 - decoded[i]
      raise ArgumentError.new("Nonfinite weight") unless diff.finite?
      diff * diff
    end
    errors.sort!
    total = 0.0
    errors.map! { |e| total += e }
    Array.new((RAW_BYTES - base + 2) // 3) do |k|
      Point.new(base + 3 * k, errors[VALUES - 1 - k])
    end
  end

  def block(values : Array(Float32)) : Array(Point)
    raise ArgumentError.new("Expected a complete BF16 block") unless values.size == VALUES
    points = [Point.new(RAW_BYTES, 0.0)]
    (4..6).each do |bits|
      encoded = Codec.encode(values, VALUES, bits)
      points.concat(curve(values, Codec.decode(encoded), encoded.payload.size))
    end
    hull(points)
  end

  # Remove dominated choices and any choice above a line segment between
  # two others. The remaining marginal error reductions decrease with cost.
  private def hull(points : Array(Point)) : Array(Point)
    frontier = [] of Point
    points.sort_by { |p| {p.bytes, p.error} }.each do |p|
      if last = frontier.last?
        next if p.bytes == last.bytes || p.error >= last.error
      end
      while frontier.size >= 2
        a, b = frontier[-2], frontier[-1]
        break if (a.error - b.error) * (p.bytes - b.bytes) > (b.error - p.error) * (b.bytes - a.bytes)
        frontier.pop
      end
      frontier << p
    end
    frontier
  end

  # For the fractional relaxation, take upgrades in descending gain/byte
  # order, allowing a fraction of the final upgrade. Taking it in full
  # yields a feasible discrete upper bound. Neither bound charges for a
  # directory, alignment or precision tags.
  def budget(curves : Array(Array(Point)), target : Float64, available : Int64, l2_factor : Float64 = 1.0) : Budget
    raise ArgumentError.new("Invalid L2 multiplier") unless l2_factor.finite? && l2_factor >= 0
    target *= l2_factor ** 2
    unless target.finite? && target >= 0 && !curves.empty?
      raise ArgumentError.new("Expected blocks and a nonnegative finite error target")
    end
    upgrades = [] of Tuple(Float64, Int32, Float64)
    bytes = 0_i64
    curves.each do |points|
      unless points.any? { |p| p.error == 0 } && points.all? { |p| p.bytes > 0 && p.error.finite? && p.error >= 0 }
        raise ArgumentError.new("Expected finite costs and a lossless choice per block")
      end
      options = hull(points)
      bytes += options.last.bytes
      options.each_cons_pair do |a, b|
        cost = b.bytes - a.bytes
        gain = a.error - b.error
        upgrades << {gain / cost, cost, gain}
      end
    end
    # Start from lossless and undo the least valuable upgrades. Adding
    # small errors avoids a spurious final upgrade at a zero error target.
    error = 0.0
    upgrades.sort_by!(&.[0])
    # At a second, fixed byte budget the same relaxation bounds the
    # unavoidable squared error from below.
    equal_bytes_error = 0.0
    remove = bytes - available
    upgrades.each do |rate, cost, gain|
      break if remove <= 0
      equal_bytes_error += remove < cost ? rate * remove : gain
      remove -= cost
    end
    raise ArgumentError.new("Budget below minimum block size") if remove > 0
    upgrades.each do |rate, cost, gain|
      if error + gain > target
        return Budget.new(bytes - (target - error) / rate, bytes, error, equal_bytes_error)
      end
      bytes -= cost
      error += gain
    end
    Budget.new(bytes.to_f64, bytes, error, equal_bytes_error)
  end
end
