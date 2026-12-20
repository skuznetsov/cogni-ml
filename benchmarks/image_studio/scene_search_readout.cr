# Offline linear landmark readout for a 16x16 Qwen query grid.
class SceneSearchReadout
  CHANNELS = 4096
  HEAD_DIM =  128
  OUTPUTS  =    4
  TOKENS   =  256

  # Columns are palm, elbow, shoulder, and body, in that order.
  def initialize(path : String)
    bytes = File.read(path).to_slice
    raise ArgumentError.new("invalid readout size") unless bytes.size == CHANNELS * OUTPUTS * 4
    @weights = Array(Float32).new(CHANNELS * OUTPUTS) do |i|
      value = decode(bytes, i * 4)
      raise ArgumentError.new("non-finite readout weight") unless value.finite?
      value
    end
  end

  def predict(data : Bytes) : Array(Array(Float64))
    raise ArgumentError.new("invalid query size") unless data.size == TOKENS * CHANNELS * 4
    scores = Array.new(OUTPUTS) { Array(Float64).new(TOKENS, 0.0) }
    head = Array(Float64).new(HEAD_DIM, 0.0)
    sums = Array(Float64).new(OUTPUTS, 0.0)
    TOKENS.times do |token|
      sums.fill(0.0)
      (CHANNELS // HEAD_DIM).times do |h|
        norm2 = 0.0
        HEAD_DIM.times do |d|
          channel = h * HEAD_DIM + d
          value = decode(data, (token * CHANNELS + channel) * 4).to_f64
          raise ArgumentError.new("non-finite query") unless value.finite?
          head[d] = value
          norm2 += value * value
        end
        norm = Math.max(Math.sqrt(norm2), 1e-8)
        HEAD_DIM.times do |d|
          channel = h * HEAD_DIM + d
          value = head[d] / norm
          OUTPUTS.times { |o| sums[o] += value * @weights[channel * OUTPUTS + o] }
        end
      end
      OUTPUTS.times { |o| scores[o][token] = sums[o] }
    end
    scores.map { |map| SceneSearchReadout.peak(map) }
  end

  private def decode(bytes : Bytes, offset : Int32) : Float32
    IO::ByteFormat::LittleEndian.decode(Float32, bytes[offset, 4])
  end

  # Standardize one row-major score map in place and refine its maximum.
  def self.peak(scores : Array(Float64)) : Array(Float64)
    raise ArgumentError.new("invalid search map") unless scores.size == TOKENS
    mean = scores.sum / TOKENS
    variance = scores.sum { |v| (v - mean) ** 2 } / TOKENS
    std = Math.sqrt(variance)
    raise ArgumentError.new("uninformative search map") unless std.finite?
    scale = Math.max(std, 1e-8)
    scores.map! { |v| (v - mean) / scale }
    raise ArgumentError.new("uninformative search map") if scores.max - scores.min < 1e-8
    # index_of selects the first maximum, matching row-major argmax.
    index = scores.index(scores.max).not_nil!
    px, py = index % 16, index // 16
    max_score = scores[index]
    x_sum = y_sum = total = 0.0
    (Math.max(0, py - 1)..Math.min(15, py + 1)).each do |y|
      (Math.max(0, px - 1)..Math.min(15, px + 1)).each do |x|
        weight = Math.exp(2.0 * (scores[y * 16 + x] - max_score))
        x_sum += weight * (12.0 * x + 5.5)
        y_sum += weight * (12.0 * y + 5.5)
        total += weight
      end
    end
    [x_sum / total, y_sum / total]
  end
end
