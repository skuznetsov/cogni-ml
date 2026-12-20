require "./scene_search_readout"

# Offline CPU implementation of the Q3S1 scene search student.
{% if flag?(:darwin) %}
  @[Link(framework: "Accelerate")]
  lib LibSceneStudentAccelerate
    fun cblas_sgemm(layout : Int32, trans_a : Int32, trans_b : Int32,
                    m : Int32, n : Int32, k : Int32, alpha : Float32,
                    a : Float32*, lda : Int32, b : Float32*, ldb : Int32,
                    beta : Float32, c : Float32*, ldc : Int32) : Void
  end
{% end %}

class SceneSearchStudent
  TOKENS  = 256
  LATENT  =  64
  HIDDEN  =  32
  OUTPUTS =   4
  # OIHW weights followed by O bias, in layer order.
  SHAPES = [{32, 64, 1}, {32, 32, 3}, {32, 32, 3}, {4, 32, 1}]
  @layers : Array(Tuple(Array(Float32), Array(Float32)))

  # One instance per serial worker. Only the scores escape the call.
  @input = Array(Float32).new(TOKENS * LATENT, 0_f32)
  @hidden = Array(Float32).new(TOKENS * HIDDEN, 0_f32)
  @delta = Array(Float32).new(TOKENS * HIDDEN, 0_f32)
  @columns = Array(Float32).new(TOKENS * HIDDEN * 9, 0_f32)

  def initialize(path : String)
    bytes = File.read(path).to_slice
    count = SHAPES.sum { |o, i, k| o * i * k * k + o }
    raise ArgumentError.new("invalid student weights size") unless bytes.size == 4 + count * 4
    raise ArgumentError.new("invalid student weights magic") unless bytes[0, 4] == "Q3S1".to_slice
    offset = 4
    @layers = SHAPES.map do |o, i, k|
      weights = Array(Float32).new(o * i * k * k) do
        value = decode(bytes, offset)
        offset += 4
        value
      end
      bias = Array(Float32).new(o) do
        value = decode(bytes, offset)
        offset += 4
        value
      end
      {weights, bias}
    end
  end

  # Input and output are token major. Byte decoding and normalization are part
  # of the measured inference; the caller owns file I/O.
  def predict(bytes : Bytes) : Array(Float32)
    raise ArgumentError.new("invalid latent size") unless bytes.size == TOKENS * LATENT * 4
    input = @input
    TOKENS.times do |t|
      norm2 = 0.0
      LATENT.times do |c|
        v = decode(bytes, (t * LATENT + c) * 4)
        input[t * LATENT + c] = v
        norm2 += v.to_f64 * v.to_f64
      end
      scale = 8.0 / Math.max(Math.sqrt(norm2), 1e-8)
      LATENT.times { |c| input[t * LATENT + c] = (input[t * LATENT + c].to_f64 * scale).to_f32 }
    end
    hidden = conv(input, 64, 32, 1, 0, @hidden)
    hidden.map! { |v| Math.max(v, 0_f32) }
    2.times do |block|
      delta = conv(hidden, 32, 32, 3, block + 1, @delta)
      hidden.size.times do |i|
        v = hidden[i] + delta[i]
        raise ArgumentError.new("non-finite residual") unless v.finite?
        hidden[i] = Math.max(v, 0_f32)
      end
    end
    conv(hidden, 32, 4, 1, 3, Array(Float32).new(TOKENS * OUTPUTS, 0_f32))
  end

  # Match standardize(scores) followed by peak(scores) in scene_search.py.
  def self.points(scores : Array(Float32)) : Array(Array(Float64))
    raise ArgumentError.new("invalid score size") unless scores.size == TOKENS * OUTPUTS
    Array.new(OUTPUTS) do |o|
      values = Array(Float64).new(TOKENS) { |t| scores[t * OUTPUTS + o].to_f64 }
      SceneSearchReadout.peak(values)
    end
  end

  private def decode(bytes : Bytes, offset : Int32) : Float32
    value = IO::ByteFormat::LittleEndian.decode(Float32, bytes[offset, 4])
    raise ArgumentError.new("non-finite student input or parameter") unless value.finite?
    value
  end

  private def conv(input : Array(Float32), ic : Int32, oc : Int32, k : Int32, layer : Int32, output : Array(Float32)) : Array(Float32)
    weights, bias = @layers[layer]
    width = ic * k * k
    # PyTorch OIHW order: each column is (channel, kernel y, kernel x).
    columns = input
    if k == 3
      # Both padded layers share a fixed shape. Every valid entry is
      # overwritten on each pass. Out-of-bounds slots are always zero.
      columns = @columns
      TOKENS.times do |t|
        y, x = t // 16, t % 16
        ic.times do |c|
          3.times do |ky|
            sy = y + ky - 1
            next unless 0 <= sy < 16
            3.times do |kx|
              sx = x + kx - 1
              next unless 0 <= sx < 16
              columns[t * width + c * 9 + ky * 3 + kx] = input[(sy * 16 + sx) * ic + c]
            end
          end
        end
      end
    end
    {% if flag?(:darwin) %}
      LibSceneStudentAccelerate.cblas_sgemm(101, 111, 112, TOKENS, oc, width, 1_f32,
        columns.to_unsafe, width, weights.to_unsafe, width, 0_f32, output.to_unsafe, oc)
    {% else %}
      raise NotImplementedError.new("scene student requires macOS Accelerate")
    {% end %}
    output.size.times do |i|
      v = output[i] + bias[i % oc]
      raise ArgumentError.new("non-finite convolution") unless v.finite?
      output[i] = v
    end
    output
  end
end
