require "./scene_click_field"

# Offline CPU implementation of the QTB1/2/3 torso heads.
class SceneTorso
  TOKENS = 256
  SHAPES = [{16, 64, 1}, {16, 16, 3}, {16, 16, 3}, {1, 16, 1}]
  @layers : Array(Tuple(Array(Float32), Array(Float32)))
  @dilation : Int32
  @dx : Float32
  @dy : Float32
  @bend : Float32
  @input = Array(Float32).new(TOKENS * 64, 0_f32)
  @hidden = Array(Float32).new(TOKENS * 16, 0_f32)
  @delta = Array(Float32).new(TOKENS * 16, 0_f32)
  @columns = Array(Float32).new(TOKENS * 16 * 9, 0_f32)
  @logits = Array(Float32).new(TOKENS, 0_f32)

  def initialize(path : String)
    bytes = File.read(path).to_slice
    count = SHAPES.sum { |o, i, k| o * i * k * k + o }
    raise ArgumentError.new("invalid torso weights size") unless bytes.size == 4 + (count + 3) * 4
    @dilation = case bytes[0, 4]
                when "QTB1".to_slice then 1
                when "QTB2".to_slice then 2
                when "QTB3".to_slice then 3
                else                      raise ArgumentError.new("invalid torso weights magic")
                end
    offset = 4
    @layers = SHAPES.map do |o, i, k|
      weights = Array(Float32).new(o * i * k * k) do
        v = decode(bytes, offset)
        offset += 4
        v
      end
      bias = Array(Float32).new(o) do
        v = decode(bytes, offset)
        offset += 4
        v
      end
      {weights, bias}
    end
    @dx = decode(bytes, offset)
    @dy = decode(bytes, offset + 4)
    @bend = decode(bytes, offset + 8)
  end

  # Logits are token major and owned by this instance.
  def predict(bytes : Bytes) : Array(Float32)
    raise ArgumentError.new("invalid latent size") unless bytes.size == TOKENS * 64 * 4
    TOKENS.times do |t|
      norm2 = 0.0
      64.times do |c|
        v = decode(bytes, (t * 64 + c) * 4)
        @input[t * 64 + c] = v
        norm2 += v.to_f64 * v.to_f64
      end
      scale = 8.0 / Math.max(Math.sqrt(norm2), 1e-8)
      64.times { |c| @input[t * 64 + c] = (@input[t * 64 + c].to_f64 * scale).to_f32 }
    end
    conv(@input, 64, 16, 1, 0, 1, @hidden)
    @hidden.map! { |v| Math.max(v, 0_f32) }
    2.times do |block|
      conv(@hidden, 16, 16, 3, block + 1, block == 1 ? @dilation : 1, @delta)
      @hidden.size.times do |i|
        v = @hidden[i] + @delta[i]
        raise ArgumentError.new("non-finite torso residual") unless v.finite?
        @hidden[i] = Math.max(v, 0_f32)
      end
    end
    conv(@hidden, 16, 1, 1, 3, 1, @logits)
  end

  def geometry(logits : Array(Float32)) : Tuple(Array(Float64), Array(Array(Float64)))
    anchor = self.class.anchor(logits)
    x, y = anchor
    shoulders = [-1.0, 1.0].map do |sign|
      [(x + sign * @dx).clamp(0.0, 191.0), (y + @dy).clamp(0.0, 191.0)]
    end
    {anchor, shoulders}
  end

  def self.anchor(logits : Array(Float32)) : Array(Float64)
    raise ArgumentError.new("invalid torso logits") unless logits.size == TOKENS && logits.all?(&.finite?)
    winner = 0
    TOKENS.times { |i| winner = i if logits[i] > logits[winner] }
    wx, wy = winner % 16, winner // 16
    total = 0.0
    sx = 0.0
    sy = 0.0
    (Math.max(0, wy - 1)..Math.min(15, wy + 1)).each do |y|
      (Math.max(0, wx - 1)..Math.min(15, wx + 1)).each do |x|
        weight = Math.exp(logits[y * 16 + x].to_f64 - logits[winner].to_f64)
        total += weight
        sx += weight * (5.5 + 12 * x)
        sy += weight * (5.5 + 12 * y)
      end
    end
    [sx / total, sy / total]
  end

  def points(field : Array(Float32), shoulders : Array(Array(Float64)), x : Float64, y : Float64) : Array(Array(Float64))
    raise ArgumentError.new("invalid shoulders") unless shoulders.size == 2 && shoulders.all? { |s| s.size == 2 && s.all? { |v| v.finite? && 0 <= v <= 191 } }
    old = SceneClickField.points(field, x, y)
    s0 = old[1]
    distance = ->(s : Array(Float64)) { (s[0] - s0[0]) ** 2 + (s[1] - s0[1]) ** 2 }
    s = distance.call(shoulders[0]) <= distance.call(shoulders[1]) ? shoulders[0] : shoulders[1]
    e = [(0.75 * ((x + s[0]) / 2) + 0.25 * old[0][0]).clamp(0.0, 191.0),
         (0.75 * ((y + s[1]) / 2 + @bend) + 0.25 * old[0][1]).clamp(0.0, 191.0)]
    [e, s, old[2]]
  end

  private def decode(bytes : Bytes, offset : Int32) : Float32
    v = IO::ByteFormat::LittleEndian.decode(Float32, bytes[offset, 4])
    raise ArgumentError.new("non-finite torso input or parameter") unless v.finite?
    v
  end

  private def conv(input : Array(Float32), ic : Int32, oc : Int32, k : Int32, layer : Int32, dilation : Int32, output : Array(Float32)) : Array(Float32)
    SceneConvolution.conv(input, ic, oc, k, @layers[layer], dilation, output, @columns)
  end
end
