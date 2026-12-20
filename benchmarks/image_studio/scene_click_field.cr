require "./scene_search_student"

# Offline CPU implementation of the QCF1 dense click field.
class SceneClickField
  TOKENS = 256
  SHAPES = [{32, 68, 1}, {32, 32, 3}, {32, 32, 3}, {32, 32, 3}, {6, 32, 1}]
  @layers : Array(Tuple(Array(Float32), Array(Float32)))
  @student : SceneSearchStudent
  @input = Array(Float32).new(TOKENS * 68, 0_f32)
  @hidden = Array(Float32).new(TOKENS * 32, 0_f32)
  @delta = Array(Float32).new(TOKENS * 32, 0_f32)
  @columns = Array(Float32).new(TOKENS * 32 * 9, 0_f32)
  @field = Array(Float32).new(TOKENS * 6, 0_f32)

  def initialize(student_path : String, field_path : String)
    @student = SceneSearchStudent.new(student_path)
    bytes = File.read(field_path).to_slice
    count = SHAPES.sum { |o, i, k| o * i * k * k + o }
    raise ArgumentError.new("invalid field weights size") unless bytes.size == 4 + count * 4
    raise ArgumentError.new("invalid field weights magic") unless bytes[0, 4] == "QCF1".to_slice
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
  end

  # The returned field belongs to this instance and is overwritten by predict.
  def predict(bytes : Bytes) : Array(Float32)
    scores = @student.predict(bytes)
    TOKENS.times do |t|
      norm2 = 0.0
      64.times do |c|
        v = decode(bytes, (t * 64 + c) * 4)
        @input[t * 68 + c] = v
        norm2 += v.to_f64 * v.to_f64
      end
      scale = 8.0 / Math.max(Math.sqrt(norm2), 1e-8)
      64.times { |c| @input[t * 68 + c] = (@input[t * 68 + c].to_f64 * scale).to_f32 }
      4.times { |c| @input[t * 68 + 64 + c] = scores[t * 4 + c] }
    end
    conv(@input, 68, 32, 1, 0, 1, @hidden)
    @hidden.map! { |v| Math.max(v, 0_f32) }
    3.times do |block|
      conv(@hidden, 32, 32, 3, block + 1, 1 << block, @delta)
      @hidden.size.times do |i|
        v = @hidden[i] + @delta[i]
        raise ArgumentError.new("non-finite field residual") unless v.finite?
        @hidden[i] = Math.max(v, 0_f32)
      end
    end
    conv(@hidden, 32, 6, 1, 4, 1, @field)
  end

  def self.points(field : Array(Float32), x : Float64, y : Float64) : Array(Array(Float64))
    raise ArgumentError.new("invalid field size") unless field.size == TOKENS * 6
    raise ArgumentError.new("invalid click") unless x.finite? && y.finite? && 0 <= x <= 191 && 0 <= y <= 191
    gx = ((x - 5.5) / 12).clamp(0.0, 15.0)
    gy = ((y - 5.5) / 12).clamp(0.0, 15.0)
    x0, y0 = gx.floor.to_i, gy.floor.to_i
    x1, y1 = Math.min(x0 + 1, 15), Math.min(y0 + 1, 15)
    fx, fy = gx - x0, gy - y0
    Array.new(3) do |landmark|
      Array.new(2) do |axis|
        c = landmark * 2 + axis
        a = field[(y0 * 16 + x0) * 6 + c].to_f64 * (1 - fx) + field[(y0 * 16 + x1) * 6 + c].to_f64 * fx
        b = field[(y1 * 16 + x0) * 6 + c].to_f64 * (1 - fx) + field[(y1 * 16 + x1) * 6 + c].to_f64 * fx
        v = (axis == 0 ? x : y) + 48 * (a * (1 - fy) + b * fy)
        raise ArgumentError.new("non-finite field sample") unless v.finite?
        v.clamp(0.0, 191.0)
      end
    end
  end

  private def decode(bytes : Bytes, offset : Int32) : Float32
    v = IO::ByteFormat::LittleEndian.decode(Float32, bytes[offset, 4])
    raise ArgumentError.new("non-finite field input or parameter") unless v.finite?
    v
  end

  private def conv(input : Array(Float32), ic : Int32, oc : Int32, k : Int32, layer : Int32, dilation : Int32, output : Array(Float32)) : Array(Float32)
    weights, bias = @layers[layer]
    width = ic * k * k
    columns = input
    if k == 3
      columns = @columns
      columns.fill(0_f32)
      TOKENS.times do |t|
        y, x = t // 16, t % 16
        3.times do |ky|
          sy = y + (ky - 1) * dilation
          next unless 0 <= sy < 16
          3.times do |kx|
            sx = x + (kx - 1) * dilation
            next unless 0 <= sx < 16
            ic.times do |c|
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
      raise NotImplementedError.new("scene field requires macOS Accelerate")
    {% end %}
    output.size.times do |i|
      v = output[i] + bias[i % oc]
      raise ArgumentError.new("non-finite field convolution") unless v.finite?
      output[i] = v
    end
    output
  end
end
