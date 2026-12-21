require "./scene_search_student"

# Token major convolution using PyTorch OIHW weights and zero padding.
module SceneConvolution
  TOKENS = 256

  def self.conv(input : Array(Float32), ic : Int32, oc : Int32, k : Int32, parameters : Tuple(Array(Float32), Array(Float32)), dilation : Int32, output : Array(Float32), scratch : Array(Float32)) : Array(Float32)
    weights, bias = parameters
    width = ic * k * k
    unless (k == 1 || k == 3) && dilation > 0 && ic > 0 && oc > 0 &&
           input.size == TOKENS * ic && output.size == TOKENS * oc &&
           weights.size == width * oc && bias.size == oc && (k == 1 || scratch.size >= TOKENS * width)
      raise ArgumentError.new("invalid scene convolution shape")
    end
    columns = input
    if k == 3
      columns = scratch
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
      raise NotImplementedError.new("scene convolution requires macOS Accelerate")
    {% end %}
    output.size.times do |i|
      v = output[i] + bias[i % oc]
      raise ArgumentError.new("non-finite field convolution") unless v.finite?
      output[i] = v
    end
    output
  end
end
