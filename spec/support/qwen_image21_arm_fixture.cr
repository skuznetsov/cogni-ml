# A tapered sleeve, a hand and a bent knee in an asymmetric silhouette.
module ArmFixture
  extend self

  def mask(shift = 0, rise = 0, mirror = false, joint = 118)
    Bytes.new(192*192) do |i|
      x = (mirror ? 191 - i % 192 : i % 192) - shift
      y = i // 192 - rise
      body = x.in?(38...93) && y.in?(30...161)
      knee = x.in?(93...133) && y.in?(114...161)
      bottom = x < joint ? 100 - (joint - x)//4 : 100 - (x - joint)*2//5
      top = 61 + (x - 93)//4
      sleeve = x.in?(93...153) && y.in?(top...bottom)
      (body || knee || sleeve) ? 255_u8 : 0_u8
    end
  end

  def apply(pixels)
    mask.each_with_index { |a, i| pixels[4*i + 3] = a }
  end
end
