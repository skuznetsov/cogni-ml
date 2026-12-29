require "spec"

# Independent CPU oracle for the packed three-stream Q6 transform used by the
# Metal dot path. The oracle starts from four original 6-bit codes per lane.
private def packed_q6_words(codes : Array(Array(UInt8))) : Tuple(UInt32, UInt32, UInt32)
  a = 0_u32
  b = 0_u32
  h = 0_u32
  4.times do |lane|
    q0 = codes[lane][0].to_u32
    q1 = codes[lane][1].to_u32
    q2 = codes[lane][2].to_u32
    q3 = codes[lane][3].to_u32
    shift = 8 * lane
    a |= ((q0 & 0x0f_u32) | ((q2 & 0x0f_u32) << 4)) << shift
    b |= ((q1 & 0x0f_u32) | ((q3 & 0x0f_u32) << 4)) << shift
    h |= (((q0 >> 4) & 3_u32) | (((q1 >> 4) & 3_u32) << 2) |
          (((q2 >> 4) & 3_u32) << 4) | (((q3 >> 4) & 3_u32) << 6)) << shift
  end
  {a, b, h}
end

private def packed_q6_sums(a : UInt32, b : UInt32, h : UInt32, x : Array(Float32)) : Array(Float32)
  streams = {
    (a & 0x0f0f0f0f_u32) | ((h & 0x03030303_u32) << 4),
    (b & 0x0f0f0f0f_u32) | ((h & 0x0c0c0c0c_u32) << 2),
    ((a >> 4) & 0x0f0f0f0f_u32) | (h & 0x30303030_u32),
    ((b >> 4) & 0x0f0f0f0f_u32) | ((h & 0xc0c0c0c0_u32) >> 2),
  }.map { |codes| (codes + 0x60606060_u32) ^ 0x80808080_u32 }
  sums = Array(Float32).new(4, 0.0_f32)
  4.times do |lane|
    4.times do |component|
      code = signed_q6_scale(streams[component] >> (8 * lane))
      sums[component] += x[4 * lane + component] * code.to_f32
    end
  end
  sums
end

private def source_q6_sums(codes : Array(Array(UInt8)), x : Array(Float32)) : Array(Float32)
  sums = Array(Float32).new(4, 0.0_f32)
  4.times do |lane|
    4.times do |component|
      centered = codes[lane][component].to_i32 - 32
      sums[component] = (sums[component] + x[4 * lane + component] * centered.to_f32).to_f32
    end
  end
  sums
end

private def signed_q6_scale(byte : UInt32) : Int32
  value = (byte & 0xff_u32).to_i32
  value >= 128 ? value - 256 : value
end

private def q6_scales(bytes : Array(UInt8), ip : Int32, il : Int32, packed : Bool) : Array(Int32)
  base = ip * 8
  odd = il >= 4 ? 1 : 0
  Array(Int32).new(4) do |component|
    if packed
      # Model four halfword loads followed by low/high-byte selection.
      word = bytes[base + 2 * component].to_u32 |
             (bytes[base + 2 * component + 1].to_u32 << 8)
      signed_q6_scale(word >> (odd * 8))
    else
      signed_q6_scale(bytes[base + odd + 2 * component].to_u32)
    end
  end
end

private def q6_scaled_dot(sums : Array(Float32), scales : Array(Int32), d : Float32) : Float32
  inner = (sums[0] * scales[0]).to_f32
  inner = (inner + sums[1] * scales[1]).to_f32
  inner = (inner + sums[2] * scales[2]).to_f32
  inner = (inner + sums[3] * scales[3]).to_f32
  (d * inner).to_f32
end

private def reassociated_q6_component(codes : Array(Array(UInt8)), x : Array(Float32), component : Int32) : Float32
  raw_dot = 0.0_f32
  x_sum = 0.0_f32
  4.times do |lane|
    value = x[4 * lane + component]
    raw_dot = (raw_dot + value * codes[lane][component].to_f32).to_f32
    x_sum = (x_sum + value).to_f32
  end
  (raw_dot - 32.0_f32 * x_sum).to_f32
end

describe "Dory2 exact packed Q6 dot" do
  it "preserves every six-bit code in each of the four packed fields" do
    x = Array(Float32).new(16) { |i| ((i * 17 % 31) - 15).to_f32 / 8.0_f32 }
    4.times do |lane|
      4.times do |component|
        64.times do |code|
          codes = Array(Array(UInt8)).new(4) { Array(UInt8).new(4, 32_u8) }
          4.times do |l|
            4.times do |c|
              codes[l][c] = ((l * 19 + c * 11 + 7) % 64).to_u8
            end
          end
          codes[lane][component] = code.to_u8
          a, b, h = packed_q6_words(codes)
          actual = packed_q6_sums(a, b, h, x)
          expected = source_q6_sums(codes, x)
          4.times { |c| actual[c].unsafe_as(UInt32).should eq(expected[c].unsafe_as(UInt32)) }
        end
      end
    end
  end

  it "matches the source-code oracle and both scale readers used by plain and packed aliases" do
    256.times do |sample|
      codes = Array(Array(UInt8)).new(4) do |lane|
        Array(UInt8).new(4) { |component| ((sample * 37 + lane * 19 + component * 11) % 64).to_u8 }
      end
      x = Array(Float32).new(16) { |i| (((sample * 13 + i * 37) % 101) - 50).to_f32 / 16.0_f32 }
      scales = Array(UInt8).new(16) { |i| ((sample * 29 + i * 71) % 256).to_u8 }
      a, b, h = packed_q6_words(codes)
      actual = packed_q6_sums(a, b, h, x)
      expected = source_q6_sums(codes, x)
      4.times { |c| actual[c].unsafe_as(UInt32).should eq(expected[c].unsafe_as(UInt32)) }
      2.times do |ip|
        8.times do |il|
          plain = q6_scales(scales, ip, il, false)
          packed = q6_scales(scales, ip, il, true)
          plain.should eq(packed)
          q6_scaled_dot(actual, plain, 0.5_f32).unsafe_as(UInt32).should eq(
            q6_scaled_dot(expected, packed, 0.5_f32).unsafe_as(UInt32))
        end
      end
    end
  end

  it "rejects zero-point reassociation on a cancellation-sensitive input" do
    codes = Array(Array(UInt8)).new(4) { Array(UInt8).new(4, 32_u8) }
    {0_u8, 9_u8, 0_u8, 0_u8}.each_with_index { |code, lane| codes[lane][0] = code }
    x = Array(Float32).new(16, 0.0_f32)
    x[0] = 2.0_f32 ** -20
    x[4] = 2.0_f32 ** -40
    x[8] = -(2.0_f32 ** -20)
    x[12] = 2.0_f32 ** -41

    a, b, h = packed_q6_words(codes)
    exact = packed_q6_sums(a, b, h, x)[0]
    source = source_q6_sums(codes, x)[0]
    reassociated = reassociated_q6_component(codes, x, 0)
    exact.unsafe_as(UInt32).should eq(source.unsafe_as(UInt32))
    exact.unsafe_as(UInt32).should_not eq(reassociated.unsafe_as(UInt32))
  end
end
