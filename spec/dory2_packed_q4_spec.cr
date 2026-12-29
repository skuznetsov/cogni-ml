require "spec"

# Independent scalar oracle for the packed Q4_K dot's four code streams.
# The reference first materializes each stream across the four 16-bit words;
# the candidate reads byte pairs and updates a float4-shaped
# accumulator in the same per-component order.
private def packed_q4_reference(bits : UInt64, y : Array(Float32)) : Array(Float32)
  words = Array(UInt16).new(4) do |i|
    ((bits >> (16 * i)) & 0xffff_u64).to_u16
  end
  streams = Array(Array(Float32)).new(4) { Array(Float32).new(4, 0_f32) }
  words.each_with_index do |word, i|
    streams[0][i] = (word & 0x000f_u16).to_f32
    streams[1][i] = (word & 0x0f00_u16).to_f32
    streams[2][i] = (word & 0x00f0_u16).to_f32
    streams[3][i] = (word & 0xf000_u16).to_f32
  end

  acc = Array(Float32).new(4, 0_f32)
  4.times do |i|
    acc[0] = acc[0] + y[2 * i] * streams[0][i]
    acc[1] = acc[1] + y[2 * i + 1] * streams[1][i]
    acc[2] = acc[2] + y[2 * i + 8] * streams[2][i]
    acc[3] = acc[3] + y[2 * i + 9] * streams[3][i]
  end
  acc
end

private def packed_q4_streamed(bits : UInt64, y : Array(Float32), damage_high : Bool = false) : Array(Float32)
  bytes = Array(UInt8).new(8) { |i| ((bits >> (8 * i)) & 0xff_u64).to_u8 }
  acc = Array(Float32).new(4, 0_f32)
  4.times do |i|
    a, b = bytes[2 * i], bytes[2 * i + 1]
    q = {
      (a & 0x0f).to_f32,
      (b & 0x0f).to_f32,
      (a & 0xf0).to_f32,
      (b & (damage_high ? 0x0f : 0xf0)).to_f32,
    }
    activations = {y[2 * i], y[2 * i + 1], y[2 * i + 8], y[2 * i + 9]}
    4.times do |component|
      acc[component] = acc[component] + activations[component] * q[component]
    end
  end
  acc[1] *= 256_f32
  acc[3] *= 256_f32
  acc
end

private def float32_bits(values : Array(Float32)) : Array(UInt32)
  values.map { |value| value.unsafe_as(UInt32) }
end

describe "Dory2 packed Q4_K dot candidate" do
  it "retains all four nibble streams and the FP32 accumulation order" do
    y = Array(Float32).new(16) do |i|
      ((i % 7) - 3).to_f32 * 0.03125_f32 + (i.to_f32 * 0.0009765625_f32)
    end
    65_536.times do |word|
      packed = 4.times.reduce(0_u64) do |bits, i|
        bits | (word.to_u64 << (16 * i))
      end
      float32_bits(packed_q4_streamed(packed, y)).should eq(float32_bits(packed_q4_reference(packed, y)))
    end
  end

  it "matches seeded asymmetric words and cancellation-heavy activations" do
    random = Random.new(0x4d_51_34)
    5_000.times do |case_index|
      bits = random.rand(UInt64::MAX)
      y = Array(Float32).new(16) do |i|
        sign = (case_index + i).even? ? 1_f32 : -1_f32
        magnitude = random.rand(0.0001_f32..10.0_f32)
        sign * magnitude
      end
      float32_bits(packed_q4_streamed(bits, y)).should eq(float32_bits(packed_q4_reference(bits, y)))
    end
  end

  it "rejects a damaged high-nibble extraction in the independent oracle" do
    bits = 0xf000_u64
    y = Array(Float32).new(16, 0_f32)
    y[9] = 1_f32
    float32_bits(packed_q4_streamed(bits, y, damage_high: true)).should_not eq(
      float32_bits(packed_q4_reference(bits, y))
    )
  end

  it "keeps the specialization opt-in in the shared native Q4_K source" do
    source = File.read("src/ml/metal/kernels/shared/gemm_q4k.metal")
    packed_start = source.index("#ifdef DORY2_PACKED_Q4").not_nil!
    fallback_start = source.index("#else", packed_start).not_nil!
    fallback_end = source.index("#endif", fallback_start).not_nil!
    candidate = source[packed_start...fallback_start]
    fallback = source[fallback_start...fallback_end]
    candidate.should contain("acc.yw *= 256.f")
    fallback.should contain("as_type<ushort4>(bits & 0x000f000fu)")

    dory = File.read("src/ml/metal/kernels/dory2/gdp_q4_decode.metal")
    dory.should contain("DORY2_PACKED_Q4")
    dory.should contain("DORY2_REUSE_Q4")
  end
end
