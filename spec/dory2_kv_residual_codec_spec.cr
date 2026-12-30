require "spec"
require "../scripts/dory2_reference/kv_residual_codec"

private def residual_mse(decoded : Array(Float32), source : Array(Float32)) : Float64
  decoded.each_with_index.sum(0.0_f64) do |value, i|
    delta = value.to_f64 - source[i].to_f64
    delta * delta
  end / source.size
end

describe Dory2Reference::KVResidualCodec do
  codec = Dory2Reference::KVResidualCodec
  half = ML::GGUF::Inkling2ColdP4Codec
  reference = Dory2Reference::QBitReconstruction
  gaussian = ML::GGUF::QwenQBitGaussianCodec

  it "round-trips native refined P8 compact bytes" do
    source = Array(UInt16).new(2 * 128) do |i|
      channel = i % 128
      value = if i < 128
                (((channel * 13) % 47) - 23).to_f32 / 19.0_f32
              else
                (((channel * 29) % 61) - 30).to_f32 / 23.0_f32
              end
      reference.round_f16(value)
    end
    encoded = codec.encode_p8(Slice.new(source.to_unsafe, source.size))
    encoded.compact.should be_true
    encoded.packed.size.should eq(2 * ML::Dory2::Metal::P8Codec::COMPACT_HEAD_BYTES)
    codec.decode_p8(encoded.packed, compact: true).should eq(encoded.decoded)

    expected = source.dup
    reference.reconstruct!(Slice.new(expected.to_unsafe, expected.size), 1, 2, 0, 2, 8,
      keep_outliers: true, refine: true)
    encoded.decoded.should eq(expected)
  end

  it "promotes an entire cold slot to wide P8 when one head needs more than four tails" do
    source = Array(UInt16).new(2 * 128, 0_u16)
    (0...6).each do |i|
      source[i * 17] = reference.round_f16(i.even? ? 100.0_f32 : -100.0_f32)
    end
    (128...256).each { |i| source[i] = reference.round_f16((i % 11).to_f32 / 7.0_f32) }
    encoded = codec.encode_p8(Slice.new(source.to_unsafe, source.size))
    encoded.compact.should be_false
    encoded.packed.size.should eq(2 * ML::Dory2::Metal::P8Codec::HEAD_BYTES)
    encoded.exception_count.should be >= 6
    codec.decode_p8(encoded.packed, compact: false).should eq(encoded.decoded)

    expected = source.dup
    reference.reconstruct!(Slice.new(expected.to_unsafe, expected.size), 1, 2, 0, 2, 8,
      keep_outliers: true, refine: true)
    encoded.decoded.should eq(expected)
  end

  it "uses canonical QBit P4 levels and conditional-normal P2/P3 prefixes" do
    p2 = codec.levels(2)
    p3 = codec.levels(3)
    p4 = codec.levels(4)
    p2.size.should eq(256)
    p3.size.should eq(256)
    p4.size.should eq(256)

    p2[0, 64].all? { |value| value == p2[0] }.should be_true
    p2[64, 64].all? { |value| value == p2[64] }.should be_true
    p3[0, 32].all? { |value| value == p3[0] }.should be_true
    p3[32, 32].all? { |value| value == p3[32] }.should be_true
    128.times do |raw|
      p2[255 - raw].should eq(-p2[raw])
      p3[255 - raw].should eq(-p3[raw])
      p4[raw].unsafe_as(UInt32).should eq(gaussian.reconstruct_raw_code(raw.to_u8, 4).unsafe_as(UInt32))
    end
    p2[0].should be < p2[64]
    p3[0].should be < p3[32]
    p3[32].should be < p3[64]

    boundaries = gaussian.raw_code_boundaries
    expected_p2_inner = begin
      upper = boundaries[63].to_f64
      phi_zero = 1.0 / Math.sqrt(2.0 * Math::PI)
      phi_upper = Math.exp(-0.5 * upper * upper) / Math.sqrt(2.0 * Math::PI)
      cdf_upper = 0.5 * (1.0 + Math.erf(upper / Math.sqrt(2.0)))
      ((phi_zero - phi_upper) / (cdf_upper - 0.5)).to_f32
    end
    p2[0].should be_close(expected_p2_inner, 0.000001_f32)
  end

  it "packs and decodes P2, P3, and P4 residual heads with real fixed byte costs" do
    source = Array(Float32).new(2 * 128) do |i|
      channel = i % 128
      head = i // 128
      regular = (((channel * 17) % 37) - 18).to_f32 / 8.0_f32
      value = head == 0 ? regular : regular * 0.5_f32
      value += 11.0_f32 if channel == 31
      value -= 7.0_f32 if channel == 95
      value
    end

    {2, 3, 4}.each do |precision|
      plain = codec.encode_residual(Slice.new(source.to_unsafe, source.size), precision)
      refined = codec.encode_residual(Slice.new(source.to_unsafe, source.size), precision,
        exceptions_per_head: 4)
      plain.packed.size.should eq(2 * (8 + 16 * precision))
      refined.packed.size.should eq(2 * (8 + 16 * precision + 3 * 4))
      canonical = gaussian.encode(source[0, 128], 128, 4)
      plain.packed[0, 8 + 16 * precision].should eq(canonical.payload[0, 8 + 16 * precision])
      refined.decoded.should eq(codec.decode_residual(refined.packed, source.size.to_i32, precision,
        exceptions_per_head: 4))
      residual_mse(refined.decoded, source).should be < residual_mse(plain.decoded, source)
    end
  end

  it "supports 0, 4, 16, and larger fixed exception budgets through 120 per head" do
    source = Array(Float32).new(128) do |channel|
      (((channel * 31) % 127) - 63).to_f32 / 16.0_f32
    end
    {0, 4, 16, 32, 64, 96, 120}.each do |exceptions|
      encoded = codec.encode_residual(Slice.new(source.to_unsafe, source.size), 2,
        exceptions_per_head: exceptions)
      encoded.packed.size.should eq(8 + 16 * 2 + 3 * exceptions)
      encoded.exceptions_per_head.should eq(exceptions)
      codec.decode_residual(encoded.packed, 128, 2, exceptions_per_head: exceptions).should eq(encoded.decoded)
    end
  end

  it "rejects malformed P8 and residual shapes, moments, and exception records" do
    expect_raises(ArgumentError) { codec.decode_p8(Bytes.new(143), compact: true) }
    expect_raises(ArgumentError) { codec.encode_residual(Slice(Float32).empty, 1) }
    expect_raises(ArgumentError) { codec.encode_residual(Slice(Float32).new(127, 0.0_f32), 2) }
    expect_raises(ArgumentError) do
      codec.encode_residual(Slice(Float32).new(128, 0.0_f32), 2, exceptions_per_head: 121)
    end

    source = Array(Float32).new(128) { |i| (i % 9).to_f32 }
    encoded = codec.encode_residual(Slice.new(source.to_unsafe, source.size), 2,
      exceptions_per_head: 2)
    malformed = encoded.packed.dup
    exception_offset = 8 + 2 * 16
    malformed[exception_offset + 3] = malformed[exception_offset]
    expect_raises(ArgumentError, /exception list/) do
      codec.decode_residual(malformed, 128, 2, exceptions_per_head: 2)
    end
  end
end
