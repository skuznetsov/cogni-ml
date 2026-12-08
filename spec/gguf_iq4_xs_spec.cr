require "./spec_helper"
require "../src/ml/formats/gguf/reader"

private IQ4_XS_TEST_VALUES = [
  -127_i8, -104_i8, -83_i8, -65_i8, -49_i8, -35_i8, -22_i8, -10_i8,
  1_i8, 13_i8, 25_i8, 38_i8, 53_i8, 69_i8, 89_i8, 113_i8,
]

private def iq4_xs_test_block(d_bits : UInt16, group_scales : Array(Int32)) : Bytes
  raise ArgumentError.new("IQ4_XS fixture requires eight group scales") unless group_scales.size == 8

  block = Bytes.new(136, 0_u8)
  block[0] = (d_bits & 0x00ff).to_u8
  block[1] = (d_bits >> 8).to_u8

  scales_h = 0_u16
  8.times do |group|
    encoded_scale = (group_scales[group] + 32).to_u8
    low_shift = (group % 2) * 4
    block[4 + group // 2] |= (encoded_scale & 0x0f) << low_shift
    scales_h |= (((encoded_scale >> 4) & 0x03).to_u16) << (group * 2)

    # Each byte exercises a different low nibble and the reverse high-nibble order.
    16.times do |index|
      block[8 + group * 16 + index] = (index | ((15 - index) << 4)).to_u8
    end
  end
  block[2] = (scales_h & 0x00ff).to_u8
  block[3] = (scales_h >> 8).to_u8
  block
end

private def iq4_xs_reference_block(d : Float32, group_scales : Array(Int32)) : Array(Float32)
  result = Array(Float32).new(256, 0.0_f32)
  group_scales.each_with_index do |scale, group|
    group_scale = d * scale.to_f32
    16.times do |index|
      result[group * 32 + index] = group_scale * IQ4_XS_TEST_VALUES[index].to_f32
      result[group * 32 + 16 + index] = group_scale * IQ4_XS_TEST_VALUES[15 - index].to_f32
    end
  end
  result
end

describe ML::GGUF::Dequant do
  it "matches IQ4_XS group scales and nibble order across adjacent blocks" do
    first_scales = [-3, -1, 0, 1, 2, 17, 31, -32]
    second_scales = [4, -5, 7, -8, 9, -10, 11, -12]
    first = iq4_xs_test_block(0x3800_u16, first_scales)   # 0.5
    second = iq4_xs_test_block(0x3400_u16, second_scales) # 0.25
    data = Bytes.new(first.size + second.size, 0_u8)
    first.size.times do |index|
      data[index] = first[index]
      data[first.size + index] = second[index]
    end

    expected = iq4_xs_reference_block(0.5_f32, first_scales) +
               iq4_xs_reference_block(0.25_f32, second_scales)

    ML::GGUF::Dequant.dequantize(data, ML::GGUF::TensorType::IQ4_XS, 512).should eq(expected)
    # The last value of block 0 and first value of block 1 have different d/scales.
    expected[255].should eq(2032.0_f32)
    expected[256].should eq(-127.0_f32)
  end

  it "rejects incomplete IQ4_XS blocks and truncated block bytes" do
    expect_raises(ArgumentError, /multiple of 256/) do
      ML::GGUF::Dequant.dequantize_iq4_xs(Bytes.new(136, 0_u8), 255)
    end

    expect_raises(ArgumentError, /requires 136 bytes/) do
      ML::GGUF::Dequant.dequantize_iq4_xs(Bytes.new(135, 0_u8), 256)
    end
  end
end
