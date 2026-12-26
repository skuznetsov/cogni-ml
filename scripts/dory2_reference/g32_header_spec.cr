require "spec"
require "./g32_trial"

describe Dory2Reference::G32::Header do
  it "accepts native headers with arbitrary scale codes" do
    raw = Bytes.new(144, 0_u8)
    raw[4] = 63_u8
    Dory2Reference::G32::Header.validate!(raw)
  end

  it "rejects nonfinite half scales and incomplete blocks" do
    raw = Bytes.new(144, 0_u8)
    raw[1] = 0x7c_u8
    expect_raises(Exception) { Dory2Reference::G32::Header.validate!(raw) }
    raw[1] = 0_u8
    raw[3] = 0xfc_u8
    expect_raises(Exception) { Dory2Reference::G32::Header.validate!(raw) }
    expect_raises(Exception) { Dory2Reference::G32::Header.validate!(raw[0, 143]) }
  end

  it "requires a positive scale and valid Gaussian groups on tagged blocks" do
    raw = Bytes.new(144, 0_u8)
    raw[1] = 0x80_u8
    expect_raises(Exception) { Dory2Reference::G32::Header.validate!(raw) }
    raw[0] = 1_u8
    expect_raises(Exception) { Dory2Reference::G32::Header.validate!(raw) }
    4.times { |g| raw[8 + g] = 1_u8 }
    4.times { |g| raw[12 + g] = 0x10_u8 }
    Dory2Reference::G32::Header.validate!(raw)
    4.times { |g| raw[4 + g] = 8_u8; raw[12 + g] = 8_u8 }
    expect_raises(Exception) { Dory2Reference::G32::Header.validate!(raw) }
  end
end
