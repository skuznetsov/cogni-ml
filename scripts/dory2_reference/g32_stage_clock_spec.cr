require "spec"
require "./g32_stage_clock"

private alias StageClock = Dory2Reference::G32::StageClock

describe StageClock do
  it "uses paired differences with arbitrary epochs and non-unit tick duration" do
    a = StageClock::Anchor.new(100_u64, 21_u64, 1000_i64, 1200_i64)
    b = StageClock::Anchor.new(2000100_u64, 800021_u64, 2001000_i64, 2001300_i64)
    StageClock.ns_per_tick(a, b).should eq(2.5)
    StageClock.check_duration!(800000_u64, 2.5, 0.002)
  end

  it "rejects absent, reversed or uncalibrated anchors" do
    a = StageClock::Anchor.new(100_u64, 21_u64, 1000_i64, 1200_i64)
    [
      StageClock::Anchor.new(100_u64, 40_u64, 2001000_i64, 2001300_i64),
      StageClock::Anchor.new(2000100_u64, 21_u64, 2001000_i64, 2001300_i64),
      StageClock::Anchor.new(2000100_u64, 0_u64, 2001000_i64, 2001300_i64),
      StageClock::Anchor.new(2000100_u64, 40_u64, 2100_i64, 2300_i64),
      StageClock::Anchor.new(2000100_u64, 40_u64, 2001300_i64, 2001000_i64),
    ].each do |b|
      expect_raises(ArgumentError) { StageClock.ns_per_tick(a, b) }
    end
  end

  it "rejects empty samples and serial passes longer than their parent" do
    expect_raises(ArgumentError) { StageClock.check_duration!(0_u64, 1.0, 0.002) }
    expect_raises(ArgumentError) { StageClock.check_duration!(810000_u64, 2.5, 0.002) }
    expect_raises(ArgumentError) { StageClock.check_duration!(1_u64, Float64::NAN, 0.002) }
  end
end
