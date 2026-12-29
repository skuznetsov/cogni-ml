require "spec"
require "./g32_sources"

private SIX_TRIO_ENABLED = {{ flag?(:dory2_six_trio) }}
private SIX_TRIO_GROUPS  = Dory2Reference::G32::Sources::SIX_THREADS // 32

describe "G32 Six Trio scheduling" do
  it "selects Trio only for the opt-in Six source and sets its launch width" do
    source = Dory2Reference::G32::Sources::SIX
    tag = "#define DORY2_G32_SIX_TRIO 1"
    source.includes?(tag).should eq(SIX_TRIO_ENABLED)
    source.should contain("kernel void dory2_g32_six_up")
    Dory2Reference::G32::Sources::SIX_THREADS.should eq(SIX_TRIO_ENABLED ? 96 : 64)
    SIX_TRIO_GROUPS.should eq(SIX_TRIO_ENABLED ? 3 : 2)
    Dory2Reference::G32::Sources::STRIPE.should_not contain(tag)
    Dory2Reference::G32::Sources::TRANSITION.should_not contain(tag)
    Dory2Reference::G32::Sources::DIRECT.should_not contain(tag)
    Dory2Reference::G32::Sources::DENSE.should_not contain(tag)
  end

  it "assigns every production row once and detects the old two-SIMD stride" do
    rows = 12_288
    groups = rows // SIX_TRIO_GROUPS
    groups.should eq(SIX_TRIO_ENABLED ? 4096 : 6144)
    visits = Array(Int32).new(rows, 0)
    groups.times do |group|
      SIX_TRIO_GROUPS.times { |simd| visits[group * SIX_TRIO_GROUPS + simd] += 1 }
    end
    visits.all? { |count| count == 1 }.should be_true

    wrong = Array(Int32).new(rows, 0)
    (rows // 3).times do |group|
      3.times { |simd| wrong[group * 2 + simd] += 1 }
    end
    wrong.should contain(0)
    wrong.should contain(2)
  end
end
