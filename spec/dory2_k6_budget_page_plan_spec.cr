require "spec"
require "../src/ml/models/dory2/metal/k6_page_plan"
require "../scripts/dory2_reference/k6_budget_page_plan"

private alias PageSwap = ML::Dory2::Metal::K6BudgetPagePlan
private alias PageQuota = ML::Dory2::Metal::K6PagePlan

describe PageSwap do
  it "preserves exact positions and evicts only the least valuable outside donors" do
    plan = PageQuota.new(512, 1600, "k46")
    scores = Array.new(9) do
      Array.new(64) do |i|
        i == 3 ? {101_f32, 100_f32} : {i.to_f32, 0_f32}
      end
    end
    original = scores.map_with_index { |row, slot| plan.select(slot, row) }
    before = original.map(&.dup)
    result = PageSwap.sweep(512, original, scores, 0)
    original.should eq(before)
    result[:swaps].should eq(7 * 9)
    result[:target_four].should eq(0)
    result[:modes].each_with_index do |row, slot|
      row.sort.should eq(original[slot].sort)
      row.first(8).should eq([6_u8, 6_u8, 6_u8, 16_u8, 6_u8, 6_u8, 6_u8, 6_u8])
      row[8...60].all?(4_u8).should be_true
      row.last(4).all?(6_u8).should be_true
    end
    PageSwap.sweep(512, original, scores, 7)[:swaps].should eq(0)
    original.should eq(before)
    expect_raises(ArgumentError) { PageSwap.sweep(512, original, scores, 8) }
    expect_raises(ArgumentError) { PageSwap.sweep(512, original.first(8), scores, 0) }
  end

  it "chooses the highest-gain target first and breaks equal gains by index" do
    # Two time pages with only four six-bit entries per visit.
    plan = PageQuota.new(65, 1153, "k46")
    plan.six.should eq(4)
    scores = Array.new(9) do
      Array.new(16) { |i| {i == 7 ? 2_f32 : (i >= 8 ? 10_f32 : 1_f32), 0_f32} }
    end
    original = scores.map_with_index { |row, slot| plan.select(slot, row) }
    result = PageSwap.sweep(65, original, scores, 0)
    result[:swaps].should eq(36)
    result[:target_four].should eq(36)
    result[:modes].each do |row|
      row.first(8).should eq([6_u8, 6_u8, 6_u8, 4_u8, 4_u8, 4_u8, 4_u8, 6_u8])
      row.last(8).all?(4_u8).should be_true
    end
  end
end
