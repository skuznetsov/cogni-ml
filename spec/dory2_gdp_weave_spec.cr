require "spec"

# Logical IDs 0...1536 are V tiles. The remaining 1,376 tiles cover the
# five Q4 projections. dory2_q4_schedule_spec checks physical row ownership.
private def dory2_weave_slot(slot : Int32) : Int32
  return slot - 1376 if slot >= 2752
  slot // 2 + (slot % 2) * 1536
end

describe "Dory2 mixed GDP tile order" do
  it "interleaves complete V and Q4 tiles before the V tail" do
    order = (0...2912).map { |slot| dory2_weave_slot(slot) }
    order.sort.should eq((0...2912).to_a)
    order.first(4).should eq([0, 1536, 1, 1537])
    order[2750, 4].should eq([1375, 2911, 1376, 1377])
    order.last(160).should eq((1376...1536).to_a)
  end

  it "keeps Q4 tiles in projection order across the narrow alpha and beta boundaries" do
    suffix = (0...1376).map { |i| dory2_weave_slot(i * 2 + 1) - 1536 }
    first = 0
    [1536, 512, 3072, 96, 288].each do |count|
      tiles = suffix[first // 4, count // 4]
      tiles.first.should eq(first // 4)
      tiles.last.should eq((first + count) // 4 - 1)
      first += count
    end
    (suffix.size * 4).should eq(first)
  end

  it "assigns each logical tile to SIMD indices zero and one exactly once" do
    owners = Array(Tuple(Int32, Int32)).new
    1456.times do |group|
      4.times { |simd| owners << {dory2_weave_slot(group * 2 + (simd >> 1)), simd & 1} }
    end
    owners.sort.should eq((0...5824).map { |i| {i // 2, i % 2} })
  end

  it "places two V tiles in each of the last 80 paired groups" do
    pairs = (0...1456).map { |g| {dory2_weave_slot(2 * g), dory2_weave_slot(2 * g + 1)} }
    pairs.first(1376).all? { |a, b| a < 1536 && b >= 1536 }.should be_true
    pairs.last(80).all? { |a, b| a < 1536 && b == a + 1 }.should be_true
    pairs.last.should eq({1534, 1535})
  end

  it "detects duplicate owners if the tail restarts at V tile zero" do
    broken = (0...2912).map { |i| i < 2752 ? dory2_weave_slot(i) : i - 2752 }
    broken.uniq.size.should eq(2912 - 160)
    broken.should_not contain(1535)
  end
end
