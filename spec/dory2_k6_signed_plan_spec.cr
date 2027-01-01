require "spec"
require "../src/ml/models/dory2/metal/k6_signed_plan"

private alias SignedPlan = ML::Dory2::Metal::K6SignedPlan
private alias SignedSwap = ML::Dory2::Metal::K6SignedSwap

describe SignedPlan do
  it "protects the first eight entries, alternates visits, and applies disjoint swaps" do
    early = Array(Array(UInt8)).new(9) { Array.new(32_640, 4_u8) }
    late = early.map(&.dup)
    9.times do |visit|
      # The first page participates in a three-cycle crossing its boundary.
      # Its entries must never be pulled into an eligible pair.
      early[visit][8] = 6_u8
      early[visit][9] = 16_u8
      late[visit][7] = 6_u8
      late[visit][8] = 16_u8
      late[visit][9] = 4_u8

      # This is the lowest eligible reciprocal pair for each visit.
      early[visit][11] = 6_u8
      late[visit][10] = 6_u8
      late[visit][11] = 4_u8
    end

    swaps = SignedPlan.swaps(early, late)
    swaps.should eq([
      SignedSwap.new(0, 10, 11),
      SignedSwap.new(8, 10, 11),
      SignedSwap.new(1, 10, 11),
      SignedSwap.new(7, 10, 11),
    ])

    selected = SignedPlan.apply(early, swaps, 0b0101)
    selected[0][10..11].should eq([6_u8, 4_u8])
    selected[1][10..11].should eq([6_u8, 4_u8])
    selected[7][10..11].should eq([4_u8, 6_u8])
    selected[8][10..11].should eq([4_u8, 6_u8])
    selected[0][0...8].should eq(early[0][0...8])
    {4_u8, 6_u8, 16_u8}.each do |mode|
      selected.each_with_index do |visit, index|
        visit.count(mode).should eq(early[index].count(mode))
      end
    end
    early[0][10..11].should eq([4_u8, 6_u8])

    SignedPlan.swaps(early, early.map(&.dup)).should be_empty
    SignedPlan.apply(early, swaps, 0).should eq(early)
  end

  it "pairs reciprocal transitions without quadratic candidate enumeration" do
    early = Array(Array(UInt8)).new(9) { Array.new(32_640, 4_u8) }
    late = early.map(&.dup)
    # Four disjoint reciprocal pairs in visit 0; only the lowest two are used
    # before the next visit receives its first pair.
    {8, 10, 12, 14}.each { |index| early[0][index] = 6_u8 }
    {9, 11, 13, 15}.each { |index| late[0][index] = 6_u8 }
    {8, 10, 12, 14}.each { |index| late[0][index] = 4_u8 }
    {9, 11, 13, 15}.each { |index| early[0][index] = 4_u8 }
    early[8][20] = 6_u8
    late[8][21] = 6_u8
    late[8][20] = 4_u8
    early[8][21] = 4_u8

    SignedPlan.swaps(early, late).should eq([
      SignedSwap.new(0, 8, 9),
      SignedSwap.new(8, 20, 21),
      SignedSwap.new(0, 10, 11),
      SignedSwap.new(0, 12, 13),
    ])
  end

  it "rejects malformed maps, masks, and overlapping or protected swaps" do
    early = Array(Array(UInt8)).new(9) { Array.new(12, 4_u8) }
    late = early.map(&.dup)
    early[0][8], early[0][9] = 4_u8, 6_u8
    late[0][8], late[0][9] = 6_u8, 4_u8
    swaps = [SignedSwap.new(0, 8, 9)]

    expect_raises(ArgumentError) { SignedPlan.swaps(early, late.first(8)) }
    bad_mode = late.map(&.dup)
    bad_mode[0][0] = 5_u8
    expect_raises(ArgumentError) { SignedPlan.swaps(early, bad_mode) }
    bad_counts = late.map(&.dup)
    bad_counts[0][10] = 6_u8
    expect_raises(ArgumentError) { SignedPlan.swaps(early, bad_counts) }
    ragged = early.map(&.dup)
    ragged[1].pop
    expect_raises(ArgumentError) { SignedPlan.swaps(ragged, late) }

    expect_raises(ArgumentError) { SignedPlan.apply(early, swaps, -1) }
    expect_raises(ArgumentError) { SignedPlan.apply(early, swaps, 2) }
    expect_raises(ArgumentError) { SignedPlan.apply(early, [SignedSwap.new(0, 7, 9)], 1) }
    expect_raises(ArgumentError) { SignedPlan.apply(early, [SignedSwap.new(0, 9, 8)], 1) }
    expect_raises(ArgumentError) do
      SignedPlan.apply(early, [SignedSwap.new(0, 8, 9), SignedSwap.new(0, 9, 10)], 1)
    end
    expect_raises(ArgumentError) { SignedPlan.apply(early, Array.new(5) { SignedSwap.new(0, 8, 9) }, 0) }
  end

  it "uses the signed three-gap residual and deterministic proposal ties" do
    dense = [-1.0, 1.0, 0.0]
    seed = [1.0, -1.0, 0.0]
    singles = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    SignedPlan.proposal(dense, seed, singles).should eq(3)
    SignedPlan.winner(dense, seed, singles, 3, dense).should eq(3)

    tied = SignedPlan.proposal([0.0, 0.0, 0.0], [10.0, 0.0, 0.0],
      [[5.0, 0.0, 0.0], [-5.0, 0.0, 0.0]])
    tied.should eq(1)
    SignedPlan.proposal([0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
      [[2.0, 0.0, 0.0]]).should eq(0)
    SignedPlan.proposal([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [] of Array(Float64)).should eq(0)
  end

  it "uses measured outcomes to reject an additive prediction that is not realized" do
    dense = [0.0, 0.0, 0.0]
    seed = [2.0, 0.0, 0.0]
    singles = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    proposal = SignedPlan.proposal(dense, seed, singles)
    proposal.should eq(3)
    SignedPlan.winner(dense, seed, singles, proposal, [5.0, 0.0, 0.0]).should eq(1)
    SignedPlan.winner(dense, seed, singles, 0, [] of Float64).should eq(1)
  end

  it "rejects malformed signed gap vectors and proposal measurements" do
    dense = [0.0, 0.0, 0.0]
    seed = [1.0, 0.0, 0.0]
    singles = [[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]

    expect_raises(ArgumentError) { SignedPlan.proposal([0.0, 0.0], seed, singles) }
    expect_raises(ArgumentError) { SignedPlan.proposal(dense, [0.0, Float64::NAN, 0.0], singles) }
    expect_raises(ArgumentError) { SignedPlan.proposal(dense, seed, [[0.0, Float64::INFINITY, 0.0]]) }
    expect_raises(ArgumentError) { SignedPlan.proposal(dense, seed, Array.new(5) { [0.0, 0.0, 0.0] }) }

    expect_raises(ArgumentError) { SignedPlan.winner(dense, seed, singles, -1, [] of Float64) }
    expect_raises(ArgumentError) { SignedPlan.winner(dense, seed, singles, 4, [] of Float64) }
    expect_raises(ArgumentError) { SignedPlan.winner(dense, seed, singles, 3, [0.0, 0.0]) }
    expect_raises(ArgumentError) { SignedPlan.winner(dense, seed, singles, 1, [0.0, 0.0, 0.0]) }
    expect_raises(ArgumentError) { SignedPlan.winner(dense, seed, singles, 3, [0.0, Float64::NAN, 0.0]) }
  end
end
