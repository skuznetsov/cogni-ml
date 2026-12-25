require "spec"
require "../src/ml/models/dory2/ngram_policy"

private alias Policy = ML::Dory2::NgramPolicy

describe Policy do
  it "requires six matching tokens and returns only the continuation" do
    short = (20..35).to_a + (20..23).to_a
    Policy.new(short).propose(24, 4).should be_empty

    prefix = (20..35).to_a + (20..26).to_a
    policy = Policy.new(prefix)
    candidates = policy.propose(27, 4)
    candidates.should eq([28, 29, 30])
    prefix.should eq((20..35).to_a + (20..26).to_a)

    # The returned array is independent of the index.
    candidates[0] = 999
    [28, 29, 30].each { |id| policy.append(id) }
    policy.propose(31, 4).should eq([32, 33, 34])
  end

  it "extends short periodic matches without changing the history for rejected tokens" do
    policy = Policy.new([20, 21] * 5)
    policy.propose(20, 8).should eq([21, 20, 21])
    policy.observe(3, 1)
    policy.append(21)
    # The correction, rather than the rejected suffix, is the next pending ID.
    policy.propose(90, 8).should be_empty
  end

  it "stops at the first disagreement, including at the start of a proposal" do
    suffix = (20..25).to_a
    tail = [91] + suffix[0...-1]
    early = suffix + [30, 31, 32, 33] + [90] + suffix + [40, 41, 42, 43] + tail
    Policy.new(early).propose(25, 8).should be_empty

    late = suffix + [30, 31, 32, 33, 34, 35, 36] + [90] + suffix + [30, 31, 32, 77, 78, 79, 80] + tail
    policy = Policy.new(late)
    2.times { policy.observe(3, 3) }
    2.times { policy.observe(5, 5) }
    policy.target_rows.should eq(8)
    policy.propose(25, 8).should eq([30, 31, 32])
  end

  it "uses the single longest match when no second occurrence exists" do
    prefix = [90] + (20..25).to_a + [30, 31, 32] + [91] + (20..24).to_a
    Policy.new(prefix).propose(25, 4).should eq([30, 31, 32])
  end

  it "grows from four to six to eight rows only after full width hits" do
    policy = Policy.new([20, 21, 22, 23] * 4)
    pending = 20
    sizes = [] of Int32
    widths = [] of Int32
    5.times do
      proposed = policy.propose(pending, 8)
      sizes << proposed.size
      proposed.each { |id| policy.append(id) }
      policy.observe(proposed.size, proposed.size)
      widths << policy.target_rows
      pending = 20 + ((pending - 20 + 1 + proposed.size) % 4)
    end
    sizes.should eq([3, 3, 5, 5, 7])
    widths.should eq([4, 6, 6, 8, 8])

    # Short requests do not count as full width evidence.
    limited = Policy.new([20, 21] * 5)
    2.times { limited.observe(1, 1) }
    limited.target_rows.should eq(4)
  end

  it "backs off on expensive rejection and allows bounded recovery" do
    policy = Policy.new([20, 21] * 5)
    policy.observe(3, 3)
    policy.observe(3, 3)
    policy.target_rows.should eq(6)
    policy.observe(5, 0)
    policy.target_rows.should eq(4)
    policy.propose(20, 8).should be_empty
    policy.propose(21, 8).should be_empty
    policy.propose(20, 8).size.should eq(3)
    policy.observe(3, 0)
    4.times { |i| policy.propose(21 - (i % 2), 8).should be_empty }
    policy.propose(21, 8).size.should eq(3)
    policy.observe(3, 3)
    policy.observe(3, 3)
    policy.target_rows.should eq(6)
  end

  it "stops before either EOS in a proposal or at the pending token" do
    [2, 11].each do |eos|
      prefix = [20, 21, 22, 23, 24, 25, 26, eos, 90, 20, 21, 22, 23, 24]
      policy = Policy.new(prefix)
      policy.propose(25, 4).should be_empty

      terminal = Policy.new([20, 21] * 5)
      terminal.propose(eos, 8).should be_empty
      terminal.propose(20, 8).should be_empty
      terminal = Policy.new([20, 21] * 5)
      terminal.append(eos)
      terminal.propose(20, 8).should be_empty
    end
  end

  it "validates bounds and permits small windows" do
    expect_raises(ArgumentError) { Policy.new([] of Int32, 0) }
    expect_raises(ArgumentError) { Policy.new([] of Int32, 9) }
    one = Policy.new([20, 21] * 5, 1)
    one.propose(20, 1).should be_empty
    expect_raises(ArgumentError) { one.propose(21, 0) }
    expect_raises(ArgumentError) { one.propose(21, 2) }
    expect_raises(ArgumentError) { one.observe(1, 1) }

    two = Policy.new([20, 21] * 5, 2)
    two.propose(20, 2).should eq([21])
    expect_raises(ArgumentError) { two.observe(0, 0) }
    expect_raises(ArgumentError) { two.observe(1, 2) }
    expect_raises(ArgumentError) { two.observe(1, -1) }
  end

  it "preserves the target stream across full and partial verification" do
    prefix = [20, 21, 22, 23] * 5
    target = ([20, 21, 22, 23] * 12) + [70, 71, 72, 73, 74, 75, 76, 77] + ([20, 21, 22, 23] * 8) + [11]
    policy = Policy.new(prefix)
    emitted = [] of Int32
    full = 0
    rejected = 0
    max_proposed = 0
    cursor = 0
    while cursor < target.size
      pending = target[cursor]
      emitted << pending
      candidates = policy.propose(pending, 8)
      break if pending.in?(Policy::EOS)
      max_proposed = Math.max(max_proposed, candidates.size)
      accepted = 0
      candidates.each do |id|
        break unless target[cursor + 1 + accepted]? == id
        policy.append(id)
        emitted << id
        accepted += 1
      end
      unless candidates.empty?
        if accepted == candidates.size
          full += 1
        else
          rejected += 1
        end
        policy.observe(candidates.size, accepted)
      end
      cursor += 1 + accepted
    end
    emitted.should eq(target)
    full.should be > 0
    rejected.should be > 0
    max_proposed.should eq(7)
  end
end
