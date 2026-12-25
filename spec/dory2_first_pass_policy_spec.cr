require "spec"
require "../src/ml/models/dory2/first_pass_policy"

private alias Policy = ML::Dory2::FirstPassPolicy

private def full_hit(policy : Policy, remaining : Int32 = 8) : Nil
  width = policy.rows(remaining)
  raise "Expected a speculative window" unless width > 1
  policy.observe(width - 1, width - 1)
end

private def resume_width(policy : Policy) : Int32
  17.times do
    width = policy.rows(8)
    return width if width > 1
  end
  raise "Unbounded cooldown"
end

private def calibrate_cost(policy : Policy) : Nil
  {9, 10, 11}.each do |ms|
    policy.rows(8).should eq(1)
    policy.record_cost(false, 1, ms.milliseconds)
  end
end

private def timed_hit(policy : Policy, milliseconds : Int32) : Nil
  width = policy.rows(8)
  raise "Expected a speculative window" unless width > 1
  policy.observe(width - 1, width - 1)
  policy.record_cost(true, width, milliseconds.milliseconds)
end

describe Policy do
  it "validates the maximum and remaining capacity" do
    expect_raises(ArgumentError) { Policy.new(0) }
    expect_raises(ArgumentError) { Policy.new(9) }
    policy = Policy.new
    expect_raises(ArgumentError) { policy.rows(0) }
    expect_raises(ArgumentError) { policy.rows(-1) }
    policy.rows(1).should eq(1)
    Policy.new(1).rows(100).should eq(1)
  end

  it "starts small and grows only after complete windows" do
    policy = Policy.new
    policy.rows(8).should eq(2)
    policy.observe(1, 1)
    policy.rows(8).should eq(2)
    policy.observe(1, 1)
    policy.rows(8).should eq(3)
    2.times { full_hit(policy) }
    policy.rows(8).should eq(4)
    8.times { full_hit(policy) }
    policy.rows(100).should eq(8)
    4.times { full_hit(policy) }
    policy.rows(8).should eq(8)
  end

  it "does not treat a truncated window as a full-width hit" do
    policy = Policy.new
    4.times { full_hit(policy) }
    policy.rows(3).should eq(3)
    policy.observe(2, 2)
    policy.rows(3).should eq(3)
    policy.observe(2, 2)
    policy.rows(8).should eq(4)
    full_hit(policy)
    4.times do
      policy.rows(2).should eq(2)
      policy.observe(1, 1)
    end
    policy.rows(8).should eq(4)
    full_hit(policy)
    policy.rows(8).should eq(4)
    full_hit(policy)
    policy.rows(8).should eq(5)
  end

  it "shrinks after a rejection and uses ordinary appends during bounded cooldown" do
    policy = Policy.new
    8.times { full_hit(policy) }
    policy.rows(8).should eq(6)
    policy.observe(5, 2)
    2.times { policy.rows(8).should eq(1) }
    policy.rows(8).should eq(3)
    policy.observe(2, 0)
    4.times { policy.rows(8).should eq(1) }
    policy.rows(8).should eq(2)
    policy.observe(1, 0)
    8.times { policy.rows(8).should eq(1) }
    policy.rows(8).should eq(2)
  end

  it "bounds repeated rejection cooldown and can recover" do
    policy = Policy.new(8)
    8.times do
      width = resume_width(policy)
      width.should be >= 2
      policy.observe(width - 1, 0)
    end
    cooldown = 0
    while policy.rows(8) == 1
      cooldown += 1
      raise "Unbounded cooldown" if cooldown > 16
    end
    cooldown.should eq(16)
    12.times { full_hit(policy) }
    policy.rows(8).should eq(8)
  end

  it "keeps fixed mode at its requested width despite rejections" do
    policy = Policy.new(5, adaptive: false)
    6.times do
      policy.rows(5).should eq(5)
      policy.observe(4, 0)
    end
    policy.rows(3).should eq(3)
    policy.rows(1).should eq(1)
    Policy.new(1, adaptive: false).rows(8).should eq(1)
  end

  it "rejects invalid feedback without changing the next window" do
    policy = Policy.new(4)
    expect_raises(ArgumentError) { policy.observe(0, 0) }
    expect_raises(ArgumentError) { policy.observe(4, 0) }
    expect_raises(ArgumentError) { policy.observe(1, -1) }
    expect_raises(ArgumentError) { policy.observe(1, 2) }
    policy.rows(8).should eq(2)
    expect_raises(ArgumentError) { Policy.new(1).observe(1, 1) }
    expect_raises(ArgumentError) { Policy.new(4, adaptive: false).observe(4, 4) }
  end

  it "falls back permanently after three slow full hits" do
    policy = Policy.new(measure_cost: true)
    calibrate_cost(policy)
    3.times { timed_hit(policy, 30) }
    20.times do
      policy.rows(8).should eq(1)
      policy.record_cost(false, 1, 1.milliseconds)
    end
  end

  it "allows fast drafts and reevaluates cumulative cost as evidence grows" do
    policy = Policy.new(measure_cost: true)
    calibrate_cost(policy)
    6.times { timed_hit(policy, 3) }
    policy.rows(8).should eq(5)
    policy.record_cost(true, 5, 300.milliseconds)
    policy.rows(8).should eq(1)
  end

  it "weights cost by committed IDs across different window widths" do
    policy = Policy.new(measure_cost: true)
    calibrate_cost(policy)
    timed_hit(policy, 26) # Two IDs
    timed_hit(policy, 26) # Two IDs
    timed_hit(policy, 19) # Three IDs
    policy.rows(8).should eq(3)
  end

  it "charges an aborted EOS draft even when it commits only pending" do
    policy = Policy.new(measure_cost: true)
    calibrate_cost(policy)
    2.times do
      policy.rows(8).should eq(2)
      policy.record_cost(true, 1, 20.milliseconds)
    end
    policy.rows(8).should eq(2)
    policy.record_cost(true, 1, 20.milliseconds)
    policy.rows(8).should eq(1)
  end

  it "uses ordinary calibration only and allows the noise margin" do
    policy = Policy.new(measure_cost: true)
    calibrate_cost(policy)
    policy.record_cost(false, 1, 100.milliseconds)
    3.times { policy.record_cost(true, 2, 21.milliseconds) }
    policy.rows(8).should eq(2)
    policy.record_cost(true, 2, 22.milliseconds)
    policy.rows(8).should eq(1)
  end

  it "leaves cost measurement opt-in and never gates fixed mode" do
    unmeasured = Policy.new
    3.times { unmeasured.record_cost(false, 1, 1.milliseconds) }
    3.times { timed_hit(unmeasured, 100) }
    unmeasured.rows(8).should eq(3)

    fixed = Policy.new(5, adaptive: false, measure_cost: true)
    3.times do
      fixed.rows(8).should eq(5)
      fixed.record_cost(true, 1, 100.milliseconds)
    end
    fixed.rows(3).should eq(3)
    one = Policy.new(1, measure_cost: true)
    3.times do
      one.rows(8).should eq(1)
      one.record_cost(false, 1, 1.milliseconds)
    end
    one.rows(8).should eq(1)
  end

  it "rejects invalid cost samples without affecting calibration" do
    policy = Policy.new(4, measure_cost: true)
    expect_raises(ArgumentError) { policy.record_cost(false, 0, 1.milliseconds) }
    expect_raises(ArgumentError) { policy.record_cost(false, 2, 1.milliseconds) }
    expect_raises(ArgumentError) { policy.record_cost(true, 5, 1.milliseconds) }
    expect_raises(ArgumentError) { policy.record_cost(true, 0, 1.milliseconds) }
    expect_raises(ArgumentError) { policy.record_cost(false, 1, Time::Span.zero) }
    expect_raises(ArgumentError) { policy.record_cost(false, 1, -1.milliseconds) }
    expect_raises(ArgumentError) { Policy.new(1).record_cost(true, 1, 1.milliseconds) }
    calibrate_cost(policy)
    policy.rows(8).should eq(2)
  end

  it "keeps widths within capacity under adversarial feedback" do
    (1..8).each do |maximum|
      policy = Policy.new(maximum)
      1000.times do |i|
        remaining = 1 + ((i * 17 + maximum) % 12)
        width = policy.rows(remaining)
        width.should be >= 1
        width.should be <= Math.min(maximum, remaining)
        if width > 1
          proposed = width - 1
          accepted = case i % 5
                     when 0 then 0
                     when 1 then proposed // 2
                     else        proposed
                     end
          policy.observe(proposed, accepted)
        end
      end
    end
  end
end
