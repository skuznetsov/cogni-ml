require "spec"
require "../src/ml/models/dory2/metal/k6_page_plan"

private alias VisitPlan = ML::Dory2::Metal::K6PagePlan

describe VisitPlan do
  it "protects residuals first, then allocates six bits by marginal gain" do
    plan = VisitPlan.new(512, 1600, "k46")
    scores = Array.new(64, {1_f32, 0_f32})
    scores[63] = {5_f32, 4_f32}
    scores[62] = {6_f32, 0.5_f32}
    scores[61] = {3_f32, 2.5_f32}
    modes = plan.select(0, scores)
    modes[63].should eq(16)
    modes[62].should eq(6)
    modes[61].should eq(4)
    modes[0].should eq(6)
    modes.count(16_u8).should eq(1)
    modes.should eq(plan.select(0, scores))
    control = VisitPlan.new(512, 1600, "k46-control")
    control.select(0, nil).sort.should eq(modes.sort)
    control.select(0, nil).should_not eq(control.select(1, nil))
    control.bytes.should eq(plan.bytes)
    expect_raises(ArgumentError) { plan.select(1, nil) }
    expect_raises(ArgumentError) { plan.select(1, scores.first(63)) }
    scores[0] = {Float32::NAN, 0_f32}
    expect_raises(ArgumentError) { plan.select(1, scores) }
  end

  it "holds byte quotas fixed when using causal attention output error" do
    {"k46-q", "k46-out"}.each { |name| VisitPlan.query_policy?(name).should be_true }
    {"k46", "k46-control", "k6-guard"}.each { |name| VisitPlan.query_policy?(name).should be_false }
    [1, 65, 521, 1024, 261120].each do |rows|
      plan = VisitPlan.new(rows, rows + 1024, "k46-out")
      old = VisitPlan.new(rows, rows + 1024, "k46")
      {plan.bytes, plan.six, plan.exact}.should eq({old.bytes, old.six, old.exact})
    end
    plan = VisitPlan.new(512, 1600, "k46-out")
    # A six-bit change can hurt attention despite a smaller weight error.
    scores = Array.new(64, {1_f32, 0_f32})
    scores[63] = {4_f32, 3_f32}
    scores[62] = {0_f32, 0.75_f32}
    scores[61] = {2_f32, 0.75_f32}
    plan.select(8, scores).last(3).should eq([6_u8, 4_u8, 16_u8])
  end

  it "prioritizes the first eight head entries without changing quotas or tie order" do
    {"k46-first", "k46-spread", "k46-first-spread"}.each do |policy|
      VisitPlan.query_policy?(policy).should be_true
      VisitPlan.output_policy?(policy).should be_true
      VisitPlan.first_policy?(policy).should eq(policy != "k46-spread")
      VisitPlan.spread_policy?(policy).should eq(policy != "k46-first")
      [1, 65, 512, 4032, 4096, 8192, 261120].each do |rows|
        plan = VisitPlan.new(rows, rows + 1024, policy)
        old = VisitPlan.new(rows, rows + 1024, "k46-out")
        {plan.bytes, plan.exact, plan.six}.should eq({old.bytes, old.exact, old.six})
        # Every later head has higher error and gain than every first-page
        # head. The guard has to evict real winners to honor its quota.
        scores = Array.new(plan.entries) { |i| {3 * i.to_f32, i.to_f32} }
        modes = plan.select(8, scores)
        modes.count(16_u8).should eq(plan.exact)
        modes.count(6_u8).should eq(plan.six)
        if policy == "k46-spread"
          modes.should eq(old.select(8, scores))
        else
          order = (0...8).to_a.reverse + (8...plan.entries).to_a.reverse
          order.map { |i| modes[i] }.should eq(modes.sort.reverse)
        end
      end
    end
    tie = VisitPlan.new(512, 1600, "k46-first-spread")
    scores = Array.new(tie.entries, {0_f32, 0_f32})
    tie.select(0, scores).first(8).should eq([16_u8] + Array.new(7, 6_u8))
    scores[1] = {3_f32, 2_f32}
    scores[2] = {8_f32, 1_f32}
    tie.select(0, scores)[1].should eq(16)
    tie.select(0, scores)[2].should eq(6)
  end

  it "fits nine visits including maps, partial pages and rounded hot buffers" do
    [1, 65, 3072, 261119, 261120, 261121, 262143].each do |cold|
      context = Math.min(262144, cold + 1024)
      plan = VisitPlan.new(cold, context, "k46")
      n = (cold + 63) // 64 * 8
      plan.bytes.should eq(n * 9732_i64 + plan.six * 4096 + plan.exact * 23040)
      hot = (context - cold + 3).to_i64 // 4 * 16384
      # In addition to the GPU directory in plan.bytes, retain one host mode byte per entry.
      rounded_cold = (plan.bytes + 16383) // 16384 * 16384
      (9_i64 * (hot + n + rounded_cold)).should be <= (3_i64 << 30)
    end
    full = VisitPlan.new(261120, 262144, "k46")
    {full.entries, full.six, full.exact}.should eq({32640, 5927, 510})
    (9_i64 * (full.bytes + 1024 * 4096)).should eq(3_220_867_584_i64)
    expect_raises(ArgumentError) { VisitPlan.new(1000, 262144, "k46") }
    expect_raises(ArgumentError) { VisitPlan.new(0, 1, "k46") }
    expect_raises(ArgumentError) { VisitPlan.new(1, 1, "k46") }
    expect_raises(ArgumentError) { VisitPlan.new(1, 10, "unknown") }
    VisitPlan.new(261120, 262144, "k6-guard").bytes.should be > 32640_i64 * 13824
  end

  it "keeps the allocation bound at every page count and dense-suffix limit" do
    # Independent upper bound: even with every entry at four bits, the
    # directory, two rounded allocations and reserved audit map must fit.
    page = 16_384_i64
    budget = (3_i64 << 30) // 9 - 32_768
    (1..4096).each do |pages|
      cold = (pages - 1) * 64 + 1
      entries = pages * 8
      minimum = (entries * 9732_i64 + page - 1) // page * page
      max_hot = Math.min(((budget - minimum) // page * 4).to_i32, 262144 - cold)
      {1, Math.min(1024, max_hot), max_hot}.each do |hot|
        plan = VisitPlan.new(cold, cold + hot, "k46")
        rounded_stream = (plan.bytes + page - 1) // page * page
        rounded_suffix = (hot + 3) // 4 * page
        (9_i64 * (rounded_stream + rounded_suffix + entries)).should be <= (3_i64 << 30)
      end
      if cold + max_hot < 262144
        expect_raises(ArgumentError, /budget/) { VisitPlan.new(cold, cold + max_hot + 1, "k46") }
      end
    end
  end
end
