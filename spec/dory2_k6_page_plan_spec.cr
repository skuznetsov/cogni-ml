require "spec"
require "../src/ml/models/dory2/metal/k6_page_plan"
require "../src/ml/models/dory2/metal/k6_logit_choice"

require "../src/ml/models/dory2/metal/k6_page_mode_map"

describe ML::Dory2::Metal::K6PageModeMap do
  it "preserves every tag and partial byte without retaining the source or exports" do
    mapper = ML::Dory2::Metal::K6PageModeMap
    tags = [4_u8, 6_u8, 16_u8]
    {0, 1, 2, 3, 4, 5, 32640, 32768}.each do |count|
      values = Array.new(count) { |i| tags[(i // 4 + i) % 3] }
      original = values.dup
      packed = mapper.pack(values)
      packed.retained_bytes.should eq((count + 3) // 4)
      values.fill(0_u8)
      packed.expand.fill(0_u8)
      packed.expand.should eq(original)
    end
    expect_raises(ArgumentError) { mapper.pack([0_u8]) }
    expect_raises(ArgumentError) { mapper.pack(Array.new(32769, 4_u8)) }
  end
end

private alias VisitPlan = ML::Dory2::Metal::K6PagePlan

describe ML::Dory2::Metal::K6LogitChoice do
  it "uses the dense pair with its sign intact and favors the late map on ties" do
    choose = ->(early : Float64, late : Float64) do
      ML::Dory2::Metal::K6LogitChoice.new(7, 2, 3, 0.25, early, late).winner
    end
    choose.call(0.30, 0.10).should eq("k46-early")
    choose.call(-0.25, 0.5).should eq("k46-out")
    choose.call(0.0, 0.5).should eq("k46-out")
    choose.call(0.0, 0.5000000001).should eq("k46-early")
    expect_raises(ArgumentError) { choose.call(Float64::NAN, 0.25) }
    expect_raises(ArgumentError) { choose.call(0.25, Float64::INFINITY) }
    expect_raises(ArgumentError) { ML::Dory2::Metal::K6LogitChoice.new(7, 2, 2, 0.25, 0.0, 0.5) }
  end
end

describe VisitPlan do
  it "keeps causal seed selection separate from joint refinement at the same budget" do
    {"k46-early", "k46-logit", "k46-signed"}.each do |name|
      VisitPlan.paired_seed_policy?(name).should be_true
      VisitPlan.split_policy?(name).should be_false
      VisitPlan.joint_policy?(name).should be_false
      VisitPlan.query_policy?(name).should be_true
      VisitPlan.output_policy?(name).should be_true
      {1, 65, 521, 3072, 261120}.each do |rows|
        plan = VisitPlan.new(rows, rows + 1024, name)
        late = VisitPlan.new(rows, rows + 1024, "k46-out")
        {plan.entries, plan.exact, plan.six, plan.bytes}.should eq({late.entries, late.exact, late.six, late.bytes})
      end
    end
    {"k46-split", "k46-out", "k46-early-joint"}.each { |name| VisitPlan.paired_seed_policy?(name).should be_false }
  end

  it "keeps split calibration opt-in and distinct from the joint policy" do
    split = VisitPlan.new(4096, 8192, "k46-split")
    baseline = VisitPlan.new(4096, 8192, "k46-out")
    VisitPlan.split_policy?(split.policy).should be_true
    VisitPlan.joint_policy?(split.policy).should be_false
    VisitPlan.joint_policy?("k46-joint").should be_true
    VisitPlan.split_policy?("k46-joint").should be_false
    VisitPlan.query_policy?(split.policy).should be_true
    VisitPlan.output_policy?(split.policy).should be_true
    {split.entries, split.exact, split.six, split.bytes}.should eq({baseline.entries, baseline.exact, baseline.six, baseline.bytes})
  end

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

  it "proposes quota-preserving per-head joint refinements with stable ties" do
    plan = VisitPlan.new(4096, 8192, "k46-joint")
    base = VisitPlan.new(4096, 8192, "k46-out")
    scores = Array.new(plan.entries, {1_f32, 0_f32})
    seed = plan.select(0, scores)
    seed.should eq(base.select(0, scores))
    VisitPlan.joint_policy?(plan.policy).should be_true
    VisitPlan.query_policy?(plan.policy).should be_true
    VisitPlan.output_policy?(plan.policy).should be_true
    VisitPlan.first_policy?(plan.policy).should be_false
    VisitPlan.spread_policy?(plan.policy).should be_false
    {plan.entries, plan.exact, plan.six, plan.bytes}.should eq({base.entries, base.exact, base.six, base.bytes})

    head_zero = (0...plan.entries).select { |index| index % 8 == 0 }
    exact = head_zero.find { |index| seed[index] == 16_u8 }.not_nil!
    six = head_zero.reverse.find { |index| seed[index] == 6_u8 }.not_nil!
    four = head_zero.find { |index| seed[index] == 4_u8 }.not_nil!
    replacement = Array.new(plan.entries) { {0_f32, 0_f32, 0_f32} }
    head_zero.each { |index| replacement[index] = {0_f32, 0_f32, 0_f32} if seed[index] == 6_u8 }
    replacement[exact] = {0_f32, 2_f32, 0_f32}
    replacement[four] = {4_f32, 0_f32, 0_f32}
    proposal = plan.joint_proposal(seed, replacement)
    proposal[exact].should eq(16_u8)
    proposal[six].should eq(4_u8)
    proposal[four].should eq(6_u8)
    (0...8).each do |head|
      seed_exact = 0
      seed_six = 0
      proposal_exact = 0
      proposal_six = 0
      index = head
      while index < plan.entries
        seed_exact += 1 if seed[index] == 16_u8
        seed_six += 1 if seed[index] == 6_u8
        proposal_exact += 1 if proposal[index] == 16_u8
        proposal_six += 1 if proposal[index] == 6_u8
        index += 8
      end
      {proposal_exact, proposal_six}.should eq({seed_exact, seed_six})
    end
    proposal.should eq(plan.joint_proposal(seed, replacement))

    tied = Array.new(plan.entries, {1_f32, 1_f32, 1_f32})
    plan.joint_proposal(seed, tied).should eq(seed)

    # When lower-scoring incumbents must yield to an equal-score challenger
    # group, the lower flat indices win the cutoff deterministically.
    six_quota = head_zero.count { |index| seed[index] == 6_u8 }
    challengers = head_zero.select { |index| seed[index] == 4_u8 }.first(six_quota + 1)
    ranked_ties = Array.new(plan.entries) { {0_f32, 0_f32, 0_f32} }
    challengers.each { |index| ranked_ties[index] = {10_f32, 0_f32, 0_f32} }
    tie_proposal = plan.joint_proposal(seed, ranked_ties)
    challengers.first(six_quota).each { |index| tie_proposal[index].should eq(6_u8) }
    tie_proposal[challengers.last].should eq(4_u8)
  end

  it "accepts a complete proposal only for heads with strictly lower true SSE" do
    plan = VisitPlan.new(4096, 8192, "k46-joint")
    seed = plan.select(0, Array.new(plan.entries, {1_f32, 0_f32}))
    exact = (0...plan.entries).find { |index| index % 8 == 0 && seed[index] == 16_u8 }.not_nil!
    six = (0...plan.entries).to_a.reverse.find { |index| index % 8 == 0 && seed[index] == 6_u8 }.not_nil!
    four = (0...plan.entries).find { |index| index % 8 == 0 && seed[index] == 4_u8 }.not_nil!
    scores = Array.new(plan.entries) { {0_f32, 0_f32, 0_f32} }
    (0...plan.entries).each { |index| scores[index] = {0_f32, 0_f32, 0_f32} if index % 8 == 0 && seed[index] == 6_u8 }
    scores[exact] = {0_f32, 2_f32, 0_f32}
    scores[four] = {4_f32, 0_f32, 0_f32}
    proposal = plan.joint_proposal(seed, scores)
    proposal.should_not eq(seed)

    errors = Array.new(8) { {10_f32, 11_f32} }
    errors[0] = {20_f32, 19_f32}
    errors[1] = {10_f32, 10_f32}
    accepted = plan.joint_accept(seed, proposal, errors)
    accepted[exact].should eq(proposal[exact])
    accepted[six].should eq(proposal[six])
    accepted[four].should eq(proposal[four])
    plan.entries.times do |index|
      expected = index % 8 == 0 ? proposal[index] : seed[index]
      accepted[index].should eq(expected)
    end
  end

  it "rejects malformed joint maps, quotas, scores, and measured errors" do
    plan = VisitPlan.new(4096, 8192, "k46-joint")
    seed = plan.select(0, Array.new(plan.entries, {1_f32, 0_f32}))
    scores = Array.new(plan.entries) { {0_f32, 0_f32, 0_f32} }
    proposal = plan.joint_proposal(seed, scores)
    errors = Array.new(8) { {1_f32, 0_f32} }

    expect_raises(ArgumentError) { plan.joint_proposal(seed[1..], scores) }
    expect_raises(ArgumentError) { plan.joint_proposal(seed, scores[1..]) }
    bad_seed = seed.dup
    bad_seed[0] = 3_u8
    expect_raises(ArgumentError) { plan.joint_proposal(bad_seed, scores) }
    bad_scores = scores.dup
    bad_scores[0] = {0_f32, Float32::NAN, 0_f32}
    expect_raises(ArgumentError) { plan.joint_proposal(seed, bad_scores) }
    bad_scores[0] = {0_f32, -1_f32, 0_f32}
    expect_raises(ArgumentError) { plan.joint_proposal(seed, bad_scores) }

    expect_raises(ArgumentError) { plan.joint_accept(seed[1..], proposal, errors) }
    expect_raises(ArgumentError) { plan.joint_accept(seed, proposal[1..], errors) }
    bad_proposal = proposal.dup
    bad_proposal[0] = 6_u8
    expect_raises(ArgumentError) { plan.joint_accept(seed, bad_proposal, errors) }
    wrong_head_quotas = proposal.dup
    exact_head_zero = (0...plan.entries).find { |index| index % 8 == 0 && wrong_head_quotas[index] == 16_u8 }.not_nil!
    four_head_one = (0...plan.entries).find { |index| index % 8 == 1 && wrong_head_quotas[index] == 4_u8 }.not_nil!
    wrong_head_quotas[exact_head_zero] = 4_u8
    wrong_head_quotas[four_head_one] = 16_u8
    expect_raises(ArgumentError) { plan.joint_accept(seed, wrong_head_quotas, errors) }
    expect_raises(ArgumentError) { plan.joint_accept(seed, proposal, errors.first(7)) }
    bad_errors = errors.dup
    bad_errors[0] = {1_f32, Float32::INFINITY}
    expect_raises(ArgumentError) { plan.joint_accept(seed, proposal, bad_errors) }
    bad_errors[0] = {-1_f32, 0_f32}
    expect_raises(ArgumentError) { plan.joint_accept(seed, proposal, bad_errors) }
  end

  it "only swaps disjoint neighbors near the original output cutoffs" do
    tie = VisitPlan.new(512, 1600, "k46-tie")
    base = VisitPlan.new(512, 1600, "k46-out")
    VisitPlan.tie_policy?(tie.policy).should be_true
    VisitPlan.output_policy?(tie.policy).should be_true
    VisitPlan.spread_policy?(tie.policy).should be_false
    tie.bytes.should eq(base.bytes)
    tie.exact.should eq(1)
    # Choose exactly the baseline quota of K6 winners. The weakest K6
    # winner is also the best challenger for the single FP16 position.
    last = Array.new(64, {0_f32, 0_f32})
    last[0] = {100_f32, 100_f32}
    (1..tie.six).each { |i| last[i] = {150_f32, 0_f32} }
    last[1] = {195_f32, 95_f32}
    last[2] = {101_f32, 0_f32}
    low = tie.six + 1
    last[low] = {96_f32, 0_f32}
    primary = base.select(0, last)
    primary[0].should eq(16)
    primary[1].should eq(6)
    primary[low].should eq(4)
    early = Array.new(64, {0_f32, 0_f32})
    tie.select(0, last, early).should eq(primary)
    early[1] = {200_f32, 200_f32}
    early[low] = {1e25_f32, 0_f32}
    expected = primary.dup
    expected[0], expected[1] = 6_u8, 16_u8
    expected[2], expected[low] = 4_u8, 6_u8
    tie.select(8, last, early).should eq(expected)
    # Even overwhelming secondary evidence may not cross a wider gap.
    last[1] = {194_f32, 94_f32}
    last[low] = {94_f32, 0_f32}
    tie.select(0, last, early).should eq(primary)
    # An exact reversal on the primary scores must not be inferred from
    # an approximately equal neighbor of a neighbor.
    last[low] = {95_f32, 0_f32}
    last[low + 1] = {94_f32, 0_f32}
    early[low + 1] = {1e28_f32, 0_f32}
    result = tie.select(0, last, early)
    result[1].should eq(4)
    result[low].should eq(6)
    result[low + 1].should eq(4)
    result.sort.should eq(primary.sort)
  end

  it "keeps zero and signed gains scale independent and rejects invalid tie inputs" do
    tie = VisitPlan.new(512, 1600, "k46-tie")
    base = VisitPlan.new(512, 1600, "k46-out")
    last = Array.new(64, {0_f32, 0_f32})
    early = last.dup
    early[-1] = {7_f32, 0_f32}
    expect_raises(ArgumentError) { tie.select(0, last) }
    expect_raises(ArgumentError) { tie.select(0, last, early[1..]) }
    expect_raises(ArgumentError) { base.select(0, last, early) }
    bad = early.dup
    bad[12] = {0_f32, Float32::INFINITY}
    expect_raises(ArgumentError) { tie.select(0, last, bad) }
    early[-1] = {0_f32, 0_f32}
    tie.select(0, last, early).should eq(base.select(0, last))
    low = tie.six + 1
    early[low] = {42_f32, 0_f32}
    tie.select(0, last, early)[low].should eq(6)
    [1_f32, 1e-20_f32].each do |factor|
      last.fill({0_f32, 120_f32 * factor})
      last[0] = {0_f32, 500_f32 * factor}
      (1..tie.six).each { |i| last[i] = {0_f32, 96_f32 * factor} }
      last[low] = {0_f32, 100_f32 * factor}
      tie.select(0, last, early)[low].should eq(6)
      last[low] = {0_f32, 102_f32 * factor}
      tie.select(0, last, early)[low].should eq(4)
    end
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
