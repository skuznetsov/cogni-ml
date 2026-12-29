require "spec"
require "../scripts/dory2_reference/activation_quant"

private alias AQ = Dory2Reference::ActivationQuant

describe AQ do
  it "pools both visits and regularizes the diagonal of the input second moment" do
    stats = AQ::Moments.new(2)
    stats.add([1_f32, -2_f32])
    stats.add([-3_f32, 0_f32])
    stats.count.should eq(2)
    info = stats.importance(0.5)
    info[0].should be_close(0.5 + 5.0 / 7, 1e-6)
    info[1].should be_close(0.5 + 2.0 / 7, 1e-6)
    stats.importance(1.0).should eq([1_f32, 1_f32])
  end

  it "rejects incomplete captures and invalid regularization" do
    stats = AQ::Moments.new(2)
    expect_raises(ArgumentError) { stats.importance(0.5) }
    expect_raises(ArgumentError) { stats.add([1_f32]) }
    expect_raises(ArgumentError) { stats.add([1_f32, Float32::NAN]) }
    stats.add([0_f32, 0_f32])
    stats.importance(0.5).should eq([1_f32, 1_f32])
    expect_raises(ArgumentError) { stats.importance(-0.1) }
  end

  it "retains the incumbent on ties and protects high-energy channels" do
    x = [0_f32, 0_f32]
    original = [1_f32, 0_f32]
    proposed = [0_f32, 2_f32]
    AQ.better?(x, original, proposed, [1_f32, 1_f32]).should be_false
    AQ.better?(x, original, proposed, [4_f32, 1_f32]).should be_false
    AQ.better?(x, original, proposed, [5_f32, 1_f32]).should be_true
    expect_raises(ArgumentError) { AQ.better?(x, original, proposed, [1_f32, -1_f32]) }
    expect_raises(ArgumentError) { AQ.better?(x, original, proposed, [Float32::NAN, 1_f32]) }
  end
end

describe AQ::Comparison do
  it "measures teacher-to-student KL on exactly the teacher prefix" do
    score = AQ::Comparison.new
    score.add([2_f32, 0_f32], 0, [7_f32, 5_f32], 0)
    score.mean_kl.should be_close(0.0, 1e-12)
    score.add([0_f32, 0_f32], 0, [0_f32, 2_f32], 1)
    score.rows.should eq(2)
    score.retained.should eq(1)
    score.mean_kl.should be_close(Math.log(Math.cosh(1.0)) / 2, 1e-12)
    score.rms.should be_close(Math.sqrt(13.5), 1e-12)
  end

  it "rejects bad predictions or incomplete logit rows without counting them" do
    score = AQ::Comparison.new
    ref = [1_f32, 0_f32]
    expect_raises(ArgumentError) { score.add(ref, 1, ref, 0) }
    expect_raises(ArgumentError) { score.add(ref, 0, ref, 1) }
    expect_raises(ArgumentError) { score.add(ref, 0, [0_f32], 0) }
    expect_raises(ArgumentError) { score.add(ref, 0, [Float32::INFINITY, 0_f32], 0) }
    score.rows.should eq(0)
  end
end

private def calibration_fixture
  id = "0" * 64
  prompt = {name: "a.ids", digest: id, rows: 1, first_row_source: "last_prompt_token",
            teacher_sha256: id, result_norm_sha256: id}
  first = {energy: [1.0, 0.0], count: 1}
  second = {energy: [2.0, 3.0], count: 1}
  stats = {"output" => first, "blk.14.projection" => {energy: [3.0, 3.0], count: 2}}
  {source_gguf_sha256: id, prompts: [prompt], stats: stats,
   visit_stats: {"blk.14.projection" => [first, second]}}
end

describe "teacher-forced body calibration" do
  it "accepts both visits and keeps legacy moment maps readable" do
    capture = calibration_fixture
    stats = AQ.read_moments(capture.to_json) { capture[:source_gguf_sha256] }
    stats["blk.14.projection"].energy.should eq([3.0, 3.0])
    legacy = AQ.read_moments(capture[:stats].to_json) { raise "unexpected model hash" }
    legacy["output"].count.should eq(1)
  end

  it "rejects crossed sources, duplicated prompts and missing or inconsistent visits" do
    capture = calibration_fixture
    id = capture[:source_gguf_sha256]
    expect_raises(ArgumentError, /source/) { AQ.read_moments(capture.to_json) { "1" * 64 } }
    prompts = capture[:prompts]
    expect_raises(ArgumentError, /prompt/) { AQ.read_moments(capture.merge(prompts: prompts + prompts).to_json) { id } }
    visits = capture[:visit_stats]["blk.14.projection"]
    visits[1][:energy][0] = 3.0
    expect_raises(ArgumentError, /energy/) { AQ.read_moments(capture.to_json) { id } }
    visits.pop
    expect_raises(ArgumentError, /visit/) { AQ.read_moments(capture.to_json) { id } }
  end
end
