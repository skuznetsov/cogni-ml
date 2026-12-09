require "spec"
require "../src/ml/models/qwen4/metal/mtp/auto_policy"

private alias Qwen4MtpAutoPolicy = ML::GGUF::Qwen4::Mtp::AutoPolicy

describe Qwen4MtpAutoPolicy do
  it "leaves short requests on greedy before seeding a draft" do
    Qwen4MtpAutoPolicy.probe?(31).should be_false
    Qwen4MtpAutoPolicy.probe?(32).should be_true
  end

  it "switches after two slow windows against the median greedy sample" do
    policy = Qwen4MtpAutoPolicy.new({20.milliseconds, 40.milliseconds, 19.milliseconds})
    15.times { policy.observe(22.milliseconds, 1).should be_false }
    policy.observe(22.milliseconds, 1).should be_true
  end

  it "uses total emitted tokens, tolerates a narrow loss, and clears an isolated bad window" do
    policy = Qwen4MtpAutoPolicy.new({20.milliseconds, 20.milliseconds, 20.milliseconds})
    8.times { policy.observe(25.milliseconds, 1).should be_false }
    # 247 ms / 12 outputs = 20.58 ms per output, within the 5% margin.
    4.times { policy.observe(30.milliseconds, 1).should be_false }
    3.times { policy.observe(32.milliseconds, 2).should be_false }
    policy.observe(31.milliseconds, 2).should be_false
    15.times { policy.observe(25.milliseconds, 1).should be_false }
    policy.observe(25.milliseconds, 1).should be_true
  end
end
