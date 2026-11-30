require "spec"
require "../src/ml/serve/inkling2_sampling"

module ML::Serve
  def self.inkling2_sample_for_spec(logits : Array(Float32), random : Random, temperature : Float64, top_p : Float64) : Int32
    Inkling2Sampling.sample(logits, random, temperature, top_p)
  end
end

private def full_sort_sample(logits : Array(Float32), random : Random, temperature : Float64, top_p : Float64) : Int32
  best = ML::GGUF::Inkling2Engine.greedy_token_id(logits)
  weights = logits.map do |logit|
    logit.finite? ? Math.exp((logit.to_f64 - logits[best].to_f64) / temperature) : 0.0
  end
  mass = weights.sum
  order = (0...weights.size).to_a
  if top_p < 1.0
    order.sort_by! { |id| {-weights[id], id} }
    cutoff = mass * top_p
    mass = 0.0
    order = order.take_while do |id|
      included = mass < cutoff
      mass += weights[id] if included
      included
    end
  end
  cursor = random.rand * mass
  order.each do |id|
    cursor -= weights[id]
    return id if cursor < 0
  end
  best
end

private def expect_sample_parity(logits : Array(Float32), temperature : Float64, top_p : Float64, draws : Int32 = 32)
  reference = Random::PCG32.new(42_u64)
  actual = Random::PCG32.new(42_u64)
  draws.times do
    expected = full_sort_sample(logits, reference, temperature, top_p)
    ML::Serve.inkling2_sample_for_spec(logits, actual, temperature, top_p).should eq(expected)
  end
  actual.rand(UInt64).should eq(reference.rand(UInt64))
end

describe "Inkling 2 sampling" do
  it "matches full sorting on a concentrated distribution at the model vocabulary size" do
    logits = Array(Float32).new(200_058) { |id| -16.0_f32 - (id % 100) / 8.0_f32 }
    logits[8_192] = 0.0_f32
    logits[10_241] = -0.5_f32
    logits[123_456] = 0.0_f32
    expect_sample_parity(logits, 0.6, 0.95, draws: 8)
  end

  it "includes the tail when the candidate mass is below the cutoff" do
    logits = Array(Float32).new(12_000) { |id| -7.0_f32 - (id % 9) / 16.0_f32 }
    logits[1_100] = 0.0_f32
    logits[678] = -0.25_f32
    expect_sample_parity(logits, 1.0, 0.95)
  end

  it "matches full sorting on a diffuse distribution with many candidates" do
    logits = Array(Float32).new(4_096) { |id| (id % 31) / 32.0_f32 }
    expect_sample_parity(logits, 1.2, 0.95)
  end

  it "breaks equal rounded weights by token ID even when the logits differ" do
    logits = [0.0_f32, 1.0e-20_f32]
    ML::Serve.inkling2_sample_for_spec(logits, Random::PCG32.new(42_u64), 1.0, 0.5).should eq(0)
    expect_sample_parity(logits, 1.0, 0.5.next_float)
  end

  it "preserves cutoff boundaries, nonfinite masking, and random consumption" do
    logits = [Float32::NAN, 1.0_f32, Float32::INFINITY, -1.0_f32, -Float32::INFINITY, 0.0_f32]
    [0.0, Float64::MIN_POSITIVE, 0.99, 1.0.prev_float, 1.0].each do |top_p|
      expect_sample_parity(logits, 0.6, top_p)
    end
    expect_raises(Exception, "Inkling 2 returned no finite logits") do
      ML::Serve.inkling2_sample_for_spec([Float32::NAN], Random::PCG32.new(42_u64), 1.0, 0.95)
    end
  end
end
