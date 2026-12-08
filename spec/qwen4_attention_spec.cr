require "spec"
require "../src/ml/models/qwen4/cpu/attention"

private class Qwen4AttentionFixtureWeights
  @projections : Hash(String, Array(Array(Float32)))
  @vectors : Hash(String, Array(Float32))

  def initialize
    @projections = {
      "attn_q.weight"         => [[1_f32, 0_f32], [0_f32, 0_f32]],
      "attn_k.weight"         => [[1_f32, 0_f32]],
      "attn_v.weight"         => [[0_f32, 1_f32]],
      "attn_output.weight"    => [[1_f32], [0_f32]],
      "indexer.q_proj.weight" => [[1_f32, 0_f32]],
      "indexer.k_proj.weight" => [[1_f32, 0_f32]],
    } of String => Array(Array(Float32))
    @vectors = {
      "attn_q_norm.weight"    => [1_f32],
      "attn_k_norm.weight"    => [1_f32],
      "indexer.q_norm.weight" => [1_f32],
      "indexer.k_norm.weight" => [1_f32],
    } of String => Array(Float32)
  end

  def project(name : String, input : Array(Float32)) : Array(Float32)
    rows = @projections[name]
    rows.map do |row|
      raise ArgumentError.new("fixture input width mismatch for #{name}") unless row.size == input.size
      row.each_with_index.sum(0_f32) { |weight, i| weight * input[i] }
    end
  end

  def vector(name : String) : Array(Float32)
    @vectors[name].dup
  end
end

private class Qwen4GQAAttentionFixtureWeights
  def project(name : String, input : Array(Float32)) : Array(Float32)
    signal = input[0]
    value = input[1]
    case name
    when "attn_q.weight"
      [signal, 0_f32, -signal, 0_f32]
    when "attn_k.weight"
      [signal]
    when "attn_v.weight"
      [value]
    when "attn_output.weight"
      input
    when "indexer.q_proj.weight", "indexer.k_proj.weight"
      [signal]
    else
      raise KeyError.new(name)
    end
  end

  def vector(name : String) : Array(Float32)
    case name
    when "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"
      [1_f32]
    else
      raise KeyError.new(name)
    end
  end
end

private class Qwen4RopeAttentionFixtureWeights
  def project(name : String, input : Array(Float32)) : Array(Float32)
    signal = input[0]
    value = input[1]
    case name
    when "attn_q.weight"
      [signal, 0_f32, 0_f32, 0_f32]
    when "attn_k.weight"
      [signal, 0_f32]
    when "attn_v.weight"
      [value, 0_f32]
    when "attn_output.weight"
      [input[0], 0_f32]
    when "indexer.q_proj.weight", "indexer.k_proj.weight"
      [signal, 0_f32]
    else
      raise KeyError.new(name)
    end
  end

  def vector(name : String) : Array(Float32)
    case name
    when "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"
      [1_f32, 1_f32]
    else
      raise KeyError.new(name)
    end
  end
end

private def qwen4_attention_config(top_k : Int32 = 2) : ML::GGUF::Qwen4::AttentionConfig
  ML::GGUF::Qwen4::AttentionConfig.new(
    n_embd: 2,
    n_head: 1,
    n_head_kv: 1,
    head_dim: 1,
    index_n_head: 1,
    index_head_dim: 1,
    indexer_top_k: top_k,
    compress_ratio: 2,
    rope_dim: 0,
    rope_freq_base: 10_000_000_f32,
    rms_eps: 1.0e-6_f32,
  )
end

private def qwen4_gqa_config : ML::GGUF::Qwen4::AttentionConfig
  ML::GGUF::Qwen4::AttentionConfig.new(
    n_embd: 2,
    n_head: 2,
    n_head_kv: 1,
    head_dim: 1,
    index_n_head: 1,
    index_head_dim: 1,
    indexer_top_k: 4,
    compress_ratio: 2,
    rope_dim: 0,
    rope_freq_base: 10_000_000_f32,
    rms_eps: 1.0e-6_f32,
  )
end

private def qwen4_rope_config : ML::GGUF::Qwen4::AttentionConfig
  ML::GGUF::Qwen4::AttentionConfig.new(
    n_embd: 2,
    n_head: 1,
    n_head_kv: 1,
    head_dim: 2,
    index_n_head: 1,
    index_head_dim: 2,
    indexer_top_k: 2,
    compress_ratio: 2,
    rope_dim: 2,
    rope_freq_base: 10_000_000_f32,
    rms_eps: 1.0e-6_f32,
  )
end

describe ML::GGUF::Qwen4::Attention do
  it "caches only completed pooled keys and clears them when the sequence resets" do
    config = qwen4_attention_config
    state = ML::GGUF::Qwen4::AttentionState.new(config, 7)
    weights = Qwen4AttentionFixtureWeights.new

    ML::GGUF::Qwen4::Attention.forward(weights, config, state, [1_f32, 10_f32], 0)
    state.pooled_index_key_count.should eq(0)

    ML::GGUF::Qwen4::Attention.forward(weights, config, state, [1_f32, 20_f32], 1)
    state.pooled_index_key_count.should eq(1)
    state.pooled_index_key_at(0)[0].should be_close(1_f32 / Math.sqrt(1.0 + 1.0e-6).to_f32, 1.0e-6_f32)

    ML::GGUF::Qwen4::Attention.forward(weights, config, state, [-1_f32, 30_f32], 2)
    state.pooled_index_key_count.should eq(1)
    state.pooled_index_key_at(0)[0].should be_close(1_f32 / Math.sqrt(1.0 + 1.0e-6).to_f32, 1.0e-6_f32)

    ML::GGUF::Qwen4::Attention.forward(weights, config, state, [-1_f32, 40_f32], 3)
    state.pooled_index_key_count.should eq(2)
    state.pooled_index_key_at(1)[0].should be_close(-1_f32 / Math.sqrt(1.0 + 1.0e-6).to_f32, 1.0e-6_f32)

    state.reset
    state.count.should eq(0)
    state.pooled_index_key_count.should eq(0)
  end

  it "attends to every causal key while the history fits the indexer budget" do
    config = qwen4_attention_config(4)
    state = ML::GGUF::Qwen4::AttentionState.new(config, 3)
    weights = Qwen4AttentionFixtureWeights.new

    inputs = [
      [1_f32, 10_f32],
      [-1_f32, 20_f32],
      [1_f32, 30_f32],
    ]
    outputs = [] of Array(Float32)
    inputs.each_with_index do |input, position|
      outputs << ML::GGUF::Qwen4::Attention.forward(weights, config, state, input, position.to_i32)
    end

    outputs.last[0].should be_close(10_f32, 1.0e-4_f32)
    outputs.last[1].should eq(0_f32)
    state.count.should eq(3)
  end

  it "ranks pooled index keys, keeps the incomplete tail, and enforces its KV bound" do
    config = qwen4_attention_config
    state = ML::GGUF::Qwen4::AttentionState.new(config, 7)
    weights = Qwen4AttentionFixtureWeights.new
    inputs = [
      [1_f32, 10_f32], [1_f32, 10_f32],
      [-1_f32, 100_f32], [-1_f32, 100_f32],
      [-1_f32, 200_f32], [-1_f32, 200_f32],
      [1_f32, 30_f32],
    ]

    output = [] of Float32
    inputs.each_with_index do |input, position|
      output = ML::GGUF::Qwen4::Attention.forward(weights, config, state, input, position.to_i32)
    end

    # One selected two-token pool (10, 10) plus the unpooled tail (30), then
    # the reference sigmoid gate of 0.5.
    output[0].should be_close(25_f32 / 3_f32, 1.0e-4_f32)
    state.count.should eq(7)
    expect_raises(ArgumentError, /max_seq/) do
      ML::GGUF::Qwen4::Attention.forward(weights, config, state, [1_f32, 40_f32], 7)
    end
    state.count.should eq(7)
  end

  it "maps multiple query heads onto their shared KV head" do
    config = qwen4_gqa_config
    state = ML::GGUF::Qwen4::AttentionState.new(config, 3)
    weights = Qwen4GQAAttentionFixtureWeights.new
    inputs = [[1_f32, 10_f32], [-1_f32, 30_f32], [1_f32, 100_f32]]

    output = [] of Float32
    inputs.each_with_index do |input, position|
      output = ML::GGUF::Qwen4::Attention.forward(weights, config, state, input, position.to_i32)
    end

    scale = 1.0 / (1.0 + 1.0e-6)
    positive = Math.exp(scale)
    negative = Math.exp(-scale)
    head0 = (110.0 * positive + 30.0 * negative) / (2.0 * positive + negative)
    head1 = (30.0 * positive + 110.0 * negative) / (positive + 2.0 * negative)
    output[0].should be_close((head0 * 0.5).to_f32, 1.0e-4_f32)
    output[1].should be_close((head1 * 0.5).to_f32, 1.0e-4_f32)
    (output[0] - output[1]).abs.should be > 1_f32
  end

  it "rotates Q, K, and pooled index keys at their reference positions" do
    config = qwen4_rope_config
    state = ML::GGUF::Qwen4::AttentionState.new(config, 7)
    weights = Qwen4RopeAttentionFixtureWeights.new
    inputs = [
      [1_f32, 10_f32], [1_f32, 10_f32],
      [-1_f32, 100_f32], [-1_f32, 100_f32],
      [-1_f32, 200_f32], [-1_f32, 200_f32],
      [1_f32, 30_f32],
    ]

    output = [] of Float32
    inputs.each_with_index do |input, position|
      output = ML::GGUF::Qwen4::Attention.forward(weights, config, state, input, position.to_i32)
    end

    # The current query at position 6 ranks the positive block at position 0
    # above the negative blocks at positions 2 and 4. Attention then sees that
    # block's two values plus the always-retained tail at position 6.
    norm_squared = 1.0 / (0.5 + 1.0e-6)
    scale = norm_squared / Math.sqrt(2.0)
    logits = [Math.cos(6.0), Math.cos(5.0), 1.0].map { |cosine| cosine * scale }
    exponentials = logits.map { |logit| Math.exp(logit - logits.max) }
    expected = 0.5 * (10.0 * exponentials[0] + 10.0 * exponentials[1] + 30.0 * exponentials[2]) / exponentials.sum
    output[0].should be_close(expected.to_f32, 1.0e-4_f32)
    output[1].should eq(0_f32)
  end
end
