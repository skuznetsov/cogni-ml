require "./spec_helper"
require "../src/ml/models/qwen4/cpu/recurrent"

private class Qwen4RecurrentTestWeights
  getter projections : Hash(String, Array(Array(Float32)))
  getter vectors : Hash(String, Array(Float32))

  def initialize(config : ML::GGUF::Qwen4::Recurrent::Config, hidden_size : Int32)
    key_dim = config.group_count * config.state_size
    value_dim = config.time_step_rank * config.state_size
    qkv_dim = 2 * key_dim + value_dim

    @projections = {
      "attn_qkv_gate.weight"  => matrix(qkv_dim + config.inner_size, hidden_size, 1, 0.075_f32),
      "ssm_beta_alpha.weight" => matrix(2 * config.time_step_rank, hidden_size, 4, 0.12_f32),
      "ssm_out.weight"        => matrix(hidden_size, value_dim, 7, 0.08_f32),
    }
    @vectors = {
      "ssm_conv1d.weight" => Array(Float32).new(qkv_dim * config.conv_kernel) do |i|
        (((i * 5 + 3) % 13).to_f32 - 6.0_f32) * 0.035_f32
      end,
      "ssm_dt.bias"     => Array(Float32).new(config.time_step_rank) { |i| (i - 1).to_f32 * 0.07_f32 },
      "ssm_a"           => Array(Float32).new(config.time_step_rank) { |i| -0.12_f32 - i.to_f32 * 0.035_f32 },
      "ssm_norm.weight" => Array(Float32).new(config.state_size) { |i| 0.9_f32 + i.to_f32 * 0.2_f32 },
    }
  end

  def project(name : String, x : Array(Float32)) : Array(Float32)
    rows = @projections[name]? || raise ArgumentError.new("unknown projection #{name}")
    rows.map do |row|
      raise ArgumentError.new("projection input mismatch") unless row.size == x.size
      row.size.times.sum(0.0_f32) { |i| row[i] * x[i] }
    end
  end

  def vector(name : String) : Array(Float32)
    @vectors[name]? || raise ArgumentError.new("unknown vector #{name}")
  end

  private def matrix(rows : Int32, cols : Int32, salt : Int32, scale : Float32) : Array(Array(Float32))
    Array(Array(Float32)).new(rows) do |row|
      Array(Float32).new(cols) do |col|
        (((row * 7 + col * 3 + salt) % 11).to_f32 - 5.0_f32) * scale
      end
    end
  end
end

private record Qwen4RecurrentReference,
  output : Array(Float32),
  conv_state : Array(Float64),
  recurrent_state : Array(Float64)

private def qwen4_recurrent_reference(input : Array(Float32),
                                      weights : Qwen4RecurrentTestWeights,
                                      config : ML::GGUF::Qwen4::Recurrent::Config,
                                      conv_state : Array(Float64),
                                      recurrent_state : Array(Float64),
                                      grouped_v_heads : Bool = false,
                                      silu_output_gate : Bool = false) : Qwen4RecurrentReference
  state_size = config.state_size
  key_heads = config.group_count
  value_heads = config.time_step_rank
  key_dim = key_heads * state_size
  value_dim = value_heads * state_size
  qkv_dim = 2 * key_dim + value_dim
  conv_kernel = config.conv_kernel

  qkvz = weights.project("attn_qkv_gate.weight", input)
  ba = weights.project("ssm_beta_alpha.weight", input)
  mixed = qkvz[0, qkv_dim]
  z = qkvz[qkv_dim, config.inner_size]

  conv_weights = weights.vector("ssm_conv1d.weight")
  conv_out = Array(Float32).new(qkv_dim) do |channel|
    acc = 0.0
    weight_base = channel * conv_kernel
    (conv_kernel - 1).times do |t|
      acc += conv_state[t * qkv_dim + channel] * conv_weights[weight_base + t]
    end
    acc += mixed[channel].to_f64 * conv_weights[weight_base + conv_kernel - 1]
    value = acc.to_f32
    (value.to_f64 / (1.0 + Math.exp(-value.to_f64))).to_f32
  end

  next_conv = Array(Float64).new(conv_state.size, 0.0)
  history = conv_kernel - 1
  if history > 1
    (history - 1).times do |t|
      qkv_dim.times { |channel| next_conv[t * qkv_dim + channel] = conv_state[(t + 1) * qkv_dim + channel] }
    end
  end
  if history > 0
    qkv_dim.times { |channel| next_conv[(history - 1) * qkv_dim + channel] = mixed[channel].to_f64 }
  end

  query = conv_out[0, key_dim]
  key = conv_out[key_dim, key_dim]
  value = conv_out[2 * key_dim, value_dim]
  key_dim.times do |offset|
    next if offset % state_size != 0
    qnorm = 0.0
    knorm = 0.0
    state_size.times do |i|
      qnorm += query[offset + i].to_f64 ** 2
      knorm += key[offset + i].to_f64 ** 2
    end
    qscale = 1.0 / Math.sqrt(qnorm + config.rms_eps.to_f64)
    kscale = 1.0 / Math.sqrt(knorm + config.rms_eps.to_f64)
    state_size.times do |i|
      query[offset + i] = (query[offset + i].to_f64 * qscale).to_f32
      key[offset + i] = (key[offset + i].to_f64 * kscale).to_f32
    end
  end

  beta = Array(Float64).new(value_heads) do |head|
    x = ba[head].to_f64
    1.0 / (1.0 + Math.exp(-x))
  end
  dt_bias = weights.vector("ssm_dt.bias")
  ssm_a = weights.vector("ssm_a")
  decay = Array(Float64).new(value_heads) do |head|
    x = ba[value_heads + head].to_f64 + dt_bias[head].to_f64
    softplus = x > 20.0 ? x : Math.log(1.0 + Math.exp(x))
    Math.exp(softplus * ssm_a[head].to_f64)
  end

  scale = 1.0 / Math.sqrt(state_size.to_f64)
  core = Array(Float64).new(value_dim, 0.0)
  next_state = recurrent_state.dup
  group_size = value_heads // key_heads
  value_heads.times do |head|
    # Converted GGUF tensors are tiled: [K0V0, K1V0, K0V1, K1V1].
    # The grouped alternative models the unconverted HF tensor layout.
    key_head = grouped_v_heads ? head // group_size : head % key_heads
    base = head * state_size * state_size
    state_size.times do |i|
      state_size.times { |j| next_state[base + i * state_size + j] *= decay[head] }
    end

    state_size.times do |value_index|
      state_offset = base + value_index * state_size
      predicted = 0.0
      state_size.times { |key_index| predicted += next_state[state_offset + key_index] * key[key_head * state_size + key_index].to_f64 }
      correction = beta[head] * (value[head * state_size + value_index].to_f64 - predicted)
      state_size.times do |key_index|
        next_state[state_offset + key_index] += key[key_head * state_size + key_index].to_f64 * correction
      end
    end

    state_size.times do |value_index|
      state_offset = base + value_index * state_size
      acc = 0.0
      state_size.times { |key_index| acc += next_state[state_offset + key_index] * query[key_head * state_size + key_index].to_f64 }
      core[head * state_size + value_index] = acc * scale
    end
  end

  norm = weights.vector("ssm_norm.weight")
  gated = Array(Float32).new(value_dim) do |i|
    head = i // state_size
    head_base = head * state_size
    square_sum = 0.0
    state_size.times { |j| square_sum += core[head_base + j] ** 2 }
    rms = 1.0 / Math.sqrt(square_sum / state_size + config.rms_eps.to_f64)
    gate = z[i].to_f64
    gate = silu_output_gate ? gate / (1.0 + Math.exp(-gate)) : 1.0 / (1.0 + Math.exp(-gate))
    (core[i] * rms * norm[i % state_size].to_f64 * gate).to_f32
  end
  output = weights.project("ssm_out.weight", gated)

  Qwen4RecurrentReference.new(output, next_conv, next_state)
end

private def qwen4_max_delta(a : Array(Float32), b : Array(Float32)) : Float32
  a.size.times.map { |i| (a[i] - b[i]).abs }.max || 0.0_f32
end

describe ML::GGUF::Qwen4::Recurrent::Block do
  it "matches tiled value-head broadcasting and fixed recurrent state" do
    config = ML::GGUF::Qwen4::Recurrent::Config.new(
      state_size: 2,
      group_count: 2,
      time_step_rank: 4,
      inner_size: 8,
      conv_kernel: 2,
      rms_eps: 1.0e-5_f32,
    )
    weights = Qwen4RecurrentTestWeights.new(config, 3)
    block = ML::GGUF::Qwen4::Recurrent::Block.new(config)
    conv_state = Array(Float64).new((config.conv_kernel - 1) * (2 * config.group_count * config.state_size + config.inner_size), 0.0)
    recurrent_state = Array(Float64).new(config.time_step_rank * config.state_size * config.state_size, 0.0)
    initial_state_bytes = block.state_bytes

    inputs = [
      [0.8_f32, -0.3_f32, 0.5_f32],
      [-0.2_f32, 0.7_f32, 0.4_f32],
      [0.6_f32, 0.1_f32, -0.9_f32],
    ]
    inputs.each do |input|
      actual = block.forward(input, weights)
      reference = qwen4_recurrent_reference(input, weights, config, conv_state, recurrent_state)
      wrong_head_mapping = qwen4_recurrent_reference(input, weights, config, conv_state, recurrent_state, grouped_v_heads: true)
      wrong_gate = qwen4_recurrent_reference(input, weights, config, conv_state, recurrent_state, silu_output_gate: true)

      actual.size.should eq(input.size)
      qwen4_max_delta(actual, reference.output).should be < 2.0e-5_f32
      qwen4_max_delta(reference.output, wrong_head_mapping.output).should be > 1.0e-5_f32
      qwen4_max_delta(reference.output, wrong_gate.output).should be > 1.0e-5_f32
      conv_state = reference.conv_state
      recurrent_state = reference.recurrent_state
      block.state_bytes.should eq(initial_state_bytes)
    end

    expected_state_elements = (config.conv_kernel - 1) * (2 * config.group_count * config.state_size + config.inner_size) +
                              config.time_step_rank * config.state_size * config.state_size
    block.state_bytes.should eq(expected_state_elements.to_i64 * sizeof(Float32))
  end

  it "rejects incompatible metadata dimensions before allocating state" do
    expect_raises(ArgumentError, /inner_size/) do
      ML::GGUF::Qwen4::Recurrent::Config.new(
        state_size: 128,
        group_count: 16,
        time_step_rank: 32,
        inner_size: 2048,
        conv_kernel: 4,
        rms_eps: 1.0e-6_f32,
      )
    end

    expect_raises(ArgumentError, /divisible/) do
      ML::GGUF::Qwen4::Recurrent::Config.new(
        state_size: 128,
        group_count: 16,
        time_step_rank: 30,
        inner_size: 3840,
        conv_kernel: 4,
        rms_eps: 1.0e-6_f32,
      )
    end
  end

  it "keeps the pinned GGUF layer dimensions within a fixed state allocation" do
    config = ML::GGUF::Qwen4::Recurrent::Config.new(
      state_size: 128,
      group_count: 16,
      time_step_rank: 32,
      inner_size: 4096,
      conv_kernel: 4,
      rms_eps: 1.0e-6_f32,
    )
    block = ML::GGUF::Qwen4::Recurrent::Block.new(config)

    config.qkv_dim.should eq(8192)
    config.qkv_gate_dim.should eq(12288)
    block.state_bytes.should eq(2_195_456_i64)
    block.reset!
    block.state_bytes.should eq(2_195_456_i64)
  end
end
