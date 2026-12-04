require "spec"
require "../src/ml/models/qwen4/mixing"

describe ML::GGUF::Qwen4::Mixing do
  it "normalizes finite activations whose squares overflow Float32" do
    result = ML::GGUF::Qwen4::Mixing.normalize_streams(
      [[1.0e20_f32, -1.0e20_f32]], [[1_f32, 1_f32]], 1.0e-6_f32
    )
    result[0][0].should be_close(1_f32, 1.0e-6)
    result[0][1].should be_close(-1_f32, 1.0e-6)
  end

  it "saturates extreme injection logits without overflowing" do
    ML::GGUF::Qwen4::Mixing.mhc_combine([[1_f32], [1_f32]], [2_f32], [-160_f32, 160_f32])
      .should eq([[1_f32], [5_f32]])
  end

  it "matches the mHC pre-mix, including per-stream mean and injection scaling" do
    streams = [[1.0_f32, 2.0_f32], [3.0_f32, 4.0_f32]]
    gamma = [[1.0_f32, 1.0_f32], [1.0_f32, 1.0_f32]]
    epsilon = 1.0e-6_f32
    normalized = [
      1.0_f32 / Math.sqrt(2.5_f64 + epsilon).to_f32,
      2.0_f32 / Math.sqrt(2.5_f64 + epsilon).to_f32,
      3.0_f32 / Math.sqrt(12.5_f64 + epsilon).to_f32,
      4.0_f32 / Math.sqrt(12.5_f64 + epsilon).to_f32,
    ]

    down_inject = ->(input : Array(Float32)) do
      input.zip(normalized).each { |got, want| got.should be_close(want, 1.0e-6) }
      [2.0_f32, -2.0_f32, 0.0_f32, 2.0_f32]
    end
    up = ->(input : Array(Float32)) do
      input[0].should be_close(0.7310586_f32, 1.0e-5)
      input[1].should be_close(-0.2689414_f32, 1.0e-5)
      [0.0_f32, 1.0_f32, -1.0_f32, 2.0_f32]
    end
    result = ML::GGUF::Qwen4::Mixing.mhc_pre_merged(
      streams, gamma, down_inject, up, 2, epsilon
    )

    sigmoid = ->(x : Float64) { 1.0_f64 / (1.0_f64 + Math.exp(-x)) }
    result.mixed[0].should be_close(
      (normalized[0] * 0.5_f32 + normalized[2] * sigmoid.call(-1.0_f64).to_f32) / 2.0_f32,
      1.0e-5,
    )
    result.mixed[1].should be_close(
      (normalized[1] * sigmoid.call(1.0_f64).to_f32 + normalized[3] * sigmoid.call(2.0_f64).to_f32) / 2.0_f32,
      1.0e-5,
    )
    result.inject.should eq([0.0_f32, 1.0_f32])
  end

  it "accepts a missing separate injection projection and returns zero injection" do
    streams = [[1.0_f32], [-1.0_f32]]
    gamma = [[1.0_f32], [1.0_f32]]
    down = ->(_input : Array(Float32)) { [1.0_f32] }
    up = ->(_input : Array(Float32)) { [0.0_f32, Math.log(3.0_f64).to_f32] }

    result = ML::GGUF::Qwen4::Mixing.mhc_pre(streams, gamma, down, up, nil, 1.0e-6_f32)

    normalized = 1.0_f32 / Math.sqrt(1.0_f64 + 1.0e-6_f64).to_f32
    expected = (normalized * 0.5_f32 - normalized * 0.75_f32) / 2.0_f32
    result.mixed[0].should be_close(expected, 1.0e-6)
    result.inject.should eq([0.0_f32, 0.0_f32])
  end

  it "centers zero mHC injection at an identity residual add" do
    streams = [[2.0_f32, -1.0_f32], [4.0_f32, 3.0_f32]]
    block = [0.5_f32, -2.0_f32]
    zero_injection = [0.0_f32, 0.0_f32]

    combined = ML::GGUF::Qwen4::Mixing.mhc_combine(streams, block, zero_injection)

    combined.should eq([[2.5_f32, -3.0_f32], [4.5_f32, 1.0_f32]])

    scaled = ML::GGUF::Qwen4::Mixing.mhc_combine(
      streams, block, [0.0_f32, Math.log(3.0_f64).to_f32]
    )
    scaled[0].should eq([2.5_f32, -3.0_f32])
    scaled[1][0].should be_close(4.75_f32, 1.0e-6)
    scaled[1][1].should be_close(0.0_f32, 1.0e-6)
  end

  it "uses a signed square-root PLE gate for opposing per-stream queries" do
    streams = [[1.0_f32, 0.0_f32], [-1.0_f32, 0.0_f32]]
    gamma = [[1.0_f32, 1.0_f32], [1.0_f32, 1.0_f32]]
    key_projection = ->(_embedding : Array(Float32)) { [1.0_f32, 0.0_f32, 1.0_f32, 0.0_f32] }
    value_projection = ->(_embedding : Array(Float32)) { [2.0_f32, 4.0_f32] }

    gated = ML::GGUF::Qwen4::Mixing.ple_gated_value(
      [9.0_f32], streams, gamma, gamma, key_projection, value_projection, 1.0e-6_f32
    )

    signed_root = Math.sqrt(Math.sqrt(2.0_f64))
    positive_gate = 1.0_f64 / (1.0_f64 + Math.exp(-signed_root))
    negative_gate = 1.0_f64 - positive_gate
    gated[0][0].should be_close((2.0_f64 * positive_gate).to_f32, 1.0e-5)
    gated[0][1].should be_close((4.0_f64 * positive_gate).to_f32, 1.0e-5)
    gated[1][0].should be_close((2.0_f64 * negative_gate).to_f32, 1.0e-5)
    gated[1][1].should be_close((4.0_f64 * negative_gate).to_f32, 1.0e-5)
  end

  it "persists PLE causal history with n-gram dilation and reset" do
    projection = ->(_embedding : Array(Float32)) { [1.0_f32] }
    value = ->(_embedding : Array(Float32)) { [3.0_f32] }
    gamma = [[1.0_f32]]
    transform = ML::GGUF::Qwen4::Mixing::PleTransform.new(
      projection, value, gamma, gamma, gamma,
      [[2.0_f32], [3.0_f32]], 2, 1.0e-6_f32
    )

    first = transform.apply([1.0_f32], [[1.0_f32]])[0][0]
    second = transform.apply([1.0_f32], [[1.0_f32]])[0][0]
    third = transform.apply([1.0_f32], [[1.0_f32]])[0][0]

    gate = 1.0_f64 / (1.0_f64 + Math.exp(-1.0_f64))
    gated = 3.0_f64 * gate
    first.should be_close((1.0_f64 + gated + 3.0_f64 / (1.0_f64 + Math.exp(-3.0_f64))).to_f32, 1.0e-5)
    second.should eq(first)
    third.should be_close((1.0_f64 + gated + 5.0_f64 / (1.0_f64 + Math.exp(-5.0_f64))).to_f32, 1.0e-5)

    transform.reset
    transform.apply([1.0_f32], [[1.0_f32]])[0][0].should eq(first)
  end
end
