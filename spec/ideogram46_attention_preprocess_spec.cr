require "./spec_helper"
require "base64"
require "json"
require "../src/ml/models/ideogram46/metal/attention_preprocess"

private def ideogram46_bf16_values(encoded : String, count : Int32) : Array(Float32)
  bytes = Base64.decode(encoded)
  bytes.size.should eq(count * 2)
  Array(Float32).new(count) do |index|
    offset = index * 2
    bits = bytes[offset].to_u32 | (bytes[offset + 1].to_u32 << 8)
    (bits << 16).unsafe_as(Float32)
  end
end

private def ideogram46_bf16_round(value : Float32) : {Float32, UInt16}
  bits = value.unsafe_as(UInt32)
  rounded = (bits &+ 0x7fff_u32 &+ ((bits >> 16) & 1_u32)) >> 16
  word = rounded.to_u16
  {(word.to_u32 << 16).unsafe_as(Float32), word}
end

private def ideogram46_attention_reference_word(
  qkv : Array(Float32), q_weight : Array(Float32), k_weight : Array(Float32),
  positions : Array(Int32), token : Int32, head : Int32, dimension : Int32,
  component : Int32,
) : UInt16
  heads = ML::Ideogram46::Metal::AttentionPreprocess::HEADS
  head_dim = ML::Ideogram46::Metal::AttentionPreprocess::HEAD_DIM
  qkv_offset = (token * 3 + component) * heads * head_dim + head * head_dim

  if component == 2
    return (qkv[qkv_offset + dimension].unsafe_as(UInt32) >> 16).to_u16
  end

  sum_squares = 0.0_f32
  head_dim.times do |lane|
    value = qkv[qkv_offset + lane]
    sum_squares += value * value
  end
  mean_square = sum_squares / head_dim.to_f32
  inverse_rms = 1.0_f32 / Math.sqrt(mean_square + 1.0e-5_f32).to_f32
  weight = component == 0 ? q_weight[dimension] : k_weight[dimension]
  normalized = ideogram46_bf16_round((qkv[qkv_offset + dimension] * inverse_rms) * weight).first

  phase_index = dimension < 128 ? dimension : dimension - 128
  axis = 0
  if phase_index < 60
    selector = phase_index % 3
    axis = selector == 1 ? 1 : (selector == 2 ? 2 : 0)
  end
  exponent = phase_index.to_f32 / 128.0_f32
  inverse_frequency = 1.0_f32 / (5_000_000.0_f32 ** exponent)
  phase = positions[token * 3 + axis].to_f32 * inverse_frequency
  cosine = ideogram46_bf16_round(Math.cos(phase.to_f64).to_f32).first
  sine = ideogram46_bf16_round(Math.sin(phase.to_f64).to_f32).first

  rotated_dimension = dimension < 128 ? dimension + 128 : dimension - 128
  other_weight = component == 0 ? q_weight[rotated_dimension] : k_weight[rotated_dimension]
  other = ideogram46_bf16_round(
    (qkv[qkv_offset + rotated_dimension] * inverse_rms) * other_weight
  ).first
  rotated = dimension < 128 ? -other : other
  first_product = ideogram46_bf16_round(normalized * cosine).first
  second_product = ideogram46_bf16_round(rotated * sine).first
  output_bits = ideogram46_bf16_round(first_product + second_product).last
  output_bits
end

describe ML::Ideogram46::Metal::AttentionPreprocess do
  it "matches pinned upstream BF16 Q/K RMSNorm and 3-axis MRoPE witnesses on CPU" do
    path = File.join(__DIR__, "fixtures", "ideogram46_attention_preprocess_upstream.json")
    fixture = JSON.parse(File.read(path))
    provenance = fixture["provenance"]
    provenance["upstream_revision"].as_s.should eq("8d4685de27e2ba222dee8c757842c923f4cbb67d")
    provenance["modeling_source_sha256"].as_s.should eq(
      "ba1157c8d99c27796f136caaa6a2f3a4a2ba353605ac6129c3bde961fa41085a"
    )
    provenance["generation_path"].as_s.should contain("official Ideogram4_6RMSNorm and Ideogram4_6MRoPE")

    shape = fixture["shape"]
    shape["tokens"].as_i.should eq(2)
    shape["heads"].as_i.should eq(ML::Ideogram46::Metal::AttentionPreprocess::HEADS)
    shape["head_dim"].as_i.should eq(ML::Ideogram46::Metal::AttentionPreprocess::HEAD_DIM)
    shape["epsilon"].as_f.should eq(1e-5)
    shape["rope_theta"].as_i.should eq(5_000_000)
    shape["mrope_section"].as_a.map(&.as_i).should eq([24, 20, 20])

    tokens = shape["tokens"].as_i
    heads = shape["heads"].as_i
    head_dim = shape["head_dim"].as_i
    qkv = ideogram46_bf16_values(fixture["inputs_bf16_le_base64"].as_s, tokens * 3 * heads * head_dim)
    q_weight = ideogram46_bf16_values(fixture["q_norm_bf16_le_base64"].as_s, head_dim)
    k_weight = ideogram46_bf16_values(fixture["k_norm_bf16_le_base64"].as_s, head_dim)
    positions = [] of Int32
    fixture["positions"].as_a.each do |position|
      position.as_a.each { |coordinate| positions << coordinate.as_i }
    end
    positions.size.should eq(tokens * 3)

    fixture["witnesses"].as_a.each do |entry|
      witness = entry.as_h
      token = witness["token"].as_i
      head = witness["head"].as_i
      dimension = witness["dimension"].as_i
      {
        {0, "q_bf16_bits"},
        {1, "k_bf16_bits"},
        {2, "v_bf16_bits"},
      }.each do |component, key|
        actual = ideogram46_attention_reference_word(
          qkv, q_weight, k_weight, positions, token, head, dimension, component
        )
        actual.should eq(witness[key].as_i.to_u16)
      end
    end
  end

  it "exposes the fixed head geometry required by the SDPA consumer" do
    ML::Ideogram46::Metal::AttentionPreprocess::HIDDEN.should eq(4_608)
    ML::Ideogram46::Metal::AttentionPreprocess::QKV_WIDTH.should eq(13_824)
    ML::Ideogram46::Metal::AttentionPreprocess::MROPE_SECTIONS.should eq({24, 20, 20})
  end
end
