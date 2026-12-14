require "./spec_helper"
require "../src/ml/gguf/qwen3vl_text_block"

{% if flag?(:darwin) && flag?(:aarch64) %}
  module ML::GGUF::Qwen3VLTextBlock
    def self.sdpa_for_spec(q : Array(Float32), k : Array(Float32), v : Array(Float32),
                           mask : Array(Bool), config : Qwen3VLTextBlockConfig) : Array(Float32)
      sdpa_f32_causal_gqa_attention(q, k, v, mask, mask.size, config)
    end
  end
{% end %}

private def qwen3vl_text_block_spec_bf16(value : Float32) : Float32
  bits = value.unsafe_as(UInt32)
  rounded = bits + 0x7fff_u32 + ((bits >> 16) & 1_u32)
  (rounded & 0xffff0000_u32).unsafe_as(Float32)
end

private def qwen3vl_text_block_spec_weight(
  out_dim : Int32, in_dim : Int32, phase : Int32,
) : Array(Float32)
  Array(Float32).new(out_dim * in_dim) do |index|
    value = (((index * 7 + phase * 5) % 23) - 11).to_f32 / 13.0_f32
    qwen3vl_text_block_spec_bf16(value)
  end
end

private def qwen3vl_text_block_spec_weights : ML::GGUF::Qwen3VLTextBlockWeights
  ML::GGUF::Qwen3VLTextBlockWeights.new(
    input_layernorm: [1.0_f32, 0.5_f32, -0.25_f32, 1.5_f32],
    q_proj: qwen3vl_text_block_spec_weight(4, 4, 1),
    k_proj: qwen3vl_text_block_spec_weight(2, 4, 2),
    v_proj: qwen3vl_text_block_spec_weight(2, 4, 3),
    q_norm: [1.0_f32, 0.75_f32],
    k_norm: [0.8_f32, 1.2_f32],
    o_proj: qwen3vl_text_block_spec_weight(4, 4, 4),
    post_attention_layernorm: [0.9_f32, 1.1_f32, 0.75_f32, 1.2_f32],
    gate_proj: qwen3vl_text_block_spec_weight(3, 4, 5),
    up_proj: qwen3vl_text_block_spec_weight(3, 4, 6),
    down_proj: qwen3vl_text_block_spec_weight(4, 3, 7),
  )
end

private def qwen3vl_text_block_spec_hidden : Array(Float32)
  [
    0.5_f32, -0.75_f32, 1.25_f32, 0.25_f32,
    1.5_f32, 0.5_f32, -0.5_f32, 1.0_f32,
    -1.0_f32, 0.25_f32, 0.75_f32, -0.25_f32,
  ]
end

private def qwen3vl_text_block_spec_wide_weights : ML::GGUF::Qwen3VLTextBlockWeights
  ML::GGUF::Qwen3VLTextBlockWeights.new(
    input_layernorm: [0.75_f32, 1.0_f32, 0.5_f32, 1.25_f32, 0.875_f32, 1.125_f32],
    q_proj: qwen3vl_text_block_spec_weight(6, 6, 11),
    k_proj: qwen3vl_text_block_spec_weight(2, 6, 12),
    v_proj: qwen3vl_text_block_spec_weight(2, 6, 13),
    q_norm: [1.0_f32, 0.75_f32],
    k_norm: [0.8_f32, 1.2_f32],
    o_proj: qwen3vl_text_block_spec_weight(6, 6, 14),
    post_attention_layernorm: [0.9_f32, 1.1_f32, 0.75_f32, 1.2_f32, 0.625_f32, 1.375_f32],
    gate_proj: qwen3vl_text_block_spec_weight(5, 6, 15),
    up_proj: qwen3vl_text_block_spec_weight(5, 6, 16),
    down_proj: qwen3vl_text_block_spec_weight(6, 5, 17),
  )
end

private def qwen3vl_text_block_spec_wide_hidden : Array(Float32)
  [
    0.25_f32, -0.5_f32, 1.0_f32, 0.75_f32, -1.25_f32, 0.125_f32,
    1.5_f32, 0.25_f32, -0.75_f32, 1.0_f32, 0.5_f32, -0.25_f32,
    -0.875_f32, 1.25_f32, 0.375_f32, -0.625_f32, 0.875_f32, 1.125_f32,
  ]
end

private def qwen3vl_text_block_spec_reduction_input : Array(Float32)
  # Compact BF16 discriminator first captured from local PyTorch 2.5.1 CPU and
  # independently reproduced with pinned local PyTorch 2.6.0 CPU. Values are
  # raw BF16 bits decoded as the production text-block entry point expects.
  bits = [
    0x3ffa_u16, 0xbf2b_u16, 0x3f37_u16, 0xbf45_u16, 0xbfc9_u16, 0xbfd0_u16, 0xbe7f_u16, 0x401c_u16,
    0xbf31_u16, 0x3d65_u16, 0x3f26_u16, 0xbf6d_u16, 0x3f9e_u16, 0xbf39_u16, 0x3f36_u16, 0xbe96_u16,
    0xbf87_u16, 0xbd90_u16, 0x3fa4_u16, 0x4002_u16, 0xbfae_u16, 0x3f32_u16, 0x3def_u16, 0xbf05_u16,
    0xbfe9_u16, 0x3f34_u16, 0x3f75_u16, 0x3ef5_u16, 0xbe0b_u16, 0xbe97_u16, 0xbf12_u16, 0xbf83_u16,
    0x4001_u16, 0xbf14_u16, 0x3eb5_u16, 0xbecb_u16, 0x3f56_u16, 0xc01e_u16, 0x4027_u16, 0x3f0b_u16,
    0xbcfc_u16, 0xbf99_u16, 0xbebd_u16, 0x3f52_u16, 0xbff6_u16, 0xbf8a_u16, 0xbf6d_u16, 0x3f57_u16,
    0x3ed0_u16, 0xbf93_u16, 0x3ff9_u16, 0xbfc2_u16, 0x3f57_u16, 0xbf9b_u16, 0x3ee7_u16, 0x3f08_u16,
    0x3e32_u16, 0x4034_u16, 0x3fec_u16, 0xbedd_u16, 0xbf8f_u16, 0xbfe2_u16, 0xbff3_u16, 0x3e80_u16,
  ]
  bits.map { |value| (value.to_u32 << 16).unsafe_as(Float32) }
end

private def qwen3vl_text_block_spec_reduction_weights : ML::GGUF::Qwen3VLTextBlockWeights
  width = 64
  norm = Array(Float32).new(width, 0.0_f32)
  [12, 13, 37].each { |index| norm[index] = 1.0_f32 }
  square = Array(Float32).new(width * width, 0.0_f32)
  vector = Array(Float32).new(width, 0.0_f32)
  ML::GGUF::Qwen3VLTextBlockWeights.new(
    input_layernorm: norm,
    q_proj: square.dup,
    k_proj: square.dup,
    v_proj: square.dup,
    q_norm: vector.dup,
    k_norm: vector.dup,
    o_proj: square.dup,
    post_attention_layernorm: vector.dup,
    gate_proj: vector.dup,
    up_proj: vector.dup,
    down_proj: vector.dup,
  )
end

private def qwen3vl_text_block_spec_rope_weights : ML::GGUF::Qwen3VLTextBlockWeights
  width = 128
  identity = Array(Float32).new(width * width) do |index|
    (index // width == index % width) ? 1.0_f32 : 0.0_f32
  end
  zero_matrix = Array(Float32).new(width * width, 0.0_f32)
  zero_vector = Array(Float32).new(width, 0.0_f32)
  ML::GGUF::Qwen3VLTextBlockWeights.new(
    input_layernorm: Array(Float32).new(width, 1.0_f32),
    q_proj: identity,
    k_proj: zero_matrix.dup,
    v_proj: zero_matrix.dup,
    q_norm: Array(Float32).new(width, 1.0_f32),
    k_norm: Array(Float32).new(width, 1.0_f32),
    o_proj: zero_matrix.dup,
    post_attention_layernorm: zero_vector,
    gate_proj: Array(Float32).new(width, 0.0_f32),
    up_proj: Array(Float32).new(width, 0.0_f32),
    down_proj: Array(Float32).new(width, 0.0_f32),
  )
end

describe ML::GGUF::Qwen3VLTextBlock do
  it "uses FP32 reciprocal power for text RoPE frequencies" do
    # Synthetic BF16 all-one inputs keep the pre-RoPE query exactly one. At
    # token 140, pair 1, theta=5e6, the current exp/log expression and FP32
    # reciprocal-power expression land on different BF16 RoPE outputs.
    # The expected pair is independently evaluated with FP32 pow, reciprocal,
    # angle, BF16 trig, and the block's BF16 multiply/add boundaries.
    width = 128
    token_count = 141
    config = ML::GGUF::Qwen3VLTextBlockConfig.new(
      hidden_dim: width,
      heads: 1,
      kv_heads: 1,
      head_dim: width,
      intermediate_dim: 1,
      rope_theta: 5_000_000.0_f32,
    )
    trace = Hash(String, Array(Float32)).new
    ML::GGUF::Qwen3VLTextBlock.forward(
      Array(Float32).new(token_count * width, 1.0_f32),
      Array(Bool).new(token_count, true),
      qwen3vl_text_block_spec_rope_weights,
      config,
      trace: trace,
    )

    offset = 140 * width
    trace["layers.0.self_attn.q_norm"][offset + 1].should eq(1.0_f32)
    trace["layers.0.self_attn.q_norm"][offset + 65].should eq(1.0_f32)
    trace["post_rope_q"][offset + 1].should eq(-0.9375_f32)
    trace["post_rope_q"][offset + 65].should eq(-1.0625_f32)
  end

  it "matches the PyTorch CPU BF16 RMSNorm reduction discriminator through forward" do
    # The selected oracle outputs were checked with both local PyTorch 2.5.1
    # and pinned PyTorch 2.6.0 CPU BF16 using the Qwen RMSNorm stages:
    # `xf=x.float(); (xf * rsqrt((xf*xf).mean(-1) + eps)).to(bf16) * weight`.
    # This is a compact formula fixture, not a full Qwen checkpoint trace.
    config = ML::GGUF::Qwen3VLTextBlockConfig.new(
      hidden_dim: 64,
      heads: 1,
      kv_heads: 1,
      head_dim: 64,
      intermediate_dim: 1,
      eps: 1e-6_f32,
    )
    trace = Hash(String, Array(Float32)).new
    ML::GGUF::Qwen3VLTextBlock.forward(
      qwen3vl_text_block_spec_reduction_input,
      [true],
      qwen3vl_text_block_spec_reduction_weights,
      config,
      trace: trace,
    )
    normalized = trace["layers.0.input_layernorm"]
    bf16_bits = [12, 13, 37].map do |index|
      (normalized[index].unsafe_as(UInt32) >> 16).to_u16
    end

    # Channel 13 is a neighboring control that already agrees on the current
    # implementation; channels 12 and 37 discriminate the reduction result.
    bf16_bits[1].should eq(0xbf19_u16)
    bf16_bits.should eq([0x3f82_u16, 0xbf19_u16, 0xc002_u16])
  end

  config = ML::GGUF::Qwen3VLTextBlockConfig.new(
    hidden_dim: 4,
    heads: 2,
    kv_heads: 1,
    head_dim: 2,
    intermediate_dim: 3,
    eps: 1e-6_f32,
    rope_theta: 10_000.0_f32,
  )

  it "consumes streamed SDPA between RoPE and the output projection" do
    block = ML::GGUF::Qwen3VLTextBlock
    weights = qwen3vl_text_block_spec_weights
    hidden = qwen3vl_text_block_spec_hidden
    mask = [false, true, false]
    sdpa = ML::GGUF::Qwen3VLTextBlockConfig.new(
      hidden_dim: 4, heads: 2, kv_heads: 1, head_dim: 2, intermediate_dim: 3,
      attention_arithmetic: ML::GGUF::Qwen3VLTextBlockConfig::AttentionArithmetic::SdpaF32)
    trace = {} of String => Array(Float32)
    expected = block.forward(hidden, mask, weights, sdpa, trace: trace)
    streamed = ->(q : Array(Float32), k : Array(Float32), v : Array(Float32), keys : Array(Bool)) {
      q.should eq(trace["post_rope_q"])
      k.should eq(trace["post_rope_k"])
      v.should eq(trace["layers.0.self_attn.v_proj"])
      keys.should eq(mask)
      trace["attended"]
    }
    streamed_trace = {} of String => Array(Float32)
    block.forward(hidden, mask, weights, sdpa, trace: streamed_trace,
      streamed_gqa_attention: streamed).should eq(expected)
    streamed_trace.should eq(trace)
    expect_raises(ArgumentError, "streamed GQA requires text-only SDPA") do
      block.forward(hidden, mask, weights, config, streamed_gqa_attention: streamed)
    end
    truncated = ->(_q : Array(Float32), _k : Array(Float32), _v : Array(Float32), _keys : Array(Bool)) { [] of Float32 }
    expect_raises(ArgumentError, "streamed GQA output shape mismatch") do
      block.forward(hidden, mask, weights, sdpa, streamed_gqa_attention: truncated)
    end
  end

  {% if flag?(:darwin) && flag?(:aarch64) %}
    it "retains ordered SDPA bits when four query heads share a key head" do
      block = ML::GGUF::Qwen3VLTextBlock
      tokens, heads, kv_heads, head_dim = 1025, 32, 8, 128
      grouped_config = ML::GGUF::Qwen3VLTextBlockConfig.new(
        hidden_dim: heads * head_dim, heads: heads, kv_heads: kv_heads, head_dim: head_dim,
        intermediate_dim: 1,
        attention_arithmetic: ML::GGUF::Qwen3VLTextBlockConfig::AttentionArithmetic::SdpaF32,
      )
      rng = Random.new(319_u64)
      q = Array(Float32).new(tokens * heads * head_dim) { block.round_bf16(rng.rand(-256..256).to_f32 / 257.0_f32) }
      k = Array(Float32).new(tokens * kv_heads * head_dim) { block.round_bf16(rng.rand(-256..256).to_f32 / 257.0_f32) }
      v = Array(Float32).new(k.size) { block.round_bf16(rng.rand(-256..256).to_f32 / 257.0_f32) }
      mask = Array(Bool).new(tokens) { |index| index % 113 == 2 || index == tokens - 1 }
      scale = 1.0_f32 / Math.sqrt(head_dim.to_f64).to_f32
      expected = Array(Float32).new(q.size, 0.0_f32)
      tokens.times do |query|
        heads.times do |head|
          block.sdpa_f32_causal_gqa_row(q, k, v, mask, expected, query, head, heads, kv_heads, head_dim, scale)
        end
      end
      actual = block.sdpa_for_spec(q, k, v, mask, grouped_config)
      actual_bytes = Bytes.new(actual.to_unsafe.as(UInt8*), actual.size * sizeof(Float32))
      expected_bytes = Bytes.new(expected.to_unsafe.as(UInt8*), expected.size * sizeof(Float32))
      (actual_bytes == expected_bytes).should be_true
    end

    it "matches ordered SDPA for long masked prompts with uneven head groups" do
      block = ML::GGUF::Qwen3VLTextBlock
      tokens = 1025
      heads = 10
      kv_heads = 2
      head_dim = 2
      hidden_dim = heads * head_dim
      kv_dim = kv_heads * head_dim
      long_config = ML::GGUF::Qwen3VLTextBlockConfig.new(
        hidden_dim: hidden_dim, heads: heads, kv_heads: kv_heads, head_dim: head_dim,
        intermediate_dim: 3,
        attention_arithmetic: ML::GGUF::Qwen3VLTextBlockConfig::AttentionArithmetic::SdpaF32,
      )
      weights = ML::GGUF::Qwen3VLTextBlockWeights.new(
        input_layernorm: Array(Float32).new(hidden_dim, 1.0_f32),
        q_proj: qwen3vl_text_block_spec_weight(hidden_dim, hidden_dim, 1),
        k_proj: qwen3vl_text_block_spec_weight(kv_dim, hidden_dim, 2),
        v_proj: qwen3vl_text_block_spec_weight(kv_dim, hidden_dim, 3),
        q_norm: Array(Float32).new(head_dim, 1.0_f32),
        k_norm: Array(Float32).new(head_dim, 1.0_f32),
        o_proj: qwen3vl_text_block_spec_weight(hidden_dim, hidden_dim, 4),
        post_attention_layernorm: Array(Float32).new(hidden_dim, 1.0_f32),
        gate_proj: qwen3vl_text_block_spec_weight(3, hidden_dim, 5),
        up_proj: qwen3vl_text_block_spec_weight(3, hidden_dim, 6),
        down_proj: qwen3vl_text_block_spec_weight(hidden_dim, 3, 7),
      )
      hidden = qwen3vl_text_block_spec_weight(tokens, hidden_dim, 8)
      mask = Array(Bool).new(tokens) { |index| index % 17 > 1 }
      serial = ->(q : Array(Float32), k : Array(Float32), v : Array(Float32), keys : Array(Bool)) do
        output = Array(Float32).new(q.size, 0.0_f32)
        scale = 1.0_f32 / Math.sqrt(head_dim.to_f64).to_f32
        tokens.times do |query|
          heads.times do |head|
            block.sdpa_f32_causal_gqa_row(q, k, v, keys, output, query, head, heads, kv_heads, head_dim, scale)
          end
        end
        output
      end
      serial_trace = {} of String => Array(Float32)
      parallel_trace = {} of String => Array(Float32)
      expected = block.forward(hidden, mask, weights, long_config, trace: serial_trace, streamed_gqa_attention: serial)
      actual = block.forward(hidden, mask, weights, long_config, trace: parallel_trace)
      parallel_trace["attended"].map(&.unsafe_as(UInt32)).should eq(serial_trace["attended"].map(&.unsafe_as(UInt32)))
      actual.map(&.unsafe_as(UInt32)).should eq(expected.map(&.unsafe_as(UInt32)))
    end
  {% end %}

  it "consumes streamed attention projections at the original BF16 boundaries" do
    block = ML::GGUF::Qwen3VLTextBlock
    weights = qwen3vl_text_block_spec_weights
    hidden = qwen3vl_text_block_spec_hidden
    mask = [true, false, true]
    trace = {} of String => Array(Float32)
    expected = block.forward(hidden, mask, weights, config, trace: trace)
    weights.q_proj.clear
    weights.k_proj.clear
    weights.v_proj.clear
    weights.o_proj.clear
    qkv = ->(input : Array(Float32), rows : Int32) {
      rows.should eq(mask.size)
      input.should eq(trace["layers.0.input_layernorm"])
      {q: trace["layers.0.self_attn.q_proj"], k: trace["layers.0.self_attn.k_proj"], v: trace["layers.0.self_attn.v_proj"]}
    }
    output = ->(input : Array(Float32), rows : Int32) {
      rows.should eq(mask.size)
      input.should eq(trace["attended"])
      trace["layers.0.self_attn.o_proj"]
    }
    streamed_trace = {} of String => Array(Float32)
    block.forward(hidden, mask, weights, config, trace: streamed_trace,
      streamed_attention_projections: {qkv: qkv, output: output}).should eq(expected)
    streamed_trace.should eq(trace)

    swapped = ->(input : Array(Float32), rows : Int32) {
      projected = qkv.call(input, rows)
      {q: projected[:k], k: projected[:q], v: projected[:v]}
    }
    expect_raises(ArgumentError, "streamed Q/K/V projection output shape mismatch") do
      block.forward(hidden, mask, weights, config, streamed_attention_projections: {qkv: swapped, output: output})
    end

    truncated = ->(_input : Array(Float32), _rows : Int32) { [] of Float32 }
    expect_raises(ArgumentError, "streamed o_proj output shape mismatch") do
      block.forward(hidden, mask, weights, config, streamed_attention_projections: {qkv: qkv, output: truncated})
    end

    explicit_backend = ML::GGUF::Qwen3VLTextBlockConfig.new(4, 2, 1, 2, 3,
      qkv_projection_backend: ML::GGUF::Qwen3VLTextBlockConfig::QKVProjectionBackend::Torch26Arm64Bf16)
    expect_raises(ArgumentError, "require the standard Q/K/V backend") do
      block.forward(hidden, mask, weights, explicit_backend, streamed_attention_projections: {qkv: qkv, output: output})
    end
  end

  it "consumes streamed gate and up outputs at the same BF16 boundaries as CPU outputs" do
    block = ML::GGUF::Qwen3VLTextBlock
    weights = qwen3vl_text_block_spec_weights
    hidden = qwen3vl_text_block_spec_hidden
    mask = [true, true, true]
    trace = {} of String => Array(Float32)
    expected = block.forward(hidden, mask, weights, config, trace: trace)
    weights.gate_proj.clear
    weights.up_proj.clear
    streamed = ->(input : Array(Float32), rows : Int32) {
      rows.should eq(mask.size)
      input.should eq(trace["layers.0.post_attention_layernorm"])
      {gate: trace["layers.0.mlp.gate_proj"], up: trace["layers.0.mlp.up_proj"]}
    }
    block.forward(hidden, mask, weights, config, streamed_gate_up_projection: streamed).should eq(expected)

    truncated = ->(_input : Array(Float32), _rows : Int32) {
      {gate: trace["layers.0.mlp.gate_proj"], up: [] of Float32}
    }
    expect_raises(ArgumentError, "gate/up projection output shape mismatch") do
      block.forward(hidden, mask, weights, config, streamed_gate_up_projection: truncated)
    end
  end

  it "matches an independent PyTorch BF16 tiny GQA decoder-layer oracle" do
    # Golden values were generated independently with PyTorch 2.6.0 CPU BF16
    # (the pinned reference venv) using F.linear, Qwen3-VL RMSNorm/RoPE/eager
    # GQA, F.silu, and residual ops. Reproduce from this spec's H/weight helper:
    # create every tensor with dtype=torch.bfloat16; RMSNorm is
    # `xf=x.float(); (xf*rsqrt((xf*xf).mean(-1,keepdim=True)+eps)).to(bf16)*w`;
    # use F.linear(x, W), reshape Q/K/V to [1,T,heads,D], per-head RMSNorm,
    # text arange RoPE with repeated half-frequencies and rotate_half; for each
    # query/head compute `(q @ k.T) * D**-0.5`, softmax visible causal keys in
    # float32 then cast to BF16, and multiply by V. Finish with O projection,
    # BF16 residual, post RMSNorm, `F.linear` gate/up, F.silu(gate)*up,
    # down projection, and BF16 residual. The fixture has 2 query heads sharing
    # 1 KV head and masks token 1.
    expected = [
      0.92578125_f32, -1.28125_f32, 0.72265625_f32, 0.46484375_f32,
      1.5546875_f32, -0.478515625_f32, -0.796875_f32, 1.375_f32,
      -1.40625_f32, 1.0_f32, 0.7734375_f32, -0.44140625_f32,
    ]

    actual = ML::GGUF::Qwen3VLTextBlock.forward(
      qwen3vl_text_block_spec_hidden,
      [true, false, true],
      qwen3vl_text_block_spec_weights,
      config,
    )

    actual.should eq(expected)
  end

  it "distinguishes the PyTorch SDPA F32-intermediate arithmetic from eager BF16" do
    # Oracle provenance: PyTorch 2.6.0 CPU BF16 for the block operations, using
    # the existing block's BF16 Q/K/V projection, normalization, and RoPE
    # materialization boundaries, followed by F.scaled_dot_product_attention
    # under SDPBackend.MATH with repeated GQA KV and a boolean causal/key mask.
    # SDPA keeps scores, softmax probabilities, and the weighted V sum in F32
    # before returning BF16. The existing RoPE boundary is intentionally held
    # fixed here; this isolates the attention arithmetic mode.
    expected = [
      0.92578125_f32, -1.28125_f32, 0.72265625_f32, 0.46484375_f32,
      1.5546875_f32, -0.478515625_f32, -0.796875_f32, 1.375_f32,
      -1.40625_f32, 0.99609375_f32, 0.7734375_f32, -0.447265625_f32,
    ]

    sdpa_config = ML::GGUF::Qwen3VLTextBlockConfig.new(
      hidden_dim: 4,
      heads: 2,
      kv_heads: 1,
      head_dim: 2,
      intermediate_dim: 3,
      eps: 1e-6_f32,
      rope_theta: 10_000.0_f32,
      attention_arithmetic: ML::GGUF::Qwen3VLTextBlockConfig::AttentionArithmetic::SdpaF32,
    )
    eager = ML::GGUF::Qwen3VLTextBlock.forward(
      qwen3vl_text_block_spec_hidden,
      [true, false, true],
      qwen3vl_text_block_spec_weights,
      config,
    )
    actual = ML::GGUF::Qwen3VLTextBlock.forward(
      qwen3vl_text_block_spec_hidden,
      [true, false, true],
      qwen3vl_text_block_spec_weights,
      sdpa_config,
    )

    actual.should eq(expected)
    actual.should_not eq(eager)
  end

  {% if flag?(:darwin) %}
    it "uses row-major Accelerate projections for non-square multi-token blocks within BF16 tolerance" do
      wide_weights = qwen3vl_text_block_spec_wide_weights
      hidden = qwen3vl_text_block_spec_wide_hidden
      scalar_config = ML::GGUF::Qwen3VLTextBlockConfig.new(
        hidden_dim: 6,
        heads: 3,
        kv_heads: 1,
        head_dim: 2,
        intermediate_dim: 5,
      )
      accelerated_config = ML::GGUF::Qwen3VLTextBlockConfig.new(
        hidden_dim: 6,
        heads: 3,
        kv_heads: 1,
        head_dim: 2,
        intermediate_dim: 5,
        projection_backend: ML::GGUF::Qwen3VLTextBlockConfig::ProjectionBackend::Accelerate,
      )
      scalar_trace = Hash(String, Array(Float32)).new
      accelerated_trace = Hash(String, Array(Float32)).new
      scalar = ML::GGUF::Qwen3VLTextBlock.forward(
        hidden, [true, false, true], wide_weights, scalar_config, trace: scalar_trace)
      accelerated = ML::GGUF::Qwen3VLTextBlock.forward(
        hidden, [true, false, true], wide_weights, accelerated_config, trace: accelerated_trace)

      # This fixture has three input rows and rectangular 5x6 / 6x5 SwiGLU
      # projections. A transposed-weight or column-major interpretation cannot
      # preserve these ordered module boundaries. The scale-aware BF16 tolerance
      # accommodates a different Float32 reduction tree while rejecting layout
      # mistakes; low 16-bit checks independently require BF16-rounded outputs.
      projection_boundaries = [
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.self_attn.o_proj",
        "layers.0.mlp.gate_proj",
        "layers.0.mlp.up_proj",
        "layers.0.mlp.down_proj",
        "layers.0",
      ]
      projection_boundaries.each do |name|
        scalar_trace[name].size.should eq(accelerated_trace[name].size)
        scalar_trace[name].zip(accelerated_trace[name]).each do |expected, actual|
          tolerance = Math.max(0.015625_f32, expected.abs * 0.015625_f32)
          actual.should be_close(expected, tolerance)
          (actual.unsafe_as(UInt32) & 0x0000_ffff_u32).should eq(0_u32)
        end
      end
      scalar.size.should eq(18)
      accelerated.size.should eq(18)
    end
  {% else %}
    it "fails closed when Accelerate projections are explicitly requested off macOS" do
      config = ML::GGUF::Qwen3VLTextBlockConfig.new(
        hidden_dim: 6,
        heads: 3,
        kv_heads: 1,
        head_dim: 2,
        intermediate_dim: 5,
        projection_backend: ML::GGUF::Qwen3VLTextBlockConfig::ProjectionBackend::Accelerate,
      )

      expect_raises(ArgumentError, /Accelerate projection backend requires macOS/) do
        ML::GGUF::Qwen3VLTextBlock.forward(
          qwen3vl_text_block_spec_wide_hidden,
          [true, false, true],
          qwen3vl_text_block_spec_wide_weights,
          config,
        )
      end
    end
  {% end %}

  it "captures copied BF16 module boundaries when a trace sink is supplied" do
    expected_sizes = {
      "layer0_input"                      => 12,
      "layers.0.input_layernorm"          => 12,
      "layers.0.self_attn.q_proj"         => 12,
      "layers.0.self_attn.k_proj"         => 6,
      "layers.0.self_attn.v_proj"         => 6,
      "layers.0.self_attn.q_norm"         => 12,
      "layers.0.self_attn.k_norm"         => 6,
      "post_rope_q"                       => 12,
      "post_rope_k"                       => 6,
      "attended"                          => 12,
      "layers.0.self_attn.o_proj"         => 12,
      "layers.0.post_attention_layernorm" => 12,
      "layers.0.mlp.gate_proj"            => 9,
      "layers.0.mlp.up_proj"              => 9,
      "layers.0.mlp.down_proj"            => 12,
      "layers.0"                          => 12,
    }
    trace = Hash(String, Array(Float32)).new
    untraced = ML::GGUF::Qwen3VLTextBlock.forward(
      qwen3vl_text_block_spec_hidden,
      [true, false, true],
      qwen3vl_text_block_spec_weights,
      config,
    )
    traced = ML::GGUF::Qwen3VLTextBlock.forward(
      qwen3vl_text_block_spec_hidden,
      [true, false, true],
      qwen3vl_text_block_spec_weights,
      config,
      trace: trace,
    )

    traced.should eq(untraced)
    trace.keys.sort.should eq(expected_sizes.keys.sort)
    expected_sizes.each do |name, size|
      trace[name].size.should eq(size)
    end
    trace["layers.0"].should eq(traced)
    trace["layers.0"][0] = -99.0_f32
    traced.should eq(untraced)
  end

  it "does not let a masked key row affect a later visible query" do
    hidden = qwen3vl_text_block_spec_hidden
    baseline = ML::GGUF::Qwen3VLTextBlock.forward(
      hidden, [true, false, true], qwen3vl_text_block_spec_weights, config,
    )
    changed_masked_key = hidden.dup
    changed_masked_key[4] = 6.0_f32
    changed_masked_key[5] = -7.0_f32
    changed_masked_key[6] = 8.0_f32
    changed_masked_key[7] = -9.0_f32
    changed = ML::GGUF::Qwen3VLTextBlock.forward(
      changed_masked_key, [true, false, true], qwen3vl_text_block_spec_weights, config,
    )

    changed[8, 4].should eq(baseline[8, 4])
  end

  it "uses raw text arange positions even where the attention mask is zero" do
    ML::GGUF::Qwen3VLTextBlock.text_only_position_ids(4).should eq([0, 1, 2, 3])
  end

  it "uses the pinned Qwen3-VL M-RoPE axis sections for visual positions" do
    width = 128
    multimodal_config = ML::GGUF::Qwen3VLTextBlockConfig.new(
      hidden_dim: width,
      heads: 1,
      kv_heads: 1,
      head_dim: width,
      intermediate_dim: 1,
      rope_theta: 5_000_000.0_f32,
    )
    trace = Hash(String, Array(Float32)).new
    ML::GGUF::Qwen3VLTextBlock.forward(
      Array(Float32).new(width, 1.0_f32),
      [true],
      qwen3vl_text_block_spec_rope_weights,
      multimodal_config,
      position_ids: [{7, 11, 13}],
      trace: trace,
    )

    q = trace["layers.0.self_attn.q_norm"]
    rotated = trace["post_rope_q"]
    # Pair 1 selects height, pair 2 selects width, and the first pair after
    # the 60-slot spatial sections falls back to time.
    [
      {pair: 1, position: 11},
      {pair: 2, position: 13},
      {pair: 60, position: 7},
    ].each do |entry|
      pair = entry[:pair]
      angle = (entry[:position].to_f32 * (1.0_f32 / (5_000_000.0_f32 ** ((2 * pair).to_f32 / width.to_f32)))).to_f32
      cos = qwen3vl_text_block_spec_bf16(Math.cos(angle.to_f64).to_f32)
      sin = qwen3vl_text_block_spec_bf16(Math.sin(angle.to_f64).to_f32)
      first = qwen3vl_text_block_spec_bf16(q[pair])
      second = qwen3vl_text_block_spec_bf16(q[pair + width // 2])
      expected_first = qwen3vl_text_block_spec_bf16(
        qwen3vl_text_block_spec_bf16(first * cos) +
        qwen3vl_text_block_spec_bf16(-second * sin)
      )
      expected_second = qwen3vl_text_block_spec_bf16(
        qwen3vl_text_block_spec_bf16(second * cos) +
        qwen3vl_text_block_spec_bf16(first * sin)
      )
      rotated[pair].should eq(expected_first)
      rotated[pair + width // 2].should eq(expected_second)
    end
  end

  it "adds DeepStack features only at the supplied visual slots" do
    base = ML::GGUF::Qwen3VLTextBlock.forward(
      qwen3vl_text_block_spec_hidden,
      [true, true, true],
      qwen3vl_text_block_spec_weights,
      config,
    )
    features = [0.5_f32, -0.25_f32, 0.25_f32, 1.0_f32]
    actual = ML::GGUF::Qwen3VLTextBlock.forward(
      qwen3vl_text_block_spec_hidden,
      [true, true, true],
      qwen3vl_text_block_spec_weights,
      config,
      visual_token_mask: [false, true, false],
      deepstack_visual_embeds: features,
    )

    4.times do |column|
      index = 4 + column
      expected = qwen3vl_text_block_spec_bf16(
        qwen3vl_text_block_spec_bf16(base[index]) +
        qwen3vl_text_block_spec_bf16(features[column])
      )
      actual[index].should eq(expected)
    end
    actual[0, 4].should eq(base[0, 4])
    actual[8, 4].should eq(base[8, 4])
  end

  it "rejects a DeepStack feature array that does not match visual rows" do
    expect_raises(ArgumentError, /deepstack_visual_embeds size mismatch/) do
      ML::GGUF::Qwen3VLTextBlock.forward(
        qwen3vl_text_block_spec_hidden,
        [true, true, true],
        qwen3vl_text_block_spec_weights,
        config,
        visual_token_mask: [false, true, false],
        deepstack_visual_embeds: [0.0_f32],
      )
    end
  end

  it "rejects input and mask shapes that are not one-batch token rows" do
    expect_raises(ArgumentError, /hidden_states size mismatch/) do
      ML::GGUF::Qwen3VLTextBlock.forward(
        [0.0_f32] * 11, [true, true, true], qwen3vl_text_block_spec_weights, config,
      )
    end

    expect_raises(ArgumentError, /attention_mask size mismatch/) do
      ML::GGUF::Qwen3VLTextBlock.forward(
        qwen3vl_text_block_spec_hidden,
        [true, true],
        qwen3vl_text_block_spec_weights,
        config,
      )
    end
  end
end
