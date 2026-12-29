require "spec"
require "./g32_stage_labels"

private alias Labels = Dory2Reference::G32::StageLabels

private def stage_label_layout : ML::Dory2::Layout
  metadata = {
    "general.architecture"                   => "dory2",
    "dory2.block_count"                      => 3_u32,
    "dory2.input_layer_count"                => 1_u32,
    "dory2.recurrent_layer_count"            => 1_u32,
    "dory2.output_layer_count"               => 1_u32,
    "dory2.num_loops"                        => 1_u32,
    "dory2.layer_pattern"                    => "M*-",
    "dory2.recurrent_kv_cache_mode"          => "per_loop",
    "dory2.loop_conditioning.hidden_size"    => 2_u32,
    "dory2.loop_conditioning.max_loops"      => 1_u32,
    "dory2.loop_adapter_rank"                => 2_u32,
    "dory2.loop_input_mixing"                => true,
    "dory2.embedding_length"                 => 4_u32,
    "tokenizer.ggml.tokens"                  => Array(ML::GGUF::Value).new(4) { |i| "token#{i}".as(ML::GGUF::Value) },
    "dory2.context_length"                   => 16_u32,
    "dory2.feed_forward_length"              => 8_u32,
    "dory2.attention.head_count"             => 1_u32,
    "dory2.attention.head_count_kv"          => 1_u32,
    "dory2.attention.key_length"             => 4_u32,
    "dory2.attention.value_length"           => 4_u32,
    "dory2.attention.layer_norm_rms_epsilon" => 1e-5_f32,
    "dory2.ssm.conv_kernel"                  => 2_u32,
    "dory2.ssm.inner_size"                   => 2_u32,
    "dory2.ssm.state_size"                   => 2_u32,
    "dory2.ssm.time_step_rank"               => 1_u32,
    "dory2.ssm.group_count"                  => 1_u32,
    "dory2.ssm.householder_count"            => 1_u32,
  } of String => ML::GGUF::Value
  ML::Dory2::Config.new(metadata).layout(1)
end

private def stage_label_passes : Array(Labels::Pass)
  producer = ML::Dory2::Metal::DecodeUnpack::PRODUCER_RESIDUAL
  gdp_out = producer ? "dory2_mv_q4_k_residual_add" : "dory2_mv_q4_k_decode"
  ffn_down = producer ? "dory2_mv_q4_k_residual_gate" : "dory2_mv_q4_k_decode"
  [
    {stage: "other", layer: 0, pipeline: "dory2_rms", calls: 1, ticks: 1_u64},
    {stage: "gdp_in", layer: 0, pipeline: "dory2_gdp_q4_k_decode", calls: 1, ticks: 2_u64},
    {stage: "gdp_core", layer: 0, pipeline: "dory2_gdp_conv", calls: 1, ticks: 3_u64},
    {stage: "gdp_core", layer: 0, pipeline: "dory2_gdp_delta_simd", calls: 1, ticks: 3_u64},
    {stage: "gdp_core", layer: 0, pipeline: "dory2_gdp_post_384", calls: 1, ticks: 3_u64},
    {stage: "gdp_out", layer: 0, pipeline: gdp_out, calls: 1, ticks: 4_u64},
    {stage: "other", layer: 1, pipeline: "dory2_attention", calls: 1, ticks: 5_u64},
    {stage: "other", layer: 2, pipeline: "dory2_rms", calls: 1, ticks: 6_u64},
    {stage: "ffn_up", layer: 2, pipeline: "dory2_mv_q4_k_relu2", calls: 1, ticks: 7_u64},
    {stage: "ffn_down", layer: 2, pipeline: ffn_down, calls: 1, ticks: 8_u64},
    {stage: "other", layer: 2, pipeline: "dory2_add", calls: 1, ticks: 9_u64},
  ] of Labels::Pass
end

describe Labels do
  it "restores nested labels after success and exceptions" do
    Labels.stage.should eq("other")
    Labels.layer.should eq(-1)
    Labels.scope("ffn_up", 7) do
      Labels.stage.should eq("ffn_up")
      Labels.layer.should eq(7)
      expect_raises(Exception, "inner failure") do
        Labels.scope("gdp_core", 8) do
          Labels.stage.should eq("gdp_core")
          Labels.layer.should eq(8)
          raise "inner failure"
        end
      end
      Labels.stage.should eq("ffn_up")
      Labels.layer.should eq(7)
    end
    Labels.stage.should eq("other")
    Labels.layer.should eq(-1)
  end

  it "accepts a full layout visit and rejects missing or out-of-order labels" do
    layout = stage_label_layout
    passes = stage_label_passes
    layout.layers.map(&.kind).should eq([ML::Dory2::LayerKind::Gdp, ML::Dory2::LayerKind::Attention, ML::Dory2::LayerKind::Mlp])
    Labels.validate!(passes, layout, false)

    missing = passes.reject { |pass| pass[:stage] == "gdp_core" }
    expect_raises(ArgumentError) { Labels.validate!(missing, layout, false) }

    out_of_order = passes.dup
    out_of_order[6] = {stage: "other", layer: 2, pipeline: "dory2_attention", calls: 1, ticks: 5_u64}
    expect_raises(ArgumentError) { Labels.validate!(out_of_order, layout, false) }
  end

  it "accepts native fallback and only the enabled packed GDP input" do
    layout = stage_label_layout
    passes = stage_label_passes
    passes[1] = passes[1].merge(pipeline: "dory2_gdp_q6_k_decode")
    Labels.validate!(passes, layout, false)
    passes[1] = passes[1].merge(pipeline: "dory2_gdp_q6_k_decode_slim")
    {% if flag?(:dory2_gdp_slim) %}
      Labels.validate!(passes, layout, false)
    {% else %}
      expect_raises(ArgumentError) { Labels.validate!(passes, layout, false) }
    {% end %}
    passes[1] = passes[1].merge(pipeline: "dory2_gdp_q4_k_decode_slim")
    expect_raises(ArgumentError) { Labels.validate!(passes, layout, false) }
    passes[1] = passes[1].merge(pipeline: "dory2_gdp_q6_k_decode_plane")
    {% if flag?(:dory2_gdp_plane) %}
      Labels.validate!(passes, layout, false)
    {% else %}
      expect_raises(ArgumentError) { Labels.validate!(passes, layout, false) }
    {% end %}
    passes[1] = passes[1].merge(pipeline: "dory2_gdp_q4_k_decode_plane")
    expect_raises(ArgumentError) { Labels.validate!(passes, layout, false) }
  end

  it "requires the requested G32 decoder on selected physical layers only" do
    layout = stage_label_layout
    passes = stage_label_passes
    selected = Set{2}
    expect_raises(ArgumentError) { Labels.validate!(passes, layout, false, selected, decoder: "six") }
    passes[8] = passes[8].merge(pipeline: "dory2_g32_stripe_up")
    Labels.validate!(passes, layout, false, selected)
    expect_raises(ArgumentError) { Labels.validate!(passes, layout, false, selected, decoder: "six") }
    passes[8] = passes[8].merge(pipeline: "dory2_g32_six_up")
    Labels.validate!(passes, layout, false, selected, decoder: "six")
    expect_raises(ArgumentError) { Labels.validate!(passes, layout, false, selected) }
    expect_raises(ArgumentError) { Labels.validate!(passes, layout, false, Set{1}, decoder: "six") }
    expect_raises(ArgumentError) { Labels.validate!(passes, layout, false, selected, decoder: "transition") }
    passes[8] = passes[8].merge(pipeline: "dory2_g32_transition_up")
    Labels.validate!(passes, layout, false, selected, decoder: "transition")
    expect_raises(ArgumentError) { Labels.validate!(passes, layout, false, selected, decoder: "six") }
    expect_raises(ArgumentError) { Labels.validate!(passes, layout, false, selected, decoder: "other") }
  end

  it "rejects gated and ungated epilogues on the wrong sections" do
    {5 => "dory2_mv_q4_k_residual_gate", 9 => "dory2_mv_q4_k_residual_add"}.each do |slot, pipeline|
      passes = stage_label_passes
      passes[slot] = passes[slot].merge(pipeline: pipeline)
      expect_raises(ArgumentError) { Labels.validate!(passes, stage_label_layout, false) }
    end
  end

  it "rejects mislabeled, zero-time, wrong-layout and merged fine samples" do
    layout = stage_label_layout
    passes = stage_label_passes
    [
      passes[8].merge(stage: "gdp_in"),
      passes[8].merge(ticks: 0_u64),
      passes[8].merge(pipeline: "dory2_g32_stripe_up"),
      passes[8].merge(calls: 2),
    ].each do |invalid|
      corrupted = passes.dup
      corrupted[8] = invalid
      expect_raises(ArgumentError) { Labels.validate!(corrupted, layout, false) }
    end
    passes[2] = passes[2].merge(pipeline: "dory2_gdp_conv|dory2_gdp_delta_simd|dory2_gdp_post_384", calls: 3)
    passes.delete_at(3, 2)
    Labels.validate!(passes, layout, true)
    passes.insert(7, passes[6])
    expect_raises(ArgumentError) { Labels.validate!(passes, layout, true) }
  end
end
