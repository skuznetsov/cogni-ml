require "./spec_helper"
require "../src/ml/models/qwen4/cpu/attention"
require "../src/ml/models/qwen4/metal/attention"
require "../src/ml/metal/process_lease"

private record Qwen4AttentionFixtureData,
  projections : Hash(String, Array(Float32)),
  vectors : Hash(String, Array(Float32))

private class Qwen4AttentionFixtureWeights
  def initialize(@data : Qwen4AttentionFixtureData)
  end

  def project(name : String, input : Array(Float32)) : Array(Float32)
    matrix = @data.projections[name]
    raise ArgumentError.new("fixture projection width mismatch for #{name}") unless matrix.size % input.size == 0
    out_dim = matrix.size // input.size
    Array(Float32).new(out_dim) do |row|
      input.size.times.sum(0_f32) { |column| matrix[row * input.size + column] * input[column] }
    end
  end

  def vector(name : String) : Array(Float32)
    @data.vectors[name].dup
  end
end

private def qwen4_attention_fixture_data : Qwen4AttentionFixtureData
  projections = {
    "attn_q.weight"         => [1_f32, 0_f32, 0_f32, 0_f32],
    "attn_k.weight"         => [1_f32, 0_f32],
    "attn_v.weight"         => [0_f32, 1_f32],
    "attn_output.weight"    => [1_f32, 0_f32],
    "indexer.q_proj.weight" => [1_f32, 0_f32],
    "indexer.k_proj.weight" => [1_f32, 0_f32],
  } of String => Array(Float32)
  vectors = {
    "attn_q_norm.weight"    => [1_f32],
    "attn_k_norm.weight"    => [1_f32],
    "indexer.q_norm.weight" => [1_f32],
    "indexer.k_norm.weight" => [1_f32],
  } of String => Array(Float32)
  Qwen4AttentionFixtureData.new(projections, vectors)
end

private def qwen4_rope_attention_fixture_data : Qwen4AttentionFixtureData
  projections = {
    "attn_q.weight"         => [1_f32, 0_f32, 0_f32, 0_f32, 0_f32, 0_f32, 0_f32, 0_f32],
    "attn_k.weight"         => [1_f32, 0_f32, 0_f32, 0_f32],
    "attn_v.weight"         => [0_f32, 1_f32, 0_f32, 0_f32],
    "attn_output.weight"    => [1_f32, 0_f32, 0_f32, 1_f32],
    "indexer.q_proj.weight" => [1_f32, 0_f32, 0_f32, 0_f32],
    "indexer.k_proj.weight" => [1_f32, 0_f32, 0_f32, 0_f32],
  } of String => Array(Float32)
  vectors = {
    "attn_q_norm.weight"    => [1_f32, 1_f32],
    "attn_k_norm.weight"    => [1_f32, 1_f32],
    "indexer.q_norm.weight" => [1_f32, 1_f32],
    "indexer.k_norm.weight" => [1_f32, 1_f32],
  } of String => Array(Float32)
  Qwen4AttentionFixtureData.new(projections, vectors)
end

private def qwen4_gqa_attention_fixture_data : Qwen4AttentionFixtureData
  projections = {
    "attn_q.weight"         => [1_f32, 0_f32, 0_f32, 0_f32, -1_f32, 0_f32, 0_f32, 0_f32],
    "attn_k.weight"         => [1_f32, 0_f32],
    "attn_v.weight"         => [0_f32, 1_f32],
    "attn_output.weight"    => [1_f32, 0_f32, 0_f32, 1_f32],
    "indexer.q_proj.weight" => [1_f32, 0_f32, -1_f32, 0_f32],
    "indexer.k_proj.weight" => [1_f32, 0_f32],
  } of String => Array(Float32)
  vectors = {
    "attn_q_norm.weight"    => [1_f32],
    "attn_k_norm.weight"    => [1_f32],
    "indexer.q_norm.weight" => [1_f32],
    "indexer.k_norm.weight" => [1_f32],
  } of String => Array(Float32)
  Qwen4AttentionFixtureData.new(projections, vectors)
end

private def qwen4_sparse_attention_config : ML::GGUF::Qwen4::AttentionConfig
  ML::GGUF::Qwen4::AttentionConfig.new(
    n_embd: 2,
    n_head: 1,
    n_head_kv: 1,
    head_dim: 1,
    index_n_head: 1,
    index_head_dim: 1,
    indexer_top_k: 2,
    compress_ratio: 2,
    rope_dim: 0,
    rope_freq_base: 10_000_000_f32,
    rms_eps: 1.0e-6_f32,
  )
end

private def qwen4_rope_attention_config : ML::GGUF::Qwen4::AttentionConfig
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

private def qwen4_gqa_attention_config : ML::GGUF::Qwen4::AttentionConfig
  ML::GGUF::Qwen4::AttentionConfig.new(
    n_embd: 2,
    n_head: 2,
    n_head_kv: 1,
    head_dim: 1,
    index_n_head: 2,
    index_head_dim: 1,
    indexer_top_k: 2,
    compress_ratio: 2,
    rope_dim: 0,
    rope_freq_base: 10_000_000_f32,
    rms_eps: 1.0e-6_f32,
  )
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias Qwen4MetalAttention = ML::GGUF::Qwen4::Metal::AttentionBlock
  private alias Qwen4AttentionView = ML::GGUF::Qwen4::Metal::ExpertProjection::View

  private class Qwen4MetalAttentionFixtureWeights
    private SOURCE = <<-METAL
      #include <metal_stdlib>
      using namespace metal;
      kernel void qwen4_attention_fixture_projection(
          device const float *weights [[buffer(0)]],
          device const float *input [[buffer(1)]],
          device float *output [[buffer(2)]],
          constant uint &input_dim [[buffer(3)]],
          constant uint &output_dim [[buffer(4)]],
          uint row [[thread_position_in_grid]]) {
        if (row >= output_dim) return;
        float sum = 0.0f;
        for (uint column = 0; column < input_dim; ++column) {
          sum += weights[row * input_dim + column] * input[column];
        }
        output[row] = sum;
      }
      METAL

    @buffers : Array(ML::MetalBuffer) = [] of ML::MetalBuffer
    @projection_views : Hash(String, Qwen4AttentionView) = {} of String => Qwen4AttentionView
    @vector_views : Hash(String, Qwen4AttentionView) = {} of String => Qwen4AttentionView
    @encoder : ML::Metal::ComputeEncoder?

    def initialize(data : Qwen4AttentionFixtureData)
      data.projections.each do |name, values|
        buffer = ML::MetalBuffer.from_array(values)
        @buffers << buffer
        @projection_views[name] = Qwen4AttentionView.new(buffer)
      end
      data.vectors.each do |name, values|
        buffer = ML::MetalBuffer.from_array(values)
        @buffers << buffer
        @vector_views[name] = Qwen4AttentionView.new(buffer)
      end
    end

    def bind_encoder(encoder : ML::Metal::ComputeEncoder) : Nil
      @encoder = encoder
    end

    def vector(name : String) : Qwen4AttentionView
      @vector_views[name]
    end

    def project(name : String, input : Qwen4AttentionView, output : Qwen4AttentionView,
                in_dim : Int32, out_dim : Int32) : Nil
      encoder = @encoder.not_nil!
      @projection_views[name].validate!(in_dim.to_i64 * out_dim * sizeof(Float32), "fixture weights")
      input.validate!(in_dim.to_i64 * sizeof(Float32), "fixture input")
      output.validate!(out_dim.to_i64 * sizeof(Float32), "fixture output")
      encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_attention_fixture_projection", SOURCE))
      encoder.set_buffer(@projection_views[name].buffer, 0, offset: @projection_views[name].offset)
      encoder.set_buffer(input.buffer, 1, offset: input.offset)
      encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
      encoder.set_value(in_dim.to_u32, 3)
      encoder.set_value(out_dim.to_u32, 4)
      encoder.dispatch_1d(out_dim)
    end

    def close : Nil
      @buffers.reverse_each &.release
      @buffers.clear
    end
  end

  private def qwen4_attention_metal_step(
    block : Qwen4MetalAttention,
    weights : Qwen4MetalAttentionFixtureWeights,
    input : ML::MetalBuffer,
    output : ML::MetalBuffer,
    workspace : ML::MetalBuffer,
    position : Int32,
  ) : Nil
    command = ML::Metal::CommandBuffer.new
    encoder = ML::Metal::ComputeEncoder.new(command)
    begin
      weights.bind_encoder(encoder)
      block.encode(encoder, weights, Qwen4AttentionView.new(input), Qwen4AttentionView.new(output),
        Qwen4AttentionView.new(workspace), position)
    ensure
      encoder.end_encoding
    end
    command.commit_and_wait
  end

  private def qwen4_attention_check_metal_parity(
    config : ML::GGUF::Qwen4::AttentionConfig,
    data : Qwen4AttentionFixtureData,
    inputs : Array(Array(Float32)),
  ) : Bool
    lease = ML::Metal::ProcessLease.acquire
    buffers = [] of ML::MetalBuffer
    block : Qwen4MetalAttention? = nil
    weights : Qwen4MetalAttentionFixtureWeights? = nil
    begin
      return false unless ML::Metal::Device.init!

      cpu_weights = Qwen4AttentionFixtureWeights.new(data)
      cpu_state = ML::GGUF::Qwen4::AttentionState.new(config, inputs.size.to_i32)
      block = Qwen4MetalAttention.new(config, inputs.size.to_i32)
      weights = Qwen4MetalAttentionFixtureWeights.new(data)
      input_buffer = ML::MetalBuffer.new(config.n_embd.to_i64 * sizeof(Float32))
      output_buffer = ML::MetalBuffer.new(config.n_embd.to_i64 * sizeof(Float32))
      workspace_buffer = ML::MetalBuffer.new(block.workspace_bytes, ML::StorageMode::Private)
      buffers.concat({input_buffer, output_buffer, workspace_buffer})

      inputs.each_with_index do |input, position|
        input_buffer.write(input)
        expected = ML::GGUF::Qwen4::Attention.forward(cpu_weights, config, cpu_state, input, position.to_i32)
        qwen4_attention_metal_step(block.not_nil!, weights.not_nil!, input_buffer, output_buffer,
          workspace_buffer, position.to_i32)
        actual = output_buffer.read(config.n_embd)
        actual.each_with_index do |value, index|
          value.to_f64.should be_close(expected[index].to_f64, 5.0e-4 + expected[index].abs.to_f64 * 2.0e-4)
        end
      end
      true
    ensure
      weights.try &.close
      block.try &.close
      buffers.reverse_each &.release
      lease.close
    end
  end

  describe Qwen4MetalAttention do
    it "matches the CPU scorer across the sparse top-k boundary, including ties and the tail" do
      # The two positive pools tie after the third completed pool. The CPU
      # scorer resolves that tie by selecting the earlier pool; the last token
      # remains in the incomplete tail and is always attended.
      inputs = [
        [1_f32, 10_f32], [1_f32, 10_f32],
        [-1_f32, 100_f32], [-1_f32, 100_f32],
        [1_f32, 30_f32], [1_f32, 30_f32],
        [-1_f32, 40_f32],
      ]
      unless qwen4_attention_check_metal_parity(qwen4_sparse_attention_config, qwen4_attention_fixture_data, inputs)
        pending!("Metal device is unavailable")
        next
      end
    end

    it "matches the CPU scorer when RoPE positions rotate Q, K, and pooled index keys" do
      inputs = [
        [1_f32, 10_f32], [1_f32, 20_f32],
        [-1_f32, 80_f32], [-1_f32, 100_f32],
        [-1_f32, 120_f32], [1_f32, 30_f32],
        [1_f32, 40_f32],
      ]
      unless qwen4_attention_check_metal_parity(qwen4_rope_attention_config, qwen4_rope_attention_fixture_data, inputs)
        pending!("Metal device is unavailable")
        next
      end
    end

    it "matches the CPU scorer for multiple query heads sharing one KV head" do
      inputs = [
        [1_f32, 10_f32], [-1_f32, 30_f32],
        [-1_f32, 100_f32], [1_f32, 20_f32],
        [1_f32, 70_f32], [-1_f32, 40_f32],
        [1_f32, 55_f32],
      ]
      unless qwen4_attention_check_metal_parity(qwen4_gqa_attention_config, qwen4_gqa_attention_fixture_data, inputs)
        pending!("Metal device is unavailable")
        next
      end
    end
  end
{% end %}
