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

private def qwen4_qsa_attention_config(top_k : Int32 = 12, compress_ratio : Int32 = 4) : ML::GGUF::Qwen4::AttentionConfig
  ML::GGUF::Qwen4::AttentionConfig.new(
    n_embd: 8,
    n_head: 16,
    n_head_kv: 2,
    head_dim: 256,
    index_n_head: 4,
    index_head_dim: 128,
    indexer_top_k: top_k,
    compress_ratio: compress_ratio,
    rope_dim: 64,
    rope_freq_base: 10_000_000_f32,
    rms_eps: 1.0e-6_f32,
  )
end

private def qwen4_qsa_key_coefficient(kv_head : Int32, dim : Int32, column : Int32) : Float32
  (((kv_head * 11 + dim * 7 + column * 13) % 29) - 14).to_f32 * 0.018_f32
end

private def qwen4_qsa_fixture_data : Qwen4AttentionFixtureData
  n_embd = 8
  head_dim = 256
  n_head = 16
  n_kv = 2
  index_heads = 4
  index_dim = 128
  q_width = n_head * head_dim
  kv_width = n_kv * head_dim
  q_gate = Array(Float32).new(q_width * 2 * n_embd, 0_f32)
  key = Array(Float32).new(kv_width * n_embd, 0_f32)
  value = Array(Float32).new(kv_width * n_embd, 0_f32)
  index_query = Array(Float32).new(index_heads * index_dim * n_embd, 0_f32)
  index_key = Array(Float32).new(index_dim * n_embd, 0_f32)
  output = Array(Float32).new(n_embd * q_width, 0_f32)

  n_kv.times do |kv_head|
    head_dim.times do |dim|
      n_embd.times do |column|
        key[(kv_head * head_dim + dim) * n_embd + column] =
          qwen4_qsa_key_coefficient(kv_head.to_i32, dim.to_i32, column.to_i32)
        value[(kv_head * head_dim + dim) * n_embd + column] =
          (((kv_head * 19 + dim * 5 + column * 11) % 31) - 15).to_f32 * 0.025_f32
      end
    end
  end

  n_head.times do |head|
    kv_head = head // 8
    local_head = head % 8
    head_dim.times do |dim|
      q_row = head * 2 * head_dim + dim
      gate_row = q_row + head_dim
      n_embd.times do |column|
        coefficient = qwen4_qsa_key_coefficient(kv_head.to_i32, dim.to_i32, column.to_i32)
        if local_head > 0
          perturbation = ((local_head * (dim % 7 + 1) + column * 3) % 11) - 5
          coefficient += perturbation.to_f32 * 0.0003_f32
        end
        q_gate[q_row * n_embd + column] = coefficient
        q_gate[gate_row * n_embd + column] = if column == 0
                                               (1 + dim % 5).to_f32 * 0.012_f32
                                             else
                                               0_f32
                                             end
      end
    end
  end

  (index_heads * index_dim).times do |row|
    n_embd.times do |column|
      index_query[row * n_embd + column] =
        ((((row * 7 + column * 13) % 37) - 18).to_f32 * 0.013_f32)
    end
  end
  index_dim.times do |row|
    n_embd.times do |column|
      index_key[row * n_embd + column] =
        ((((row * 11 + column * 5) % 31) - 15).to_f32 * 0.017_f32)
    end
  end

  # Each output observes a different query head across both KV groups.
  n_embd.times do |row|
    head = row * 2
    dim = (row * 29 + 7) % head_dim
    output[row * q_width + head * head_dim + dim] = 0.65_f32
    output[row * q_width + head * head_dim + (dim + 1) % head_dim] = -0.2_f32
  end

  projections = {
    "attn_q.weight"         => q_gate,
    "attn_k.weight"         => key,
    "attn_v.weight"         => value,
    "attn_output.weight"    => output,
    "indexer.q_proj.weight" => index_query,
    "indexer.k_proj.weight" => index_key,
  } of String => Array(Float32)
  vectors = {
    "attn_q_norm.weight"    => Array(Float32).new(head_dim, 1_f32),
    "attn_k_norm.weight"    => Array(Float32).new(head_dim, 1_f32),
    "indexer.q_norm.weight" => Array(Float32).new(index_dim, 1_f32),
    "indexer.k_norm.weight" => Array(Float32).new(index_dim, 1_f32),
  } of String => Array(Float32)
  Qwen4AttentionFixtureData.new(projections, vectors)
end

private def qwen4_qsa_input(row : Int32) : Array(Float32)
  Array(Float32).new(8) do |column|
    (((row * 11 + column * 7) % 17) - 8).to_f32 * 0.04_f32
  end
end

private def qwen4_qsa_positions : Array(Int32)
  [3, 5, 8, 12, 17, 23, 30, 33, 37, 40, 43, 47] of Int32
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
          constant uint &tokens [[buffer(5)]],
          uint3 grid [[thread_position_in_grid]]) {
        const uint row = grid.x;
        const uint token = grid.y;
        if (row >= output_dim || token >= tokens) return;
        float sum = 0.0f;
        for (uint column = 0; column < input_dim; ++column) {
          sum += weights[row * input_dim + column] * input[token * input_dim + column];
        }
        output[token * output_dim + row] = sum;
      }
      METAL

    @buffers : Array(ML::MetalBuffer) = [] of ML::MetalBuffer
    @projection_views : Hash(String, Qwen4AttentionView) = {} of String => Qwen4AttentionView
    @vector_views : Hash(String, Qwen4AttentionView) = {} of String => Qwen4AttentionView
    @encoder : ML::Metal::ComputeEncoder?
    getter index_query_projections = 0
    getter index_key_projections = 0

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
                in_dim : Int32, out_dim : Int32, tokens : Int32 = 1) : Nil
      @index_query_projections += 1 if name == "indexer.q_proj.weight"
      @index_key_projections += 1 if name == "indexer.k_proj.weight"
      encoder = @encoder.not_nil!
      @projection_views[name].validate!(in_dim.to_i64 * out_dim * sizeof(Float32), "fixture weights")
      input.validate!(in_dim.to_i64 * tokens * sizeof(Float32), "fixture input")
      output.validate!(out_dim.to_i64 * tokens * sizeof(Float32), "fixture output")
      encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_attention_fixture_projection", SOURCE))
      encoder.set_buffer(@projection_views[name].buffer, 0, offset: @projection_views[name].offset)
      encoder.set_buffer(input.buffer, 1, offset: input.offset)
      encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
      encoder.set_value(in_dim.to_u32, 3)
      encoder.set_value(out_dim.to_u32, 4)
      encoder.set_value(tokens.to_u32, 5)
      encoder.dispatch({((out_dim - 1) // 128 + 1) * 128, tokens, 1}, {128, 1, 1})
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

  private def qwen4_attention_metal_batch_step(
    block : Qwen4MetalAttention,
    weights : Qwen4MetalAttentionFixtureWeights,
    input : ML::MetalBuffer,
    output : ML::MetalBuffer,
    workspace : ML::MetalBuffer,
    position : Int32,
    tokens : Int32,
    *,
    cache_only : Bool = false,
  ) : Nil
    command = ML::Metal::CommandBuffer.new
    encoder = ML::Metal::ComputeEncoder.new(command)
    begin
      weights.bind_encoder(encoder)
      if cache_only
        block.encode_cache_batch(encoder, weights, Qwen4AttentionView.new(input),
          Qwen4AttentionView.new(workspace), position, tokens)
      else
        block.encode_batch(encoder, weights, Qwen4AttentionView.new(input), Qwen4AttentionView.new(output),
          Qwen4AttentionView.new(workspace), position, tokens)
      end
    ensure
      encoder.end_encoding
    end
    command.commit_and_wait
  end

  private def qwen4_attention_assert_batch_parity(
    expected : Array(Array(Float32)),
    actual : Array(Array(Float32)),
  ) : Nil
    actual.each_with_index do |row, row_index|
      row.each_with_index do |value, column|
        tolerance = 5.0e-4 + expected[row_index][column].abs.to_f64 * 2.0e-4
        value.to_f64.should be_close(expected[row_index][column].to_f64, tolerance)
      end
    end
  end

  private def qwen4_attention_run_qsa_batch(
    config : ML::GGUF::Qwen4::AttentionConfig,
    cpu_weights : Qwen4AttentionFixtureWeights,
    metal_weights : Qwen4MetalAttentionFixtureWeights,
    prefix_inputs : Array(Array(Float32)),
    prefix_positions : Array(Int32),
    batch_inputs : Array(Array(Float32)),
    batch_position : Int32,
    *, rejected_row : Array(Float32)? = nil, rejection_depth : Int32 = 1,
    cache_only_tail : Int32? = nil, kv_f16 : Bool = false, batched_sparse : Bool = false,
    skip_dense_index : Bool = false, capacity : Int32 = Math.max(20, prefix_inputs.size + batch_inputs.size),
  ) : Tuple(Array(Array(Float32)), Array(Array(Float32)))
    block = Qwen4MetalAttention.new(config, capacity, kv_f16: kv_f16, batched_sparse: batched_sparse,
      skip_dense_index: skip_dense_index)
    buffers = [] of ML::MetalBuffer
    begin
      state = ML::GGUF::Qwen4::AttentionState.new(config, capacity)
      scalar_input = ML::MetalBuffer.new(config.n_embd.to_i64 * sizeof(Float32))
      scalar_output = ML::MetalBuffer.new(config.n_embd.to_i64 * sizeof(Float32))
      scalar_workspace = ML::MetalBuffer.new(block.workspace_bytes, ML::StorageMode::Private)
      buffers.concat({scalar_input, scalar_output, scalar_workspace})

      # The CPU reference always consumes the entire prefix.
      prefix_inputs.each_with_index do |input, index|
        ML::GGUF::Qwen4::Attention.forward(cpu_weights, config, state, input, prefix_positions[index])
        unless cache_only_tail
          scalar_input.write(input)
          qwen4_attention_metal_step(block, metal_weights, scalar_input, scalar_output,
            scalar_workspace, prefix_positions[index])
        end
      end

      if cache_only_tail
        # Start the batched seed inside an unfinished pool and complete it
        # across dispatches. The prefix's other RoPE positions have gaps.
        scalar_prefix_size = prefix_inputs.size - cache_only_tail
        prefix_inputs.each_with_index do |input, index|
          break if index >= scalar_prefix_size
          scalar_input.write(input)
          qwen4_attention_metal_batch_step(block, metal_weights, scalar_input, scalar_output,
            scalar_workspace, prefix_positions[index], 1, cache_only: true)
        end
        tail = prefix_inputs[scalar_prefix_size..]
        tail_input = ML::MetalBuffer.from_array(tail.flatten)
        tail_workspace = ML::MetalBuffer.new(block.workspace_bytes(tail.size), ML::StorageMode::Private)
        buffers.concat({tail_input, tail_workspace})
        qwen4_attention_metal_batch_step(block, metal_weights, tail_input, scalar_output,
          tail_workspace, prefix_positions[scalar_prefix_size], tail.size, cache_only: true)
      end

      if rejected_row
        scalar_input.write(rejected_row)
        rejection_depth.times do |row|
          qwen4_attention_metal_step(block, metal_weights, scalar_input, scalar_output,
            scalar_workspace, batch_position + row)
        end
        rejection_depth.times do |row|
          block.discard_last(batch_position + rejection_depth - row - 1)
        end
      end

      expected = batch_inputs.each_with_index.map do |input, row|
        ML::GGUF::Qwen4::Attention.forward(cpu_weights, config, state, input, batch_position + row.to_i32)
      end.to_a

      flat_input = batch_inputs.flatten
      batch_input = ML::MetalBuffer.from_array(flat_input)
      batch_output = ML::MetalBuffer.new(config.n_embd.to_i64 * batch_inputs.size * sizeof(Float32))
      batch_workspace = ML::MetalBuffer.new(block.workspace_bytes(batch_inputs.size.to_i32), ML::StorageMode::Private)
      buffers.concat({batch_input, batch_output, batch_workspace})
      qwen4_attention_metal_batch_step(block, metal_weights, batch_input, batch_output, batch_workspace,
        batch_position, batch_inputs.size.to_i32)

      values = batch_output.read(config.n_embd * batch_inputs.size.to_i32)
      actual = Array(Array(Float32)).new(batch_inputs.size) do |row|
        values[row * config.n_embd, config.n_embd]
      end
      {expected, actual}
    ensure
      block.close
      buffers.reverse_each &.release
    end
  end

  private def qwen4_attention_check_qsa_batch_regression(kv_f16 : Bool) : Bool
    lease = ML::Metal::ProcessLease.acquire
    metal_weights : Qwen4MetalAttentionFixtureWeights? = nil
    begin
      return false unless ML::Metal::Device.init!

      config = qwen4_qsa_attention_config
      data = qwen4_qsa_fixture_data
      cpu_weights = Qwen4AttentionFixtureWeights.new(data)
      metal_weights = Qwen4MetalAttentionFixtureWeights.new(data)
      positions = qwen4_qsa_positions
      prefix_inputs = Array(Array(Float32)).new(12) { |row| qwen4_qsa_input(row.to_i32) }
      batch = Array(Array(Float32)).new(6) { |row| qwen4_qsa_input(20 + row.to_i32) }

      # With count=10, this six-token encode_batch has five dense rows. The
      # fifth row makes a partial four-row flash tile; the sixth is the first
      # sparse row after the completed-pool count exceeds top-k.
      expected, actual = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        prefix_inputs[0, 10], positions[0, 10], batch, 50, kv_f16: kv_f16)
      qwen4_attention_assert_batch_parity(expected, actual)

      # Two dense pools complete in the same batch before sparse attention.
      # The first pool begins at a nonconsecutive RoPE position in the prefix.
      pool_batch = Array(Array(Float32)).new(10) { |row| qwen4_qsa_input(30 + row.to_i32) }
      pool_expected, pool_actual = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        prefix_inputs[0, 6], positions[0, 6], pool_batch, 50, kv_f16: kv_f16)
      qwen4_attention_assert_batch_parity(pool_expected, pool_actual)

      # Seed the same two pools without computing their attention output.
      _, pool_seeded = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        prefix_inputs[0, 6] + pool_batch[0, 8], positions[0, 6] + (50..57).to_a,
        pool_batch[8..], 58, cache_only_tail: 8, kv_f16: kv_f16)
      qwen4_attention_assert_batch_parity(pool_expected[8..], pool_seeded)
      pool_seeded.last.should eq(pool_actual.last)

      # Keep both endpoint queries fixed while changing only intervening future
      # K/V rows. Their aligned, high-magnitude projections make a missing
      # causal slot mask observable in row zero; the last row should still
      # respond to the changed history.
      adversarial = batch.map(&.dup)
      1.upto(4) do |row|
        adversarial[row] = batch[0].map { |value| value * 32_f32 }
      end
      _, changed = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        prefix_inputs[0, 10], positions[0, 10], adversarial, 50, kv_f16: kv_f16)
      actual[0].each_with_index do |value, column|
        value.to_f64.should be_close(changed[0][column].to_f64, 1.0e-6)
      end
      max_history_delta = 0_f64
      actual.last.each_with_index do |value, column|
        delta = (value - changed.last[column]).abs.to_f64
        max_history_delta = delta if delta > max_history_delta
      end
      max_history_delta.should be > 1.0e-3_f64

      # At count=12 the batch has three short-kernel dense rows followed by
      # its first sparse row.
      short_batch = batch[0, 4]
      short_expected, short_actual = qwen4_attention_run_qsa_batch(config, cpu_weights,
        metal_weights.not_nil!, prefix_inputs, positions, short_batch, 50, kv_f16: kv_f16)
      qwen4_attention_assert_batch_parity(short_expected, short_actual)

      # A rejected proposal filled the first sparse pool. Reusing its slot
      # must replace the pooled index key as well as the cached K/V.
      sparse_prefix = prefix_inputs + batch[0, 3]
      sparse_positions = positions + [48, 49, 50]
      _, clean = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        sparse_prefix, sparse_positions, short_batch, 51, kv_f16: kv_f16)
      rejected_row = batch.last.map { |value| value * 32_f32 }
      _, restored = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        sparse_prefix, sparse_positions, short_batch, 51, rejected_row: rejected_row, kv_f16: kv_f16)
      restored.should eq(clean)

      # Cache-only seeding must produce an identical sparse continuation,
      # including the replacement of a pool completed by a rejected proposal.
      _, seeded = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        sparse_prefix, sparse_positions, short_batch, 51, rejected_row: rejected_row, cache_only_tail: 2, kv_f16: kv_f16)
      seeded.should eq(clean)

      _, seeded_past_cutoff = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        sparse_prefix + [short_batch.first], sparse_positions + [51], short_batch[1..], 52, cache_only_tail: 2, kv_f16: kv_f16)
      seeded_past_cutoff.should eq(clean[1..])
      # A cache-only batch longer than the tail ring ends one row before
      # closing a pool. Reject two rows across the boundary and rebuild it.
      prefix = prefix_inputs[0, 11] + pool_batch[0, 4]
      positions = positions[0, 2] + (8..20).to_a
      clean_expected, ring_clean = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        prefix, positions, short_batch, 21, cache_only_tail: 13, kv_f16: kv_f16)
      _, ring_replayed = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        prefix, positions, short_batch, 21, rejected_row: rejected_row, rejection_depth: 2,
        cache_only_tail: 13, kv_f16: kv_f16)
      qwen4_attention_assert_batch_parity(clean_expected, ring_clean)
      ring_replayed.should eq(ring_clean)
      # The sparse route begins mid-chunk, then runs a 256-row group,
      # a 64-row group, and a short tail. Compare every attention output
      # with an independent CPU prefix and the legacy per-row Metal selector.
      wide = Array.new(327) { |row| qwen4_qsa_input(100 + row) }
      expected, legacy = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        prefix_inputs[0, 10], qwen4_qsa_positions[0, 10], wide, 50, kv_f16: kv_f16)
      _, sparse = qwen4_attention_run_qsa_batch(config, cpu_weights, metal_weights.not_nil!,
        prefix_inputs[0, 10], qwen4_qsa_positions[0, 10], wide, 50, kv_f16: kv_f16, batched_sparse: true)
      qwen4_attention_assert_batch_parity(expected, sparse)
      qwen4_attention_assert_batch_parity(legacy, sparse)
      true
    ensure
      metal_weights.try &.close
      lease.close
    end
  end

  private def qwen4_attention_check_split_qsa(kv_f16 : Bool) : Bool
    lease = ML::Metal::ProcessLease.acquire
    buffers = [] of ML::MetalBuffer
    weights : Qwen4MetalAttentionFixtureWeights? = nil
    begin
      return false unless ML::Metal::Device.init!

      prefix = 1281
      config = qwen4_qsa_attention_config(1536, compress_ratio: 256)
      weights = Qwen4MetalAttentionFixtureWeights.new(qwen4_qsa_fixture_data)
      prefix_input = ML::MetalBuffer.from_array(Array.new(prefix) { |i| qwen4_qsa_input(i) }.flatten)
      rows = Array.new(4) { |i| qwen4_qsa_input(prefix + i) }
      rows[3] = rows[3].map { |value| value * 32_f32 }
      query_input = ML::MetalBuffer.from_array(rows.flatten)
      output = ML::MetalBuffer.new(4_i64 * config.n_embd * sizeof(Float32))
      buffers.concat({prefix_input, query_input, output})

      # Both inputs see the same nonuniform partition lengths. The fourth
      # row switches to the existing flash kernel and tests future masking.
      results = {3, 4}.map do |width|
        block = Qwen4MetalAttention.new(config, prefix + 4, kv_f16: kv_f16)
        begin
          workspace = ML::MetalBuffer.new(block.workspace_bytes(prefix), ML::StorageMode::Private)
          buffers << workspace
          qwen4_attention_metal_batch_step(block, weights, prefix_input, output, workspace, 0, prefix, cache_only: true)
          qwen4_attention_metal_batch_step(block, weights, query_input, output, workspace, prefix, width)
          output.read(3 * config.n_embd)
        ensure
          block.close
        end
      end
      results[0].zip(results[1]).each do |actual, expected|
        actual.should be_close(expected, 2.0e-6_f32)
      end
      true
    ensure
      weights.try &.close
      buffers.reverse_each &.release
      lease.close
    end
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

  private def qwen4_attention_check_mma_sparse_boundary(tokens : Int32) : Bool
    lease = ML::Metal::ProcessLease.acquire
    buffers = [] of ML::MetalBuffer
    weights : Qwen4MetalAttentionFixtureWeights? = nil
    begin
      return false unless ML::Metal::Device.init!

      config = qwen4_qsa_attention_config(tokens)
      weights = Qwen4MetalAttentionFixtureWeights.new(qwen4_qsa_fixture_data)
      prefix_rows = 4
      prefix = ML::MetalBuffer.from_array(Array.new(prefix_rows) { |row| qwen4_qsa_input(row) }.flatten)
      input = ML::MetalBuffer.from_array(Array.new(tokens) { |row| qwen4_qsa_input(row + prefix_rows) }.flatten)
      output = ML::MetalBuffer.new(config.n_embd.to_i64 * tokens * sizeof(Float32))
      buffers.concat({prefix, input, output})
      results = [{false, false}, {true, false}, {true, true}].map do |(fast, kv_f16)|
        block = Qwen4MetalAttention.new(config, tokens + prefix_rows, fast_prefill: fast, kv_f16: kv_f16)
        workspace = nil
        begin
          workspace = ML::MetalBuffer.new(block.workspace_bytes(tokens), ML::StorageMode::Private)
          projections = weights.not_nil!.index_query_projections
          qwen4_attention_metal_batch_step(block, weights.not_nil!, prefix, output, workspace, 0, prefix_rows)
          weights.not_nil!.index_query_projections.should eq(projections)
          # The last row exceeds the pool limit and uses sparse attention.
          qwen4_attention_metal_batch_step(block, weights.not_nil!, input, output, workspace, prefix_rows, tokens)
          weights.not_nil!.index_query_projections.should eq(projections + 1)
          output.read(config.n_embd * tokens).each_slice(config.n_embd).to_a
        ensure
          workspace.try &.release
          block.close
        end
      end
      qwen4_attention_assert_batch_parity(results[0], results[1])
      results[1].last.map(&.unsafe_as(UInt32)).should eq(results[0].last.map(&.unsafe_as(UInt32)))
      results[2][0...-1].should eq(results[1][0...-1])
      qwen4_attention_assert_batch_parity(results[0], results[2])
      # Distinguish actual half dispatch from taking the FP32 fallback.
      results[1][0].should_not eq(results[0][0])
      true
    ensure
      weights.try &.close
      buffers.reverse_each &.release
      lease.close
    end
  end

  private def qwen4_attention_check_tiled_scores : Bool
    lease = ML::Metal::ProcessLease.acquire
    buffers = [] of ML::MetalBuffer
    begin
      return false unless ML::Metal::Device.init!

      rows = 35
      dim = 128
      heads = 4
      first_count = 2061
      ratio = 4
      pools = (first_count + rows - 1) // ratio
      rng = Random.new(341)
      query = ML::MetalBuffer.from_array(Array.new(rows * heads * dim) { rng.rand(-1_f32..1_f32) })
      buffers << query
      keys = ML::MetalBuffer.from_array(Array.new(pools * dim) { rng.rand(-1_f32..1_f32) })
      buffers << keys
      sentinel = -42_f32
      initial = Array.new(rows * pools, sentinel)
      source = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/qwen4/attention_sparse_select.metal") }}
      scalar, tiled, two_pool = {
        {"qwen4_qsa_score_sparse_batch", 128, false},
        {"qwen4_qsa_score_sparse_tiled_4x128", 256, true},
        {"qwen4_qsa_score_sparse_tiled_2p_4x128", 128, true},
      }.map do |name, threads, use_tile|
        scores = ML::MetalBuffer.from_array(initial)
        buffers << scores
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, source))
          encoder.set_buffer(query, 0)
          encoder.set_buffer(keys, 1)
          encoder.set_buffer(scores, 2, ML::Metal::BufferAccess::Write)
          encoder.set_value(first_count.to_u32, 3)
          encoder.set_value(pools.to_u32, 4)
          encoder.set_value(ratio.to_u32, 7)
          if use_tile
            encoder.set_value(rows.to_u32, 5)
            encoder.dispatch_threadgroups({(pools + 15) // 16, (rows + 15) // 16, 1}, {threads, 1, 1})
          else
            encoder.set_value(heads.to_u32, 5)
            encoder.set_value(dim.to_u32, 6)
            encoder.dispatch_threadgroups({(pools + threads - 1) // threads, rows, 1}, {threads, 1, 1})
          end
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait
        scores.read(rows * pools)
      end

      tiled.map(&.unsafe_as(UInt32)).should eq(scalar.map(&.unsafe_as(UInt32)))
      two_pool.map(&.unsafe_as(UInt32)).should eq(scalar.map(&.unsafe_as(UInt32)))
      rows.times do |row|
        completed = (first_count + row) // ratio
        tiled[row * pools, completed].all? { |score| score >= 0_f32 }.should be_true
        tiled[row * pools + completed, pools - completed].all? { |score| score == sentinel }.should be_true
      end
      true
    ensure
      buffers.reverse_each &.release
      lease.close
    end
  end

  private def qwen4_attention_check_radix_ties(top_pools : Int32, first_count : Int32, *, wide = false, batched = false) : Bool
    lease = ML::Metal::ProcessLease.acquire
    scores = selected = scratch = baseline_selected = nil
    begin
      return false unless ML::Metal::Device.init!

      ratio = 4
      rows = batched ? 32 : 6
      max_pools = (first_count + rows - 1) // ratio
      # Row zero ties at signed zero, including ties across tiles. Remaining
      # rows interleave positive scores and values outside the causal span.
      values = Array(Float32).new(rows * max_pools) do |index|
        row, pool = index.divmod(max_pools)
        if pool >= (first_count + row) // ratio
          1.0e5_f32
        elsif row == 0
          pool.even? ? -0.0_f32 : 0.0_f32
        elsif row == 2
          pool % 13 == 0 ? 1_f32 : 0_f32
        elsif row.even?
          ((pool * row + pool // 8) % 3).to_f32
        else
          (((pool * row + pool // 8) % 67).to_f32 / 11_f32) ** row
        end
      end
      scores = ML::MetalBuffer.new(values.size.to_i64 * sizeof(Float32))
      scores.write(values)
      # Extra sentinel after every row catches overscatter, including past a
      # fully populated incomplete-pool tail.
      row_stride = top_pools * ratio + ratio - 1 + (wide ? 1 : 0)
      sentinel = UInt32::MAX
      selected = ML::MetalBuffer.new(rows.to_i64 * row_stride * sizeof(UInt32))
      Slice.new(selected.contents.as(Pointer(UInt32)), rows * row_stride).fill(sentinel)
      source = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/qwen4/attention_sparse_select.metal") }}
      command = ML::Metal::CommandBuffer.new
      encoder = ML::Metal::ComputeEncoder.new(command)
      begin
        if wide
          selector = ML::GGUF::Qwen4::Metal::SparsePoolSelector.new
          view = ML::GGUF::Qwen4::Metal::ExpertProjection::View
          prefix_bytes = sizeof(UInt32).to_i64
          scratch = ML::MetalBuffer.new(prefix_bytes + ML::GGUF::Qwen4::Metal::SparsePoolSelector.workspace_bytes(max_pools))
          scratch.contents.as(Pointer(UInt32)).value = sentinel
          rows.times do |row|
            selector.encode(encoder,
              view.new(scores, row.to_i64 * max_pools * sizeof(Float32)),
              view.new(selected, row.to_i64 * row_stride * sizeof(UInt32)),
              view.new(scratch, prefix_bytes), first_count + row, top_pools, ratio)
          end
      elsif batched
        view = ML::GGUF::Qwen4::Metal::ExpertProjection::View
        prefix_bytes = sizeof(UInt32).to_i64
        scratch_bytes = ML::GGUF::Qwen4::Metal::BatchedSparsePoolSelector.workspace_bytes(max_pools, rows)
        scratch = ML::MetalBuffer.new(prefix_bytes + scratch_bytes)
        scratch.contents.as(Pointer(UInt32)).value = sentinel
        baseline_selected = ML::MetalBuffer.new(rows.to_i64 * row_stride * sizeof(UInt32))
        Slice.new(baseline_selected.contents.as(Pointer(UInt32)), rows * row_stride).fill(sentinel)

        selector = ML::GGUF::Qwen4::Metal::BatchedSparsePoolSelector.new
        selector.encode(encoder, view.new(scores), view.new(selected), view.new(scratch, prefix_bytes),
          first_count, max_pools, top_pools, ratio, rows)

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_qsa_select_sparse_batch", source))
        encoder.set_buffer(scores, 0)
        encoder.set_buffer(baseline_selected, 1, ML::Metal::BufferAccess::Write)
        encoder.set_value(first_count.to_u32, 2)
        encoder.set_value(max_pools.to_u32, 3)
        encoder.set_value(top_pools.to_u32, 4)
        encoder.set_value(ratio.to_u32, 5)
        encoder.dispatch_threadgroups({rows, 1, 1}, {128, 1, 1})
        else
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_qsa_select_sparse_batch", source))
          encoder.set_buffer(scores, 0)
          encoder.set_buffer(selected, 1, ML::Metal::BufferAccess::Write)
          encoder.set_value(first_count.to_u32, 2)
          encoder.set_value(max_pools.to_u32, 3)
          encoder.set_value(top_pools.to_u32, 4)
          encoder.set_value(ratio.to_u32, 5)
          encoder.dispatch_threadgroups({rows, 1, 1}, {128, 1, 1})
        end
      ensure
        encoder.end_encoding
      end
      command.commit_and_wait

      if scratch
        scratch.contents.as(Pointer(UInt32)).value.should eq(sentinel)
      end
      rows.times do |row|
        count = first_count + row
        complete = count // ratio
        chosen = (0...complete).to_a.sort_by { |pool| {-values[row * max_pools + pool], pool} }
        expected = chosen[0, top_pools].sort.flat_map { |pool| (pool * ratio...(pool + 1) * ratio).to_a }
        expected.concat((complete * ratio...count).to_a)
        actual = Slice.new(selected.contents.as(Pointer(UInt32)) + row * row_stride, row_stride)
        actual.to_a.should eq(expected.map(&.to_u32) + Array(UInt32).new(row_stride - expected.size, sentinel))
        if baseline_selected
          baseline = Slice.new(baseline_selected.contents.as(Pointer(UInt32)) + row * row_stride, row_stride)
          actual.to_a.should eq(baseline.to_a)
        end
      end
      true
    ensure
      scratch.try &.release
      baseline_selected.try &.release
      selected.try &.release
      scores.try &.release
      lease.close
    end
  end

  describe Qwen4MetalAttention do
    it "omits index keys only below the first sparse row, including after a rollback" do
      lease = ML::Metal::ProcessLease.acquire
      weights = nil
      begin
        unless ML::Metal::Device.init!
          pending!("Metal device is unavailable")
          next
        end

        config = qwen4_sparse_attention_config
        fixture = qwen4_attention_fixture_data
        cpu_weights = Qwen4AttentionFixtureWeights.new(fixture)
        weights = Qwen4MetalAttentionFixtureWeights.new(fixture)

        # The second completed pool at row four is the first sparse row.
        [3, 4].each do |capacity|
          inputs = [[1_f32, 20_f32], [-1_f32, 30_f32], [1_f32, 70_f32]].first(capacity - 1)
          prefix = [[1_f32, 10_f32]]
          rejected_row = [-1_f32, 100_f32]
          _, reference = qwen4_attention_run_qsa_batch(config, cpu_weights, weights, prefix,
            [0], inputs, 1, rejected_row: rejected_row, capacity: capacity)
          previous_projections = weights.index_key_projections
          _, actual = qwen4_attention_run_qsa_batch(config, cpu_weights, weights, prefix,
            [0], inputs, 1, rejected_row: rejected_row, skip_dense_index: true, capacity: capacity)
          actual.flatten.map(&.unsafe_as(UInt32)).should eq(reference.flatten.map(&.unsafe_as(UInt32)))
          (weights.index_key_projections - previous_projections).should eq(capacity == 3 ? 0 : 3)
        end
      ensure
        weights.try &.close
        lease.close
      end
    end

    it "gates grouped radix to full W32 tiles at 8K pools and sizes their scratch" do
      selector = ML::GGUF::Qwen4::Metal::BatchedSparsePoolSelector
      selector.supports?(8_191, 32).should be_false
      selector.supports?(8_192, 31).should be_false
      selector.supports?(8_192, 32).should be_true
      selector.supports?(262_145, 32).should be_false
      selector.workspace_bytes(8_191, 32).should eq(0_i64)
      selector.workspace_bytes(65_536, 1).should eq(0_i64)
      selector.workspace_bytes(65_536, 32).should eq(2_113_796_i64)
    end

    it "matches the existing selector for grouped W32 ties and causal tails" do
      unless qwen4_attention_check_radix_ties(512, 32_737, batched: true) &&
             qwen4_attention_check_radix_ties(512, 262_113, batched: true)
        pending!("Metal device is unavailable")
        next
      end
    end

    it "keeps exact sparse scores across partial key and query tiles" do
      pending!("Metal device is unavailable") unless qwen4_attention_check_tiled_scores
    end

    it "ranks sparse ties across tiles and excludes future pools" do
      pending!("Metal device is unavailable") unless qwen4_attention_check_radix_ties(145, 1031)
    end

    it "selects the exact pools and causal tails at a 256K context" do
      pending!("Metal device is unavailable") unless qwen4_attention_check_radix_ties(512, 262_139)
    end

    it "selects the exact W1 pools at the wide-selector threshold and 256K" do
      pending!("Metal device is unavailable") unless qwen4_attention_check_radix_ties(512, 24_576, wide: true) &&
                                                     qwen4_attention_check_radix_ties(512, 262_139, wide: true)
    end

    {32, 512}.each do |tokens|
      it "uses matrix attention for a partial dense tile and preserves the final sparse row at width #{tokens}" do
        unless qwen4_attention_check_mma_sparse_boundary(tokens)
          pending!("Metal device is unavailable")
          next
        end
      end
    end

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

    it "rejects large quadratic fallback batches before projecting any rows" do
      lease = ML::Metal::ProcessLease.acquire
      block = weights = input = output = workspace = nil
      begin
        unless ML::Metal::Device.init!
          pending!("Metal device is unavailable")
          next
        end

        # This shape cannot use the tiled sparse kernel. The batch completes
        # 515 pools, one more than the native short-context path allows.
        config = qwen4_sparse_attention_config
        rows = 1030
        block = Qwen4MetalAttention.new(config, rows, batched_sparse: true)
        weights = Qwen4MetalAttentionFixtureWeights.new(qwen4_attention_fixture_data)
        input = ML::MetalBuffer.from_array(Array(Float32).new(rows * config.n_embd, 1_f32))
        output = ML::MetalBuffer.new(rows.to_i64 * config.n_embd * sizeof(Float32))
        workspace = ML::MetalBuffer.new(block.workspace_bytes(rows), ML::StorageMode::Private)

        expect_raises(ArgumentError, /tiled sparse QSA/) do
          qwen4_attention_metal_batch_step(block.not_nil!, weights.not_nil!, input.not_nil!,
            output.not_nil!, workspace.not_nil!, 0, rows)
        end
        weights.index_query_projections.should eq(0)
        qwen4_attention_metal_batch_step(block, weights, input, output, workspace, 0, 2)
      ensure
        workspace.try &.release
        output.try &.release
        input.try &.release
        weights.try &.close
        block.try &.close
        lease.close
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

    {false, true}.each do |kv_f16|
      it "keeps mixed dense and sparse batches causal with #{kv_f16 ? "FP16" : "FP32"} KV" do
        unless qwen4_attention_check_qsa_batch_regression(kv_f16)
          pending!("Metal device is unavailable")
          next
        end
      end

      it "matches flash attention across nonuniform decode partitions with #{kv_f16 ? "FP16" : "FP32"} KV" do
        unless qwen4_attention_check_split_qsa(kv_f16)
          pending!("Metal device is unavailable")
          next
        end
      end
    end
  end
{% end %}
