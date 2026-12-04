require "./spec_helper"
require "../src/ml/models/qwen4/metal/recurrent"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias Qwen4RecurrentConfig = ML::GGUF::Qwen4::Recurrent::Config
  private alias Qwen4RecurrentBlock = ML::GGUF::Qwen4::Recurrent::Block
  private alias Qwen4RecurrentMetalBlock = ML::GGUF::Qwen4::Metal::RecurrentBlock
  private alias Qwen4RecurrentView = ML::GGUF::Qwen4::Metal::ExpertProjection::View

  private class Qwen4RecurrentMetalCPUWeights
    getter projections : Hash(String, Array(Array(Float32)))
    getter vectors : Hash(String, Array(Float32))

    def initialize(config : Qwen4RecurrentConfig, @hidden : Int32)
      key_dim = config.group_count * config.state_size
      value_dim = config.time_step_rank * config.state_size
      qkv_dim = 2 * key_dim + value_dim
      @projections = {
        "attn_qkv_gate.weight"  => matrix(qkv_dim + value_dim, @hidden, 1, 0.075_f32),
        "ssm_beta_alpha.weight" => matrix(2 * config.time_step_rank, @hidden, 4, 0.12_f32),
        "ssm_out.weight"        => matrix(@hidden, value_dim, 7, 0.08_f32),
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

    def project(name : String, input : Array(Float32)) : Array(Float32)
      rows = @projections[name]? || raise ArgumentError.new("unknown recurrent projection #{name}")
      rows.map do |row|
        raise ArgumentError.new("recurrent projection input mismatch") unless row.size == input.size
        row.size.times.sum(0.0_f32) { |i| row[i] * input[i] }
      end
    end

    def vector(name : String) : Array(Float32)
      @vectors[name]? || raise ArgumentError.new("unknown recurrent vector #{name}")
    end

    private def matrix(rows : Int32, cols : Int32, salt : Int32, scale : Float32) : Array(Array(Float32))
      Array(Array(Float32)).new(rows) do |row|
        Array(Float32).new(cols) do |col|
          (((row * 7 + col * 3 + salt) % 11).to_f32 - 5.0_f32) * scale
        end
      end
    end
  end

  # Test-only provider implementing the production encoder/View contract with
  # small row-major F32 matrices and the repository's existing Metal GEMV.
  private class Qwen4RecurrentMetalWeights
    private DENSE_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/shared/gemm_q56k.metal") }}

    @buffers = [] of ML::MetalBuffer
    @projections = {} of String => Qwen4RecurrentView
    @vectors = {} of String => Qwen4RecurrentView
    @encoder : ML::Metal::ComputeEncoder? = nil

    def initialize(weights : Qwen4RecurrentMetalCPUWeights)
      weights.projections.each do |name, rows|
        buffer = ML::MetalBuffer.from_array(rows.flatten)
        @buffers << buffer
        @projections[name] = Qwen4RecurrentView.new(buffer)
      end
      weights.vectors.each do |name, values|
        buffer = ML::MetalBuffer.from_array(values)
        @buffers << buffer
        @vectors[name] = Qwen4RecurrentView.new(buffer)
      end
    end

    def bind(encoder : ML::Metal::ComputeEncoder) : self
      @encoder = encoder
      self
    end

    def vector(name : String) : Qwen4RecurrentView
      @vectors[name]? || raise ArgumentError.new("unknown recurrent vector #{name}")
    end

    def project(name : String, input : Qwen4RecurrentView, output : Qwen4RecurrentView,
                in_dim : Int32, out_dim : Int32) : Nil
      encoder = @encoder || raise ArgumentError.new("test recurrent weights are not bound to an encoder")
      weight = @projections[name]? || raise ArgumentError.new("unknown recurrent projection #{name}")
      weight.validate!(in_dim.to_i64 * out_dim * sizeof(Float32), "test projection weights")
      input.validate!(in_dim.to_i64 * sizeof(Float32), "test projection input")
      output.validate!(out_dim.to_i64 * sizeof(Float32), "test projection output")
      encoder.set_pipeline(projection_pipeline)
      encoder.set_buffer(weight.buffer, 0, offset: weight.offset)
      encoder.set_buffer(input.buffer, 1, offset: input.offset)
      encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
      encoder.set_value(in_dim.to_u32, 3)
      encoder.set_value(out_dim.to_u32, 4)
      encoder.set_value(1_u32, 5)
      encoder.dispatch_threadgroups({(out_dim + 3) // 4, 1, 1}, {128, 1, 1})
    end

    def close : Nil
      @buffers.reverse_each &.release
      @buffers.clear
    end

    private def projection_pipeline : ML::Metal::ComputePipeline
      ML::Metal::PipelineCache.get("qwen4_recurrent_spec_f32") do
        ML::Metal::ComputePipeline.new("qwen4_recurrent_spec_f32", DENSE_SOURCE, "simd_mv_f32_f32")
      end
    end
  end

  private record Qwen4RecurrentReference, output : Array(Float32)

  # Independent formula copy used only as the wrong grouped-head mapping
  # control. The production oracle remains Qwen4::Recurrent::Block below.
  private def qwen4_recurrent_reference(input : Array(Float32),
                                        weights : Qwen4RecurrentMetalCPUWeights,
                                        config : Qwen4RecurrentConfig,
                                        grouped_v_heads : Bool) : Qwen4RecurrentReference
    state_size = config.state_size
    key_heads = config.group_count
    value_heads = config.time_step_rank
    key_dim = key_heads * state_size
    value_dim = value_heads * state_size
    qkv_dim = 2 * key_dim + value_dim
    conv_state = Array(Float64).new((config.conv_kernel - 1) * qkv_dim, 0.0)
    recurrent_state = Array(Float64).new(value_heads * state_size * state_size, 0.0)

    qkvz = weights.project("attn_qkv_gate.weight", input)
    beta_alpha = weights.project("ssm_beta_alpha.weight", input)
    mixed = qkvz[0, qkv_dim]
    z = qkvz[qkv_dim, value_dim]
    conv_weights = weights.vector("ssm_conv1d.weight")
    conv_out = Array(Float32).new(qkv_dim) do |channel|
      acc = 0.0
      weight_base = channel * config.conv_kernel
      (config.conv_kernel - 1).times do |t|
        acc += conv_state[t * qkv_dim + channel] * conv_weights[weight_base + t]
      end
      acc += mixed[channel].to_f64 * conv_weights[weight_base + config.conv_kernel - 1]
      value = acc.to_f32
      (value.to_f64 / (1.0 + Math.exp(-value.to_f64))).to_f32
    end

    query = conv_out[0, key_dim]
    key = conv_out[key_dim, key_dim]
    value = conv_out[2 * key_dim, value_dim]
    key_dim.times do |offset|
      next unless offset % state_size == 0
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
      x = beta_alpha[head].to_f64
      1.0 / (1.0 + Math.exp(-x))
    end
    dt_bias = weights.vector("ssm_dt.bias")
    ssm_a = weights.vector("ssm_a")
    decay = Array(Float64).new(value_heads) do |head|
      x = beta_alpha[value_heads + head].to_f64 + dt_bias[head].to_f64
      softplus = x > 20.0 ? x : (x < -20.0 ? Math.exp(x) : Math.log(1.0 + Math.exp(x)))
      Math.exp(softplus * ssm_a[head].to_f64)
    end

    core = Array(Float64).new(value_dim, 0.0)
    group_size = value_heads // key_heads
    value_heads.times do |head|
      key_head = grouped_v_heads ? head // group_size : head % key_heads
      base = head * state_size * state_size
      state_size.times do |i|
        state_offset = base + i * state_size
        state_size.times { |j| recurrent_state[state_offset + j] *= decay[head] }
        predicted = 0.0
        state_size.times { |j| predicted += recurrent_state[state_offset + j] * key[key_head * state_size + j].to_f64 }
        correction = beta[head] * (value[head * state_size + i].to_f64 - predicted)
        state_size.times do |j|
          recurrent_state[state_offset + j] += key[key_head * state_size + j].to_f64 * correction
        end
      end
      state_size.times do |i|
        state_offset = base + i * state_size
        acc = 0.0
        state_size.times { |j| acc += recurrent_state[state_offset + j] * query[key_head * state_size + j].to_f64 }
        core[head * state_size + i] = acc / Math.sqrt(state_size.to_f64)
      end
    end

    norm = weights.vector("ssm_norm.weight")
    gated = Array(Float32).new(value_dim) do |i|
      head_base = (i // state_size) * state_size
      square_sum = 0.0
      state_size.times { |j| square_sum += core[head_base + j] ** 2 }
      rms = 1.0 / Math.sqrt(square_sum / state_size + config.rms_eps.to_f64)
      gate = 1.0 / (1.0 + Math.exp(-z[i].to_f64))
      (core[i] * rms * norm[i % state_size].to_f64 * gate).to_f32
    end
    Qwen4RecurrentReference.new(weights.project("ssm_out.weight", gated))
  end

  private def qwen4_recurrent_max_delta(left : Array(Float32), right : Array(Float32)) : Float32
    left.size.times.map { |i| (left[i] - right[i]).abs }.max || 0.0_f32
  end

  private def qwen4_recurrent_metal_encode(&)
    command = ML::Metal::CommandBuffer.new
    encoder = ML::Metal::ComputeEncoder.new(command)
    begin
      yield encoder
    ensure
      encoder.end_encoding
    end
    command.commit_and_wait
  end

  describe Qwen4RecurrentMetalBlock do
    it "matches the CPU recurrent verifier across tokens and rejects grouped Q/K mapping" do
      lease = ML::Metal::ProcessLease.acquire
      metal_weights = nil.as(Qwen4RecurrentMetalWeights?)
      recurrent = nil.as(Qwen4RecurrentMetalBlock?)
      workspace = nil.as(ML::MetalBuffer?)
      begin
        unless ML::Metal::Device.init!
          pending!("Metal device is unavailable")
          next
        end

        config = Qwen4RecurrentConfig.new(
          state_size: 3,
          group_count: 2,
          time_step_rank: 4,
          inner_size: 12,
          conv_kernel: 3,
          rms_eps: 1.0e-5_f32,
        )
        hidden = 5
        cpu_weights = Qwen4RecurrentMetalCPUWeights.new(config, hidden)
        metal_weights = Qwen4RecurrentMetalWeights.new(cpu_weights)

        checkpoint_config = Qwen4RecurrentConfig.new(
          state_size: 128, group_count: 16, time_step_rank: 32, inner_size: 4096,
          conv_kernel: 4, rms_eps: 1.0e-6_f32,
        )
        checkpoint_before = ML::MetalBuffer.stats[:live_bytes]
        checkpoint_block = Qwen4RecurrentMetalBlock.new(checkpoint_config)
        checkpoint_block.workspace_bytes.should eq(98_560_i64)
        (ML::MetalBuffer.stats[:live_bytes] - checkpoint_before).should eq(2_195_456_i64)
        checkpoint_block.close
        ML::MetalBuffer.stats[:live_bytes].should eq(checkpoint_before)

        recurrent_before = ML::MetalBuffer.stats[:live_buffers]
        recurrent = Qwen4RecurrentMetalBlock.new(config)
        ML::MetalBuffer.stats[:live_buffers].should eq(recurrent_before + 1)
        workspace = ML::MetalBuffer.new(recurrent.workspace_bytes)

        inputs = [
          [0.8_f32, -0.3_f32, 0.5_f32, 0.15_f32, -0.4_f32],
          [-0.2_f32, 0.7_f32, 0.4_f32, -0.55_f32, 0.25_f32],
          [0.6_f32, 0.1_f32, -0.9_f32, 0.3_f32, 0.45_f32],
        ]
        cpu = Qwen4RecurrentBlock.new(config)
        expected = inputs.map { |input| cpu.forward(input, cpu_weights) }
        grouped = qwen4_recurrent_reference(inputs.first, cpu_weights, config, grouped_v_heads: true)
        qwen4_recurrent_max_delta(expected.first, grouped.output).should be > 1.0e-5_f32
        correct_reference = qwen4_recurrent_reference(inputs.first, cpu_weights, config, grouped_v_heads: false)
        qwen4_recurrent_max_delta(expected.first, correct_reference.output).should be < 2.0e-5_f32

        cold_second = Qwen4RecurrentBlock.new(config).forward(inputs[1], cpu_weights)
        qwen4_recurrent_max_delta(expected[1], cold_second).should be > 1.0e-5_f32

        recurrent.should_not be_nil
        block = recurrent.not_nil!
        block.workspace_bytes.should eq((config.qkv_gate_dim + 2 * config.time_step_rank + config.qkv_dim + config.value_dim).to_i64 * sizeof(Float32))

        actual_outputs = [] of Array(Float32)
        max_gpu_cpu_delta = 0.0_f32
        inputs.each_with_index do |values, index|
          input = ML::MetalBuffer.from_array(values)
          output = ML::MetalBuffer.new(hidden.to_i64 * sizeof(Float32))
          begin
            qwen4_recurrent_metal_encode do |encoder|
              metal_weights.not_nil!.bind(encoder)
              block.encode(encoder, metal_weights.not_nil!, Qwen4RecurrentView.new(input),
                Qwen4RecurrentView.new(output), Qwen4RecurrentView.new(workspace.not_nil!), hidden)
            end
            actual = output.read(hidden)
            actual_outputs << actual
            delta = qwen4_recurrent_max_delta(actual, expected[index])
            max_gpu_cpu_delta = Math.max(max_gpu_cpu_delta, delta)
            delta.should be < 3.0e-4_f32
          ensure
            output.release
            input.release
          end
        end
        cold_state_delta = qwen4_recurrent_max_delta(actual_outputs[1], cold_second)
        cold_state_delta.should be > 1.0e-5_f32
        grouped_delta = qwen4_recurrent_max_delta(expected.first, grouped.output)
        buffers_before_close = ML::MetalBuffer.stats[:live_buffers]

        block.close
        ML::MetalBuffer.stats[:live_buffers].should eq(buffers_before_close - 1)
        puts "Qwen4 recurrent: max GPU/CPU delta=#{max_gpu_cpu_delta}, tiled/grouped delta=#{grouped_delta}, prior-token state delta=#{cold_state_delta}; block state released"
        block.close
      ensure
        recurrent.try &.close
        workspace.try &.release
        metal_weights.try &.close
        lease.close
      end
    end
  end
{% end %}
