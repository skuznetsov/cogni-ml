require "./spec_helper"
require "../src/ml/models/qwen4/mixing"
require "../src/ml/models/qwen4/metal/ple"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private class PleFixtureWeights
    alias View = ML::GGUF::Qwen4::Metal::ExpertProjection::View
    private SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/shared/gemm_q56k.metal") }}

    def initialize(@encoder : ML::Metal::ComputeEncoder, @buffers : Hash(String, ML::MetalBuffer))
    end

    def project(name : String, input : View, output : View, width : Int32, rows : Int32) : Nil
      weights = @buffers[name]
      @encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("simd_mv_f32_f32", SOURCE))
      @encoder.set_buffer(weights, 0)
      @encoder.set_buffer(input.buffer, 1, offset: input.offset)
      @encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
      @encoder.set_value(width.to_u32, 3)
      @encoder.set_value(rows.to_u32, 4)
      @encoder.set_value(1_u32, 5)
      @encoder.dispatch_threadgroups({(rows + 3) // 4, 1, 1}, {128, 1, 1})
    end

    def vector(name : String) : View
      View.new(@buffers[name])
    end

    def tensor(name : String) : View
      vector(name)
    end
  end

  describe ML::GGUF::Qwen4::Metal::Ple do
    it "preserves channel-major filters and dilated causal history after ring wrap" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal device unavailable"
        next
      end

      width = 32
      streams = 4
      channels = width * streams
      taps = 3
      dilation = 2
      epsilon = 1.0e-5_f32
      random = Random.new(249_u64)
      values = ->(size : Int32) { Array(Float32).new(size) { random.rand(-16..16).to_f32 / 32 } }
      key = values.call(channels * width)
      value = values.call(width * width)
      filter = values.call(channels * taps)
      key_gamma = values.call(channels)
      query_gamma = values.call(channels)
      conv_gamma = values.call(channels)
      tensors = {
        "ple_key.weight"        => key,
        "ple_value.weight"      => value,
        "ple_conv1d.weight"     => filter,
        "ple_norm_key.weight"   => key_gamma,
        "ple_norm_query.weight" => query_gamma,
        "ple_norm_conv.weight"  => conv_gamma,
      }
      buffers = {} of String => ML::MetalBuffer
      tensors.each { |name, data| buffers[name] = ML::MetalBuffer.from_array(data) }

      info = ML::GGUF::TensorInfo.new("ple_conv1d.weight", [taps.to_i64, channels.to_i64], :f32, 0_u64)
      gpu = ML::GGUF::Qwen4::Metal::Ple.new(width, streams, width, taps, dilation, epsilon, info)
      embedding = buffers["embedding"] = ML::MetalBuffer.new(width.to_i64 * sizeof(Float32))
      input = buffers["input"] = ML::MetalBuffer.new(channels.to_i64 * sizeof(Float32))
      output = buffers["output"] = ML::MetalBuffer.new(channels.to_i64 * sizeof(Float32))
      workspace = buffers["workspace"] = ML::MetalBuffer.new(gpu.workspace_bytes)
      project = ->(matrix : Array(Float32), x : Array(Float32)) do
        Array(Float32).new(matrix.size // width) do |row|
          width.times.sum(0_f32) { |i| matrix[row * width + i] * x[i] }
        end
      end
      oracle = ML::GGUF::Qwen4::Mixing::PleTransform.new(
        ->(x : Array(Float32)) { project.call(key, x) }, ->(x : Array(Float32)) { project.call(value, x) },
        key_gamma.each_slice(width).to_a, query_gamma.each_slice(width).to_a, conv_gamma.each_slice(width).to_a,
        Array.new(taps) { |tap| Array.new(channels) { |channel| filter[channel * taps + tap] } }, dilation, epsilon)

      12.times do |position|
        x = values.call(width)
        residual = values.call(channels)
        expected = oracle.apply(x, residual.each_slice(width).to_a).flatten
        embedding.write(x)
        input.write(residual)
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          weights = PleFixtureWeights.new(encoder, buffers)
          view = ML::GGUF::Qwen4::Metal::Ple::View
          gpu.encode(encoder, weights, view.new(embedding), view.new(input), view.new(output), view.new(workspace), position)
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait
        output.read(channels).each_with_index do |actual, i|
          actual.should be_close(expected[i], 3.0e-6_f32)
        end
      end
    ensure
      gpu.try &.close
      buffers.try &.each_value(&.release)
      lease.try &.close
    end
  end
{% end %}
