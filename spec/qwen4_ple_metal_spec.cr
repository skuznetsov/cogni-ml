require "./spec_helper"
require "../src/ml/models/qwen4/mixing"
require "../src/ml/models/qwen4/metal/batch_projection"
require "../src/ml/models/qwen4/metal/ple"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private class PleFixtureWeights
    alias View = ML::GGUF::Qwen4::Metal::ExpertProjection::View
    private SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/shared/gemm_q56k.metal") }}
    private BF16_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/qwen35/mtp_qwen35.metal") }}

    getter batch_projection_calls = 0

    def initialize(@encoder : ML::Metal::ComputeEncoder, @buffers : Hash(String, ML::MetalBuffer),
                   @type : ML::GGUF::TensorType)
    end

    def project(name : String, input : View, output : View, width : Int32, rows : Int32,
                tokens : Int32 = 1) : Nil
      weights = @buffers[name]
      if ML::GGUF::Qwen4::Metal::BatchProjection.encode(@encoder, @type,
           View.new(weights), input, output, width, rows, tokens)
        @batch_projection_calls += 1
        return
      end
      kernel, source, rows_per_group = @type.bf16? ? {"qwen35_bf16_gemv_f32", BF16_SOURCE, 2} : {"simd_mv_f32_f32", SOURCE, 4}
      @encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(kernel, source))
      @encoder.set_buffer(weights, 0)
      @encoder.set_buffer(input.buffer, 1, offset: input.offset)
      @encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
      @encoder.set_value(width.to_u32, 3)
      @encoder.set_value(rows.to_u32, 4)
      @encoder.set_value(tokens.to_u32, 5) unless @type.bf16?
      @encoder.dispatch_threadgroups({(rows - 1) // rows_per_group + 1, tokens, 1}, {rows_per_group * 32, 1, 1})
    end

    def vector(name : String) : View
      View.new(@buffers[name])
    end

    def tensor(name : String) : View
      vector(name)
    end
  end

  private def check_ple_history(width : Int32, type : ML::GGUF::TensorType, batches : Array(Int32))
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal device unavailable"
        return
      end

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
      tensors.each do |name, data|
        if type.bf16? && name.in?({"ple_key.weight", "ple_value.weight"})
          buffer = buffers[name] = ML::MetalBuffer.new(data.size.to_i64 * sizeof(UInt16))
          packed = buffer.contents.as(UInt16*)
          data.each_with_index { |weight, i| packed[i] = (weight.unsafe_as(UInt32) >> 16).to_u16 }
        else
          buffers[name] = ML::MetalBuffer.from_array(data)
        end
      end

      info = ML::GGUF::TensorInfo.new("ple_conv1d.weight", [taps.to_i64, channels.to_i64], :f32, 0_u64)
      gpu = ML::GGUF::Qwen4::Metal::Ple.new(width, streams, width, taps, dilation, epsilon, info)
      batched_gpu = ML::GGUF::Qwen4::Metal::Ple.new(width, streams, width, taps, dilation, epsilon, info)
      slots = batches.max
      embedding = buffers["embedding"] = ML::MetalBuffer.new(slots.to_i64 * width * sizeof(Float32))
      input = buffers["input"] = ML::MetalBuffer.new(slots.to_i64 * channels * sizeof(Float32))
      output = buffers["output"] = ML::MetalBuffer.new(slots.to_i64 * channels * sizeof(Float32))
      batched_output = buffers["batched_output"] = ML::MetalBuffer.new(slots.to_i64 * channels * sizeof(Float32))
      workspace = buffers["workspace"] = ML::MetalBuffer.new(gpu.workspace_bytes)
      batched_workspace = buffers["batched_workspace"] = ML::MetalBuffer.new(batched_gpu.workspace_bytes(slots))
      project = ->(matrix : Array(Float32), x : Array(Float32)) do
        Array(Float32).new(matrix.size // width) do |row|
          width.times.sum(0_f32) { |i| matrix[row * width + i] * x[i] }
        end
      end
      oracle = ML::GGUF::Qwen4::Mixing::PleTransform.new(
        ->(x : Array(Float32)) { project.call(key, x) }, ->(x : Array(Float32)) { project.call(value, x) },
        key_gamma.each_slice(width).to_a, query_gamma.each_slice(width).to_a, conv_gamma.each_slice(width).to_a,
        Array.new(taps) { |tap| Array.new(channels) { |channel| filter[channel * taps + tap] } }, dilation, epsilon)

      view = ML::GGUF::Qwen4::Metal::Ple::View
      position = 0
      batches.each do |rows|
        expected = Array.new(rows) do |slot|
          x = values.call(width)
          residual = values.call(channels)
          (embedding.contents.as(Float32*) + slot * width).copy_from(x.to_unsafe, width)
          (input.contents.as(Float32*) + slot * channels).copy_from(residual.to_unsafe, channels)
          oracle.apply(x, residual.each_slice(width).to_a).flatten if type.f32?
        end

        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          weights = PleFixtureWeights.new(encoder, buffers, type)
          rows.times do |slot|
            embedding_offset = (slot * width * sizeof(Float32)).to_i64
            residual_offset = (slot * channels * sizeof(Float32)).to_i64
            gpu.encode(encoder, weights, view.new(embedding, embedding_offset), view.new(input, residual_offset),
              view.new(output, residual_offset), view.new(workspace), position + slot)
          end
          batched_gpu.encode_batch(encoder, weights, view.new(embedding), view.new(input), view.new(batched_output),
            view.new(batched_workspace), position, rows)
          batches_used = type.bf16? ? (rows == 2 ? 1 : 0) : rows // 32 + (rows % 32 >= 16 ? 1 : 0)
          weights.batch_projection_calls.should eq(2 * batches_used)
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait
        scalar = output.read(rows * channels)
        batched = batched_output.read(rows * channels)
        batched.each_with_index do |actual, i|
          if rows <= 2
            actual.unsafe_as(UInt32).should eq(scalar[i].unsafe_as(UInt32))
          else
            actual.should be_close(scalar[i], 3.0e-5_f32)
          end
        end
        if type.f32?
          scalar.each_with_index do |actual, i|
            actual.should be_close(expected[i // channels].not_nil![i % channels], 3.0e-6_f32)
          end
        end
        position += rows
      end
    ensure
      gpu.try &.close
      batched_gpu.try &.close
      buffers.try &.each_value(&.release)
      lease.try &.close
  end

  describe ML::GGUF::Qwen4::Metal::Ple do
    it "matches scalar output while preserving causal history with batched projections" do
      check_ple_history(32, :f32, [49, 2, 1, 33, 49])
    end

    it "matches scalar BF16 projections and PLE history bitwise across a W2 ring wrap" do
      check_ple_history(2048, :bf16, [1, 1, 1, 1, 2, 1, 1])
    end
  end
{% end %}
