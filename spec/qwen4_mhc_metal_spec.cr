require "spec"
require "../src/ml/models/qwen4/mixing"
require "../src/ml/models/qwen4/metal/mhc"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private MHC_TEST_DENSE_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/shared/gemm_q56k.metal") }}

  private class MhcMetalSpecWeights
    alias View = ML::GGUF::Qwen4::Metal::ExpertProjection::View

    @encoder : ML::Metal::ComputeEncoder
    @vectors : Hash(String, View)
    @projections : Hash(String, View)

    def initialize(@encoder, @vectors, @projections)
    end

    def vector(suffix : String) : View
      @vectors[suffix]
    end

    # The projection provider is bound to the same encoder used by Mhc.
    def project(suffix : String, input : View, output : View, in_dim : Int32, out_dim : Int32) : Nil
      weights = @projections[suffix]
      pipeline = ML::Metal::PipelineCache.get_or_compile("simd_mv_f32_f32", MHC_TEST_DENSE_SOURCE)
      @encoder.set_pipeline(pipeline)
      @encoder.set_buffer(weights.buffer, 0, offset: weights.offset)
      @encoder.set_buffer(input.buffer, 1, offset: input.offset)
      @encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
      @encoder.set_value(in_dim.to_u32, 3)
      @encoder.set_value(out_dim.to_u32, 4)
      @encoder.set_value(1_u32, 5)
      @encoder.dispatch_threadgroups({(out_dim - 1) // 4 + 1, 1, 1}, {128, 1, 1})
    end
  end

  describe ML::GGUF::Qwen4::Metal::Mhc do
    it "matches the CPU merged projection and combine at model width for signed, zero, and large finite values" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal unavailable"
        next
      end

      count = 4
      width = 2048
      rank = 3
      epsilon = 1.0e-6_f32
      signed = [
        [0.5_f32, -0.25_f32, 0.75_f32, -1.0_f32, 1.25_f32, 0.2_f32, -0.4_f32, 0.8_f32],
        [-0.8_f32, 0.6_f32, 0.1_f32, 0.9_f32, -0.3_f32, 0.2_f32, 0.5_f32, -0.7_f32],
        [0.1_f32, 0.3_f32, -0.5_f32, 0.7_f32, -0.9_f32, 0.4_f32, 0.6_f32, -0.2_f32],
      ]
      streams = [Array.new(width) { |i| i.even? ? 1.0e20_f32 : -1.0e20_f32 }]
      signed.each { |pattern| streams << Array.new(width) { |i| pattern[i % pattern.size] } }
      gamma = Array.new(count) { |stream| Array.new(width) { |channel| 0.8_f32 + stream * 0.03_f32 + channel * 0.01_f32 } }
      down_inject = Array.new(rank + count) do |row|
        Array.new(count * width) do |column|
          if row < rank
            (((row * 7 + column * 5) % 17) - 8).to_f32 * 0.035_f32
          else
            case row - rank
            when 0 then column == 0 ? 4.0_f32 : 0.0_f32
            when 1 then column == 0 ? -4.0_f32 : 0.0_f32
            when 2 then 0.0_f32
            else column == width ? 4.0_f32 : 0.0_f32
            end
          end
        end
      end
      up = Array.new(count * width) do |row|
        Array.new(rank) { |column| (((row * 3 + column * 5) % 11) - 5).to_f32 * 0.06_f32 }
      end
      flat_streams = streams.flatten
      flat_gamma = gamma.flatten
      flat_down_inject = down_inject.flatten
      flat_up = up.flatten
      cpu = ML::GGUF::Qwen4::Mixing.mhc_pre_merged(
        streams, gamma,
        ->(input : Array(Float32)) { down_inject.map { |row| row.zip(input).sum { |weight, value| weight * value } }.flatten },
        ->(input : Array(Float32)) { up.map { |row| row.zip(input).sum { |weight, value| weight * value } }.flatten },
        rank, epsilon
      )

      gamma_buffer = ML::MetalBuffer.from_array(flat_gamma)
      down_buffer = ML::MetalBuffer.from_array(flat_down_inject)
      up_buffer = ML::MetalBuffer.from_array(flat_up)
      stream_buffer = ML::MetalBuffer.from_array(flat_streams)
      mixed_buffer = ML::MetalBuffer.new(width.to_i64 * sizeof(Float32))
      inject_buffer = ML::MetalBuffer.new(count.to_i64 * sizeof(Float32))
      workspace_buffer = ML::MetalBuffer.new((2 * count * width + rank + count).to_i64 * sizeof(Float32))
      block = Array.new(width) { |i| (i.to_f32 - 3.0_f32) * 0.2_f32 }
      block_buffer = ML::MetalBuffer.from_array(block)
      output_buffer = ML::MetalBuffer.new(count.to_i64 * width * sizeof(Float32))

      begin
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          weights = MhcMetalSpecWeights.new(encoder,
            {"hc_attn_norm.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(gamma_buffer)},
            {"hc_attn_down_inject.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(down_buffer),
             "hc_attn_up.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(up_buffer)})
          mhc = ML::GGUF::Qwen4::Metal::Mhc.new(width, count, rank, epsilon)
          mhc.encode_pre(encoder, weights, "hc_attn",
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(stream_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(mixed_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(inject_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(workspace_buffer))
          mhc.encode_combine(encoder,
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(stream_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(block_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(inject_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(output_buffer))
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait

        mixed_buffer.read(width).zip(cpu.mixed).each { |got, want| got.should be_close(want, 2.0e-4) }
        inject = inject_buffer.read(count)
        inject.zip(cpu.inject).each { |got, want| got.should be_close(want, 2.0e-4) }
        inject[0].should be > 0.0_f32
        inject[1].should be < 0.0_f32
        inject[2].should eq(0.0_f32)
        expected_combined = ML::GGUF::Qwen4::Mixing.mhc_combine(streams, block, cpu.inject).flatten
        output_buffer.read(count * width).zip(expected_combined).each do |got, want|
          got.should be_close(want, 2.0e-4)
        end
      ensure
        output_buffer.release
        block_buffer.release
        workspace_buffer.release
        inject_buffer.release
        mixed_buffer.release
        stream_buffer.release
        up_buffer.release
        down_buffer.release
        gamma_buffer.release
      end
    ensure
      lease.try &.close
    end

    it "supports the unmixed output projection and reports checkpoint workspace" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal unavailable"
        next
      end

      width = 264
      count = 4
      rank = 3
      mhc = ML::GGUF::Qwen4::Metal::Mhc.new(width, count, rank, 1.0e-6_f32)
      mhc.workspace_bytes.should eq((2 * count * width + rank + count).to_i64 * sizeof(Float32))
      ML::GGUF::Qwen4::Metal::Mhc.new(2048, 4, 256, 1.0e-6_f32).workspace_bytes.should eq(66_576_i64)

      streams = Array.new(count) { |stream| Array.new(width) { |channel| (stream + channel + 1).to_f32 * 0.1_f32 } }
      gamma = Array.new(count) { Array.new(width, 1.0_f32) }
      down = Array.new(rank) do |row|
        Array.new(count * width) { |column| (((row * 5 + column * 7) % 13) - 6).to_f32 * 0.04_f32 }
      end
      up = Array.new(count * width) do |row|
        Array.new(rank) { |column| (((row * 3 + column * 2) % 9) - 4).to_f32 * 0.08_f32 }
      end
      cpu = ML::GGUF::Qwen4::Mixing.mhc_pre(
        streams, gamma,
        ->(input : Array(Float32)) { down.map { |row| row.zip(input).sum { |weight, value| weight * value } }.flatten },
        ->(input : Array(Float32)) { up.map { |row| row.zip(input).sum { |weight, value| weight * value } }.flatten },
        nil, 1.0e-6_f32
      )
      gamma_buffer = ML::MetalBuffer.from_array(gamma.flatten)
      down_buffer = ML::MetalBuffer.from_array(down.flatten)
      up_buffer = ML::MetalBuffer.from_array(up.flatten)
      stream_buffer = ML::MetalBuffer.from_array(streams.flatten)
      mixed_buffer = ML::MetalBuffer.new(width.to_i64 * sizeof(Float32))
      inject_buffer = ML::MetalBuffer.new(count.to_i64 * sizeof(Float32))
      workspace_buffer = ML::MetalBuffer.new(mhc.workspace_bytes)
      begin
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          weights = MhcMetalSpecWeights.new(encoder,
            {"output_hc_norm.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(gamma_buffer)},
            {"output_hc_down.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(down_buffer),
             "output_hc_up.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(up_buffer)})
          mhc.encode_pre(encoder, weights, "output_hc",
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(stream_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(mixed_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(inject_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(workspace_buffer), merged: false)
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait

        mixed_buffer.read(width).zip(cpu.mixed).each { |got, want| got.should be_close(want, 2.0e-4) }
        inject_buffer.read(count).should eq(Array.new(count, 0.0_f32))
      ensure
        workspace_buffer.release
        inject_buffer.release
        mixed_buffer.release
        stream_buffer.release
        up_buffer.release
        down_buffer.release
        gamma_buffer.release
      end
    ensure
      lease.try &.close
    end
  end
{% end %}
