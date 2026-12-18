require "./spec_helper"
require "../src/ml/metal/process_lease"
require "../src/ml/gguf/qwen_image21_weights"
require "../src/ml/gguf/qwen_image21_metal"

describe ML::GGUF::QwenImage21MetalAttentionPolicy do
  it "admits C64T16 only on opted-in single square resident cache hits" do
    policy = ML::GGUF::QwenImage21MetalAttentionPolicy
    square = StaticArray[1, 64, 64]
    policy.q5_c64t16_enabled?(true, square, "1").should be_true
    policy.q5_c64t16_enabled?(false, square, "1").should be_false
    policy.q5_c64t16_enabled?(true, nil, "1").should be_false
    policy.q5_c64t16_enabled?(true, StaticArray[1, 32, 128], "1").should be_false
    policy.q5_c64t16_enabled?(true, StaticArray[2, 64, 64], "1").should be_false
    {nil, "0", "yes"}.each { |flag| policy.q5_c64t16_enabled?(true, square, flag).should be_false }
  end
end

describe ML::GGUF::QwenImage21MetalAttentionRouteTrace do
  it "counts encoded Q5 MM128 pipelines separately and drains on each request" do
    trace = ML::GGUF::QwenImage21MetalAttentionRouteTrace.new(enabled: true)
    trace.record_q5_mm128(false)
    2.times { trace.record_q5_mm128(true) }
    trace.summary_lines(reset: true).should eq(["qwen_image21_q5_mm128_dispatches stock=1 c64t16=2"])
    trace.summary_lines.should be_empty
    disabled = ML::GGUF::QwenImage21MetalAttentionRouteTrace.new(enabled: false)
    disabled.record_q5_mm128(true)
    disabled.summary_lines.should be_empty
  end
end

{% unless flag?(:cpu_only) %}
  describe ML::GGUF::Qwen35Metal do
    it "switches between stock and C64T16 in one process and keeps partial tiles on stock" do
      path = ENV["QWEN_IMAGE21_GGUF"]?
      pending!("set QWEN_IMAGE21_GGUF for the real Q5_K projection") unless path && File.file?(path)
      pending!("Metal is unavailable") unless ML::GGUF::QwenImage21MetalBlock.available?
      pending!("M2 Max only") unless ML::Metal::Device.instance.name == "Apple M2 Max"

      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        model = ML::GGUF::QwenImage21Weights.from_gguf(path.not_nil!)
        weight = model.layers[0].gate_up
        pending!("requires a Q5_K gate/up layer") unless weight.type.q5_k?
        width = 4096
        rows = 4096
        weight.in_dim.should eq(width)
        weight.out_dim.should eq(24576)
        input = ML::MetalBuffer.from_array(Array(Float32).new(width * rows) do |i|
          (((i * 17 + (i // width) * 7) % 257) - 128).to_f32 / 257.0_f32
        end)
        buffers << input
        bytes_per_row = weight.out_dim * sizeof(Float32)
        2.times { buffers << ML::MetalBuffer.new(rows.to_i64 * bytes_per_row, ML::StorageMode::Shared) }
        reference = Bytes.new(buffers[1].contents.as(UInt8*), rows * bytes_per_row)
        selected = [] of Bool
        trace = ->(active : Bool) { selected << active; nil }
        [{false, rows}, {true, rows}, {true, 129}, {false, rows}].each_with_index do |(request, batch), index|
          output = buffers[index == 0 ? 1 : 2]
          bytes = Bytes.new(output.contents.as(UInt8*), batch * bytes_per_row)
          bytes.fill(index == 0 ? 0_u8 : 0xff_u8)
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          ML::GGUF::Qwen35Metal.encode_matmul_to_buffer(encoder, weight, input, output, batch,
            q56_wide: true, q56_wide_128: true, q5_mm128_input_first: true,
            q5_mm128_c64t16: request, q5_mm128_trace: trace).should be_true
          encoder.end_encoding
          command.commit
          command.wait
          if index == 0
            reference.any? { |byte| byte != 0 }.should be_true
          else
            (bytes == reference[0, bytes.size]).should be_true
          end
        end
        selected.should eq([false, true, false, false])
        key = "simd_mm_q5k_f32out_wide128_input_first"
        stock = ML::Metal::PipelineCache.get(key) { raise "missing stock pipeline" }
        alternate = ML::Metal::PipelineCache.get(key + "_c64t16") { raise "missing C64T16 pipeline" }
        stock.same?(alternate).should be_false
      ensure
        buffers.each(&.release)
        model.try(&.close)
        lease.close
      end
    end
  end
{% end %}
