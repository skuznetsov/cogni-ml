require "./spec_helper"
require "../src/ml/gguf/qwen_image21_metal"

private alias PrestepPolicy = ML::GGUF::QwenImage21MetalPrestepPolicy

describe "Qwen Image resident weight streaming" do
  it "requires explicit opt-in for a single 1024-square text request on M2 Max" do
    device = "Apple M2 Max"
    image = StaticArray[1, 64, 64]
    mask = Array(Bool).new(121, false)
    PrestepPolicy.windowed?(device, [image], mask, nil).should be_false
    PrestepPolicy.windowed?(device, [image], mask, "1").should be_true
    PrestepPolicy.windowed?(device, [image], mask, "0").should be_false
    PrestepPolicy.windowed?(device, [image], mask, "unknown").should be_false
    PrestepPolicy.windowed?("Apple M2", [image], mask, "1").should be_false
    PrestepPolicy.windowed?(device, [StaticArray[1, 32, 128]], mask, "1").should be_false
    PrestepPolicy.windowed?(device, [image, image], mask, "1").should be_false
    PrestepPolicy.windowed?(device, [image], [] of Bool, "1").should be_false
    PrestepPolicy.windowed?(device, [image], Array(Bool).new(512, false), "1").should be_true
    PrestepPolicy.windowed?(device, [image], Array(Bool).new(513, false), "1").should be_false
    PrestepPolicy.windowed?(device, [image], mask, "hybrid").should be_true
    PrestepPolicy.windowed?("Apple M2", [image], mask, "hybrid").should be_false
    PrestepPolicy.windowed?(device, [image, image], mask, "hybrid").should be_false
    mask[7] = true
    PrestepPolicy.windowed?(device, [image], mask, "hybrid").should be_false
    PrestepPolicy.windowed?(device, [image], mask, "1").should be_false
  end

  {% unless flag?(:cpu_only) %}
    it "bounds in-flight work and checks both final completions" do
      ML::Metal::Device.init!.should be_true
      recorder = ML::GGUF::QwenImage21MetalPhaseRecorder.new(lookahead: true)
      first = ML::Metal::CommandBuffer.new
      begin
        second, encoder = recorder.rotate(first, ML::Metal::ComputeEncoder.new(first), "layer")
        first.committed?.should be_true
        recorder.command_buffers.should eq(0)
        third, encoder = recorder.rotate(second, encoder, "layer")
        first.completed_successfully?.should be_true
        recorder.command_buffers.should eq(1)
        recorder.finish(third, encoder, "head")
        second.completed_successfully?.should be_true
        third.completed_successfully?.should be_true
        recorder.command_buffers.should eq(3)
      ensure
        recorder.drain
      end
      recorder.command_buffers.should eq(3)
    end

    it "rejects a different queue and drains pending work on an interrupted encode" do
      ML::Metal::Device.init!.should be_true
      recorder = ML::GGUF::QwenImage21MetalPhaseRecorder.new(lookahead: true)
      first = ML::Metal::CommandBuffer.new
      other = ML::Metal::CommandBuffer.new(queue: ML::Metal::CommandQueue.new)
      other_encoder = ML::Metal::ComputeEncoder.new(other)
      begin
        unused, encoder = recorder.rotate(first, ML::Metal::ComputeEncoder.new(first), "layer")
        encoder.end_encoding
        unused.discard
        expect_raises(ArgumentError, /same Metal queue/) do
          recorder.finish(other, other_encoder, "head")
        end
        other.committed?.should be_false
      ensure
        recorder.drain
        other_encoder.end_encoding
        other.discard
      end
      first.completed_successfully?.should be_true
      recorder.command_buffers.should eq(1)
    end
  {% end %}
end
