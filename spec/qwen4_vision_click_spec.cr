require "./spec_helper"
require "../benchmarks/image_studio/qwen4_vision_click"

private def with_vision_click(&)
  file = File.tempfile("qwen4-vision-click", ".json")
  begin
    axes = Array.new(1152) { Array.new(8, 0.0) }
    axes[0][0] = 1.0
    weights = Array.new(30) { Array.new(2, 0.0) }
    # A single active patch attracts the elbow. Its opposite repels the shoulder.
    weights[14] = [10.0, -10.0]
    file << {block: 22, axes: axes, weights: weights,
             mean: Array.new(30, 0.0), scale: Array.new(30, 1.0)}.to_json
    file.close
    yield Qwen4VisionClick.new(file.path)
  ensure
    file.close unless file.closed?
    file.delete
  end
end

describe Qwen4VisionClick do
  it "unpacks 2x2 groups and returns points in the original crop" do
    with_vision_click do |probe|
      state = Array.new(256 * 1152, 0_f32)
      state[2 * 1152] = 1_f32  # packed row 2 is (0, 1)
      state[5 * 1152] = -1_f32 # packed row 5 is (3, 0)
      z = probe.project(state)
      z[16][0].should eq(1.0)
      z[3][0].should eq(-1.0)
      result = probe.localize(z, [0.0, 191.0])
      result[:elbow][0].should be_close(5.5, 1e-5)
      result[:elbow][1].should be_close(17.5, 1e-5)
      result[:shoulder][0].should be_close(41.5, 1e-5)
      result[:shoulder][1].should be_close(5.5, 1e-5)
      probe.click(state, [0.0, 191.0]).should eq(result)
    end
  end

  it "rejects malformed captures, unsafe IDs and invalid click coordinates" do
    with_vision_click do |probe|
      expect_raises(ArgumentError, /capture size/) { probe.project([0_f32]) }
      expect_raises(ArgumentError, /nonfinite/) { probe.project(Array.new(256 * 1152, Float32::NAN)) }
      expect_raises(ArgumentError, /capture id/) { probe.click("../other", [0.0, 0.0]) }
      z = Array.new(256) { Array.new(8, 0.0) }
      expect_raises(ArgumentError, /invalid palm/) { probe.localize(z, [192.0, 0.0]) }
      expect_raises(ArgumentError, /invalid palm/) { probe.localize(z, [0.0, Float64::NAN]) }
    end
  end
end
