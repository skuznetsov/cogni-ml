require "./spec_helper"
require "../src/ml/models/qwen_image21/studio/latent_lighting"

alias Lighting = ML::QwenImage21::Studio::LatentLighting

describe Lighting do
  it "backs off around a changed silhouette without widening support or wrapping rows" do
    model = Lighting.new(5, 3, 1)
    source = Array.new(15, 0_f32)
    edited = Array.new(15, 0.5_f32)
    mask = Array.new(15, 0.8_f32)
    mask[5] = 0_f32
    model.stable_coverage(source, edited, mask).should eq(mask)
    edited[5] = 10_f32
    reduced = model.stable_coverage(source, edited, mask)
    [0, 1, 5, 6, 10, 11].each { |i| reduced[i].should eq(0_f32) }
    [4, 7, 9, 14].each { |i| reduced[i].should eq(mask[i]) }
    model.stable_coverage(source, edited, source).should eq(source)
  end

  it "derives a scalar residual guide without leaking channel scale or offset" do
    model = Lighting.new(5, 3, 2)
    values = Array.new(30, 3_f32)
    model.residual_guide(values).should eq(Array.new(15, 0_f32))
    values[2 * 7 + 1] = -1_f32
    guide = model.residual_guide(values)
    guide[7].should be > guide[6]
    guide[5].should eq(0_f32)
    guide.sum { |v| v * v }.should be_close(15.0, 0.0001)
    model.residual_guide(values.map { |v| 2_f32 * v + 1_f32 }).should eq(guide)
    expect_raises(ArgumentError) { model.residual_guide([1_f32]) }
  end

  it "retains source texture while transferring a constant change on a rectangular grid" do
    width, height, channels = 13, 7, 2
    source = Array(Float32).new(width * height * channels) do |i|
      ((i // channels) % 7).to_f32 * 0.3_f32 + (i % channels).to_f32
    end
    edited = source.map { |v| v + 0.4_f32 }
    coverage = Array.new(width * height, 1.0_f32)
    result = Lighting.new(width, height, channels).transfer(source, edited, coverage)
    result.each_with_index { |v, i| v.should be_close(source[i] + 0.4_f32, 1e-5_f32) }
  end

  it "smooths a shifted high frequency pattern in the delta while retaining source detail" do
    width, height = 17, 13
    source = Array(Float32).new(width * height) do |i|
      ((i % width + i // width) % 2 == 0 ? 1 : -1).to_f32
    end
    edited = source.map { |v| -v + 0.3_f32 }
    result = Lighting.new(width, height, 1).transfer(source, edited, Array.new(width * height, 1.0_f32))
    center = 6 * width + 8
    (result[center] - source[center]).should be_close(0.3_f32, 0.12_f32)
    (result[center] - result[center + 1]).abs.should be > 1.5_f32
  end

  it "excludes zero coverage from pooling and leaves those edited cells untouched" do
    source = Array.new(5, 0.0_f32)
    edited = [1000.0_f32, 0.5_f32, 0.5_f32, 0.5_f32, -1000.0_f32]
    coverage = [0.0_f32, 1.0_f32, 1.0_f32, 1.0_f32, 0.0_f32]
    result = Lighting.new(5, 1, 1).transfer(source, edited, coverage)
    result[0].should eq(edited[0])
    result[4].should eq(edited[4])
    (1..3).each { |i| result[i].should be_close(0.5_f32, 1e-5_f32) }
  end

  it "blends from edited toward the estimate for fractional coverage" do
    source = [0.0_f32, 0.0_f32, 0.0_f32]
    edited = [0.0_f32, 1.0_f32, 0.0_f32]
    coverage = [1.0_f32, 0.5_f32, 1.0_f32]
    result = Lighting.new(3, 1, 1).transfer(source, edited, coverage)
    # The center blends its edited value with the pooled delta.
    result[1].should be > 0.5_f32
    result[1].should be < 1.0_f32
  end

  it "projects the pooled delta onto the optional direction" do
    source = [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32]
    edited = [3.0_f32, 5.0_f32, 5.0_f32, 7.0_f32]
    result = Lighting.new(2, 1, 2).transfer(source, edited, [1.0_f32, 1.0_f32], [2.0_f32, 0.0_f32])
    result.should eq([3.0_f32, 2.0_f32, 5.0_f32, 4.0_f32])
  end

  it "rejects a phase shift repeated in the same feature of every token only with a calibrated axis" do
    # Every token encodes one repeat. The phase shift looks like a DC
    # change across tokens, so spatial averaging alone cannot remove it.
    layer = Lighting.new(4, 3, 2)
    mask = Array.new(12, 1_f32)
    source = Array.new(24) { |i| i.even? ? 1_f32 : -1_f32 }
    axis = layer.calibrate(source, source.map { |v| v - 0.5_f32 }, mask)
    edited = source.map { |v| -v + 0.25_f32 }
    layer.transfer(source, edited, mask).should eq(edited)
    layer.transfer(source, edited, mask, axis).should eq(source.map { |v| v + 0.25_f32 })
    expect_raises(ArgumentError) { layer.calibrate(source, source, mask) }
  end

  it "uses the optional guide to reduce pooling across a discontinuity" do
    source = Array.new(6, 0.0_f32)
    edited = [0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32, 1.0_f32, 1.0_f32]
    coverage = Array.new(6, 1.0_f32)
    model = Lighting.new(6, 1, 1)
    plain = model.transfer(source, edited, coverage)
    guided = model.transfer(source, edited, coverage, guide: [0.0_f32, 0.0_f32, 0.0_f32, 10.0_f32, 10.0_f32, 10.0_f32])
    guided[2].should be < plain[2]
    guided[3].should be > plain[3]
  end

  it "calibrates the coverage-weighted per-channel delta" do
    model = Lighting.new(3, 1, 2)
    source = [1.0_f32, 2.0_f32, 3.0_f32, 4.0_f32, 5.0_f32, 6.0_f32]
    dimmed = [3.0_f32, 0.0_f32, 7.0_f32, 0.0_f32, 100.0_f32, 100.0_f32]
    result = model.calibrate(source, dimmed, [1.0_f32, 0.5_f32, 0.0_f32])
    result[0].should be_close(8.0_f32 / 3, 1e-5_f32)
    result[1].should be_close(-8.0_f32 / 3, 1e-5_f32)
    expect_raises(ArgumentError) { model.calibrate(source, dimmed, Array.new(3, 0.0_f32)) }
  end

  it "rejects invalid dimensions, shapes, weights and nonfinite inputs" do
    expect_raises(ArgumentError) { Lighting.new(0, 2, 1) }
    model = Lighting.new(2, 1, 2)
    values = Array.new(4, 0.0_f32)
    coverage = Array.new(2, 1.0_f32)
    expect_raises(ArgumentError) { model.transfer(values[0, 3], values, coverage) }
    expect_raises(ArgumentError) { model.transfer(values, values, [1.0_f32]) }
    expect_raises(ArgumentError) { model.transfer(values, values, [1.1_f32, 0.0_f32]) }
    expect_raises(ArgumentError) { model.transfer(values, values, [Float32::NAN, 0.0_f32]) }
    expect_raises(ArgumentError) { model.transfer([Float32::INFINITY, 0.0_f32, 0.0_f32, 0.0_f32], values, coverage) }
    expect_raises(ArgumentError) { model.transfer(values, values, coverage, direction: [0.0_f32, 0.0_f32]) }
    expect_raises(ArgumentError) { model.transfer(values, values, coverage, direction: [1.0_f32]) }
    expect_raises(ArgumentError) { model.transfer(values, values, coverage, guide: [0.0_f32]) }
    expect_raises(ArgumentError) { model.transfer(values, values, coverage, guide: [Float32::NAN, 0.0_f32]) }
  end
end
