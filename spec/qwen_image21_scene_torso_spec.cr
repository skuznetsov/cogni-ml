require "spec"
require "../benchmarks/image_studio/scene_torso"

private def torso_weights : Bytes
  count = SceneTorso::SHAPES.sum { |o, i, k| o * i * k * k + o }
  bytes = Bytes.new(4 + (count + 3) * 4, 0_u8)
  bytes[0, 4].copy_from("QTB1".to_slice)
  bytes
end

private def torso_weight(bytes : Bytes, layer : Int32, index : Int32, value : Float32)
  offset = 4
  layer.times do |l|
    o, i, k = SceneTorso::SHAPES[l]
    offset += (o * i * k * k + o) * 4
  end
  IO::ByteFormat::LittleEndian.encode(value, bytes[offset + index * 4, 4])
end

describe SceneTorso do
  it "validates sizes before passing scratch buffers to Accelerate" do
    x = Array(Float32).new(256, 0_f32)
    weights = {Array(Float32).new(9, 0_f32), [0_f32]}
    expect_raises(ArgumentError, /shape/) do
      SceneConvolution.conv(x, 1, 1, 3, weights, 1, x.dup, Array(Float32).new(256*9 - 1, 0_f32))
    end
  end

  it "uses the first maximum and stable clipped neighborhood softmax" do
    logits = Array(Float32).new(256, 1000_f32)
    SceneTorso.anchor(logits).should eq([11.5, 11.5])
    logits[255] = 2000_f32
    SceneTorso.anchor(logits).should eq([185.5, 185.5])
    logits[0] = Float32::NAN
    expect_raises(ArgumentError) { SceneTorso.anchor(logits) }
    expect_raises(ArgumentError) { SceneTorso.anchor([] of Float32) }
  end

  it "normalizes input, applies padded residual convolutions, and selects the left shoulder on ties" do
    weights = torso_weights
    torso_weight(weights, 0, 0, 1_f32)
    # Channel zero, center tap of the first residual convolution.
    torso_weight(weights, 1, 4, 1_f32)
    # Channel zero, left tap of the second residual convolution.
    torso_weight(weights, 2, 3, 1_f32)
    torso_weight(weights, 3, 0, 1_f32)
    offset = weights.size - 12
    IO::ByteFormat::LittleEndian.encode(10_f32, weights[offset, 4])
    IO::ByteFormat::LittleEndian.encode(2_f32, weights[offset + 4, 4])
    IO::ByteFormat::LittleEndian.encode(3_f32, weights[offset + 8, 4])
    File.tempfile("torso") do |f|
      f.write(weights)
      f.flush
      model = SceneTorso.new(f.path)
      input = Bytes.new(256 * 64 * 4, 0_u8)
      IO::ByteFormat::LittleEndian.encode(3_f32, input[0, 4])
      IO::ByteFormat::LittleEndian.encode(4_f32, input[4, 4])
      logits = model.predict(input)
      logits[0].should be_close(9.6_f32, 1e-5_f32)
      logits[1].should be_close(9.6_f32, 1e-5_f32)
      logits[16].should eq(0_f32)
      _, shoulders = model.geometry(Array(Float32).new(256, 0_f32))
      field = Array(Float32).new(256 * 6, 0_f32)
      points = model.points(field, shoulders, 11.5, 13.5)
      points[1].should eq(shoulders[0])
      points[2].should eq([11.5, 13.5])
      points[0][1].should be_close(0.75 * ((13.5 + 13.5) / 2 + 3) + 0.25 * 13.5, 1e-8)
      expect_raises(ArgumentError) { model.predict(Bytes.empty) }
      IO::ByteFormat::LittleEndian.encode(Float32::INFINITY, input[0, 4])
      expect_raises(ArgumentError) { model.predict(input) }
    end
  end

  it "uses the dilation encoded by each torso header" do
    [1, 2, 3].each do |dilation|
      weights = torso_weights
      weights[0, 4].copy_from("QTB#{dilation}".to_slice)
      torso_weight(weights, 0, 0, 1_f32)
      torso_weight(weights, 2, 3, 1_f32)
      torso_weight(weights, 3, 0, 1_f32)
      File.tempfile("torso-dilation") do |f|
        f.write(weights)
        f.flush
        model = SceneTorso.new(f.path)
        input = Bytes.new(256 * 64 * 4, 0_u8)
        IO::ByteFormat::LittleEndian.encode(1_f32, input[0, 4])
        logits = model.predict(input)
        logits[0].should eq(8_f32)
        logits[dilation].should eq(8_f32)
        logits[dilation - 1].should eq(0_f32) if dilation > 1
      end
    end
  end

  it "rejects nonfinite parameters and invalid headers" do
    weights = torso_weights
    IO::ByteFormat::LittleEndian.encode(Float32::NAN, weights[weights.size - 4, 4])
    File.tempfile("torso-invalid") do |f|
      f.write(weights)
      f.flush
      expect_raises(ArgumentError) { SceneTorso.new(f.path) }
    end
    File.tempfile("torso-header") do |f|
      f.write(Bytes.new(weights.size, 0_u8))
      f.flush
      expect_raises(ArgumentError) { SceneTorso.new(f.path) }
    end
  end
end
