require "./spec_helper"
require "file_utils"
require "../src/ml/models/qwen_image21/studio/light_analyzer"

private alias Analyzer = ML::QwenImage21::Studio::LightAnalyzer

private def write_f32(path : String, values : Array(Float32))
  File.open(path, "wb") do |io|
    values.each { |v| io.write_bytes(v, IO::ByteFormat::LittleEndian) }
  end
end

describe Analyzer do
  it "orders block and global statistics with channels innermost" do
    c = 64
    latent = Array(Float32).new(1024 * c) do |i|
      pixel = i // c
      ((pixel // 32) * 2 + pixel % 32 + (i % c) * 100).to_f32
    end
    x = Analyzer.descriptor(latent, "qwen")
    x.size.should eq(36 * c)
    x[0].should be_close(10.5, 1e-10)
    x[1].should be_close(110.5, 1e-10)
    x[4 * c].should be_close(26.5, 1e-10)
    x[15 * c].should be_close(82.5, 1e-10)
    x[16 * c].should be_close(Math.sqrt(5.0 * 63 / 12), 1e-10)
    x[32 * c].should be_close(46.5, 1e-10)
    x[33 * c].should be_close(Math.sqrt(5.0 * 1023 / 12), 1e-10)
    x[34 * c].should eq(1.0)
    x[35 * c].should eq(2.0)
  end

  it "accepts ideogram channels and rejects malformed or nonfinite inputs" do
    latent = Array(Float32).new(1024 * 128, 2.0_f32)
    x = Analyzer.descriptor(latent, "ideogram")
    x.size.should eq(36 * 128)
    x[31 * 128].should eq(0.0)
    expect_raises(ArgumentError) { Analyzer.descriptor(latent, "qwen") }
    expect_raises(ArgumentError) { Analyzer.descriptor(latent, "other") }
    latent[17] = Float32::NAN
    expect_raises(ArgumentError) { Analyzer.descriptor(latent, "ideogram") }
  end

  it "loads the exact row-major model layout and decodes all six outputs" do
    dir = File.tempname("light-analyzer")
    Dir.mkdir(dir)
    begin
      d = 36 * 64
      File.write(File.join(dir, "model.json"), %({"version":1,"codec":"qwen","hidden":64,"features":#{d},"outputs":6}))
      weights = Array(Float32).new(2 * d + d * 64 + 64 + 64 * 6 + 18, 0.0_f32)
      d.times { |i| weights[d + i] = 2.0_f32 }
      weights[2 * d] = 3.0_f32
      w2 = 2 * d + d * 64 + 64
      weights[w2] = 4.0_f32
      b2 = w2 + 64 * 6
      6.times do |j|
        weights[b2 + j] = j.to_f32
        weights[b2 + 6 + j] = 1.0_f32
        weights[b2 + 12 + j] = 2.0_f32
      end
      write_f32(File.join(dir, "weights.f32"), weights)
      model = Analyzer::Model.new(dir, "qwen")
      latent = Array(Float32).new(1024 * 64, 1.0_f32)
      model.predict(latent).should eq([49.0, 3.0, 5.0, 7.0, 9.0, 11.0])
      result = Analyzer.result("a/b.f32", [12.0, 30.0, 1.0, -1.0, 2.0, 3.0])
      result[:file].should eq("b.f32")
      result[:diameter].should eq(8.0)
      result[:rgb].sum.should be_close(3.0, 1e-12)
      (result[:rgb][0] / result[:rgb][1]).should eq(2.0)
      expect_raises(ArgumentError) { Analyzer::Model.new(dir, "ideogram") }
      weights[d] = 0.0_f32
      write_f32(File.join(dir, "weights.f32"), weights)
      expect_raises(ArgumentError) { Analyzer::Model.new(dir, "qwen") }
      weights[d] = 2.0_f32
      weights[0] = Float32::INFINITY
      write_f32(File.join(dir, "weights.f32"), weights)
      expect_raises(ArgumentError) { Analyzer::Model.new(dir, "qwen") }
      File.write(File.join(dir, "weights.f32"), "x")
      expect_raises(ArgumentError) { Analyzer::Model.new(dir, "qwen") }
    ensure
      FileUtils.rm_r(dir)
    end
  end
end
