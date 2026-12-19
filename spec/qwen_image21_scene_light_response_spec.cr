require "./spec_helper"
require "file_utils"
require "../src/ml/models/qwen_image21/studio/scene_light_response"

alias LightResponse = ML::QwenImage21::Studio::SceneLightResponse

private def light_fixture(dir : String, codec : String)
  channels = codec == "qwen" ? 64 : 128
  File.write(File.join(dir, "model.json"), %({"version":1,"codec":"#{codec}","width":1}))
  io = IO::Memory.new
  write = ->(v : Float32) { io.write_bytes(v, IO::ByteFormat::LittleEndian) }
  channels.times { write.call(0_f32) }
  channels.times { write.call(1_f32) }
  channels.times { |c| write.call(c == 0 ? 1_f32 : 0_f32) }
  write.call(0_f32)
  [5, 7, 3, 1].each do |k|
    9.times { |j| write.call(j == k ? 0.5_f32 : 0_f32) }
    write.call(0_f32)
  end
  write.call(0.1_f32)
  write.call(0_f32)
  (3 * channels).times do |c|
    write.call(c == 0 ? 1_f32 : c == channels + 1 ? 2_f32 : c == 2 * channels + 2 ? 3_f32 : 0_f32)
  end
  (3 * channels).times do |c|
    write.call(0_f32)
  end
  File.write(File.join(dir, "weights.f32"), io.to_slice)
end

private def with_light_dir(&)
  dir = File.join(Dir.tempdir, "scene-light-#{Random::Secure.hex(12)}")
  Dir.mkdir(dir)
  begin
    yield dir
  ensure
    FileUtils.rm_rf(dir)
  end
end

describe LightResponse do
  it "evaluates packed tokens with zero padding, dilation, and ordered residuals" do
    with_light_dir do |dir|
      light_fixture(dir, "qwen")
      model = LightResponse.load(dir, "qwen")
      source = Array.new(32 * 32 * 64, 0_f32)
      1024.times { |p| source[p * 64] = ((p * 7 + p // 32) % 19).to_f32 / 19 }
      saved = source.dup
      scene = model.analyze(source)
      x = Array.new(1024) do |p|
        v = source[p * 64]
        v / (1_f32 + Math.exp(-v))
      end
      [{0, 1, 1}, {1, 0, 2}, {0, -1, 4}, {-1, 0, 1}].each do |dy, dx, dilation|
        x = Array.new(1024) do |p|
          y, col = p.divmod(32)
          yy, xx = y + dy * dilation, col + dx * dilation
          v = (0...32).includes?(yy) && (0...32).includes?(xx) ? 0.5_f32 * x[yy * 32 + xx] : 0_f32
          x[p] + v / (1_f32 + Math.exp(-v))
        end
      end
      expected_light = Math.tanh(x.sum(0_f32) * 0.1_f32 / 1024)
      scene.light.should be_close(expected_light, 1e-5)
      scene.render(scene.light).should eq(saved)
      target = -0.7_f32
      result = scene.render(target)
      d1 = target - scene.light
      d2 = target**2 - scene.light**2
      d3 = target**3 - scene.light**3
      1024.times do |p|
        result[p * 64].should be_close(saved[p * 64] + d1 * x[p], 1e-5)
        result[p * 64 + 1].should be_close(2 * d2 * x[p], 1e-5)
        result[p * 64 + 2].should be_close(3 * d3 * x[p], 1e-5)
        result[p * 64 + 3].should eq(0_f32)
      end
      tokens = [1023, 0, 513, 0]
      patch = scene.render_tokens(target, tokens)
      patch.should eq(tokens.flat_map { |t| result[t * 64, 64] })
      scene.render_tokens(scene.light, tokens).should eq(tokens.flat_map { |t| saved[t * 64, 64] })
      scene.render_tokens(target, [] of Int32).should be_empty
      expect_raises(ArgumentError) { scene.render_tokens(target, [-1]) }
      expect_raises(ArgumentError) { scene.render_tokens(target, [1024]) }
      expect_raises(ArgumentError) { scene.render_tokens(Float32::NAN, [0]) }
      source[0] = 123_f32
      scene.original.should eq(saved)
      scene.original[0] = 456_f32
      result[0] = 789_f32
      scene.original.should eq(saved)
      scene.reverse.should eq(scene.render(-scene.light))
      scene.render(target).should_not eq(result)
    end
  end

  it "validates both codecs, sources, targets and weight files" do
    with_light_dir do |dir|
      light_fixture(dir, "ideogram")
      model = LightResponse.load(dir, "ideogram")
      source = Array.new(1024 * 128, 0_f32)
      scene = model.analyze(source)
      expect_raises(ArgumentError) { model.analyze(source[1..]) }
      source[0] = Float32::NAN
      expect_raises(ArgumentError) { model.analyze(source) }
      expect_raises(ArgumentError) { scene.render(Float32::NAN) }
      expect_raises(ArgumentError) { scene.render(1.1_f32) }
      expect_raises(ArgumentError) { LightResponse.load(dir, "qwen") }
      expect_raises(ArgumentError) { LightResponse.load(dir, "other") }
      path = File.join(dir, "weights.f32")
      File.write(path, "bad")
      expect_raises(ArgumentError) { LightResponse.load(dir, "ideogram") }
      light_fixture(dir, "ideogram")
      bytes = File.read(path).to_slice.dup
      IO::ByteFormat::LittleEndian.encode(Float32::NAN, bytes[0, 4])
      File.write(path, bytes)
      expect_raises(ArgumentError) { LightResponse.load(dir, "ideogram") }
      light_fixture(dir, "ideogram")
      bytes = File.read(path).to_slice.dup
      IO::ByteFormat::LittleEndian.encode(0_f32, bytes[128 * 4, 4])
      File.write(path, bytes)
      expect_raises(ArgumentError) { LightResponse.load(dir, "ideogram") }
      File.write(File.join(dir, "model.json"), %({"version":1,"codec":"ideogram","width":129}))
      expect_raises(ArgumentError) { LightResponse.load(dir, "ideogram") }
    end
  end
end
