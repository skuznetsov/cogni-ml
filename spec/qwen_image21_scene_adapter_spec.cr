require "spec"
require "file_utils"
require "random/secure"
require "../src/ml/models/qwen_image21/studio/scene_adapter"

def scene_adapter_tmpdir(&block : String ->)
  dir = File.join(Dir.tempdir, "scene-adapter-#{Random::Secure.hex(12)}")
  Dir.mkdir(dir)
  begin
    yield dir
  ensure
    FileUtils.rm_rf(dir)
  end
end

describe ML::QwenImage21::Studio::SceneAdapter do
  it "rejects unknown codecs and malformed weights" do
    expect_raises(ArgumentError) { ML::QwenImage21::Studio::SceneAdapter.load(".", "other") }
    scene_adapter_tmpdir do |dir|
      File.write(File.join(dir, "scene_adapter_qwen.bin"), "bad")
      expect_raises(ArgumentError) { ML::QwenImage21::Studio::SceneAdapter.load(dir, "qwen") }
    end
  end

  it "uses the position baseline and rejects invalid features" do
    scene_adapter_tmpdir do |dir|
      File.open(File.join(dir, "scene_adapter_qwen.bin"), "wb") do |io|
        io << "SCNADP01"
        io.write_bytes(0_u32, IO::ByteFormat::LittleEndian)
        count = 64 * 384 + 64 + 64 * 3 * 3 * 64 + 64 + 64 * 64 + 64
        count.times { io.write_bytes(0_f32, IO::ByteFormat::LittleEndian) }
        (12 * 12 * 64).times { |i| io.write_bytes(i.to_f32, IO::ByteFormat::LittleEndian) }
      end
      adapter = ML::QwenImage21::Studio::SceneAdapter.load(dir, "qwen")
      x = Array(Float32).new(96 * 96 * 6, 0_f32)
      y = adapter.predict(x)
      y.size.should eq(12 * 12 * 64)
      y.last.should eq((y.size - 1).to_f32)
      expect_raises(ArgumentError) { adapter.predict([] of Float32) }
      x[0] = Float32::NAN
      expect_raises(ArgumentError) { adapter.predict(x) }
    end
  end
end
