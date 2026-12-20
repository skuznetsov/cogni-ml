require "spec"
require "file_utils"
require "random/secure"
require "../src/ml/models/qwen_image21/studio/scene_decode"

private def with_scene_decoder(&block : String, String ->)
  dir = File.join(Dir.tempdir, "scene-decode-#{Random::Secure.hex(12)}")
  Dir.mkdir(dir)
  keys = %w[COGNI_IMAGE_SCENE_CODEC COGNI_IMAGE_SCENE_QWEN_DIR IDEOGRAM46_BF16_MODEL_DIR]
  previous = keys.map { |key| {key, ENV[key]?} }.to_h
  begin
    codec = File.join(dir, "codec")
    ENV[keys[0]] = codec
    ENV[keys[1]] = dir
    ENV.delete(keys[2])
    yield dir, codec
  ensure
    previous.each do |key, value|
      if value
        ENV[key] = value
      else
        ENV.delete(key)
      end
    end
    FileUtils.rm_rf(dir)
  end
end

describe ML::QwenImage21::Studio::SceneDecode do
  it "runs only the configured codec and cleans up its files" do
    with_scene_decoder do |dir, codec|
      ML::PNG.write(File.join(dir, "fixture.png"), Array(UInt8).new(192 * 192 * 4, 42_u8), 192, 192, alpha: true)
      File.write(codec, <<-SH)
        #!/bin/sh
        set -eu
        test "$1" = decode
        test "$2" = qwen
        test "$4" = 192
        test "$(cat "$6")" = latent
        cp "$3/fixture.png" "$5/scene.png"
        SH
      File.chmod(codec, 0o755)
      decoder = ML::QwenImage21::Studio::SceneDecode.new(dir)
      decoder.available?("qwen").should be_true
      decoder.available?("ideogram").should be_false
      decoder.decode("qwen", "latent".to_slice).should eq(File.read(File.join(dir, "fixture.png")).to_slice)
      Dir.glob(File.join(dir, "scene-*")).should be_empty
      expect_raises(ML::QwenImage21::Studio::SceneDecode::UnavailableError) { decoder.decode("ideogram", Bytes.empty) }
    end
  end

  it "rejects invalid output and releases the decoder after failure" do
    with_scene_decoder do |dir, codec|
      File.write(codec, "#!/bin/sh\nprintf invalid > \"$5/scene.png\"\n")
      File.chmod(codec, 0o755)
      decoder = ML::QwenImage21::Studio::SceneDecode.new(dir)
      2.times do
        expect_raises(ML::QwenImage21::Studio::SceneDecode::UnavailableError) { decoder.decode("qwen", Bytes.empty) }
        Dir.glob(File.join(dir, "scene-*")).should be_empty
      end
    end
  end

  it "rejects overlap while the native process is running" do
    with_scene_decoder do |dir, codec|
      File.write(codec, <<-SH)
        #!/bin/sh
        touch "$3/started"
        i=0
        until test -f "$3/release"; do
          i=$((i + 1))
          test "$i" -lt 300 || exit 1
          sleep 0.01
        done
        cp "$3/fixture.png" "$5/scene.png"
        SH
      File.chmod(codec, 0o755)
      ML::PNG.write(File.join(dir, "fixture.png"), Array(UInt8).new(192 * 192 * 4, 42_u8), 192, 192, alpha: true)
      decoder = ML::QwenImage21::Studio::SceneDecode.new(dir)
      done = Channel(Bool).new
      spawn do
        begin
          decoder.decode("qwen", Bytes.empty)
          done.send(true)
        rescue
          done.send(false)
        end
      end
      200.times do
        break if File.exists?(File.join(dir, "started"))
        sleep 10.milliseconds
      end
      File.exists?(File.join(dir, "started")).should be_true
      begin
        expect_raises(ML::QwenImage21::Studio::SceneDecode::BusyError) { decoder.decode("qwen", Bytes.empty) }
      ensure
        File.touch(File.join(dir, "release"))
      end
      done.receive.should be_true
    end
  end
end
