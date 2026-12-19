require "spec"
require "json"
require "file_utils"
require "../src/ml/models/qwen_image21/studio/latent_preview_decoder"

private def preview_fixture(dir : String, codec = "qwen")
  c = codec == "qwen" ? 64 : 128
  widths = [2, 2, 2]
  File.write(File.join(dir, "model.json"), {version: 1, codec: codec, widths: widths}.to_json)
  File.open(File.join(dir, "weights.f32"), "wb") do |io|
    c.times { io.write_bytes(0.0_f32, IO::ByteFormat::LittleEndian) }
    c.times { io.write_bytes(1.0_f32, IO::ByteFormat::LittleEndian) }
    [{1, c, 2}, {3, 2, 8}, {3, 2, 8}, {3, 2, 64}].each do |(k, ins, outs)|
      outs.times do |o|
        k.times do |y|
          k.times do |x|
            ins.times do |i|
              v = i == o % ins && ((y == k // 2 && x == k // 2) || (k == 3 && y == 0 && x == 0)) ? 0.25_f32 : 0.0_f32
              io.write_bytes(v, IO::ByteFormat::LittleEndian)
            end
          end
        end
      end
      outs.times { |o| io.write_bytes((o % 3).to_f32 * 0.01_f32, IO::ByteFormat::LittleEndian) }
    end
  end
end

# Independent scalar evaluation of the fixture at a single shuffled output.
private def preview_reference(input : Array(Float32), layer : Int32, y : Int32, x : Int32, c : Int32) : Float32
  sizes = [32, 32, 64, 128]
  ins = [64, 2, 2, 2]
  rs = [1, 2, 2, 4]
  r = rs[layer]
  channels = [2, 2, 2, 4][layer]
  o = ((y % r) * r + x % r) * channels + c
  iy = y // r
  ix = x // r
  value = (o % 3).to_f32 * 0.01_f32
  taps = layer == 0 ? [{0, 0}] : [{-1, -1}, {0, 0}]
  taps.each do |dy, dx|
    ny = iy + dy
    nx = ix + dx
    next unless 0 <= ny < sizes[layer] && 0 <= nx < sizes[layer]
    ic = o % ins[layer]
    v = if layer == 0
          input[(ny * 32 + nx) * 64 + ic]
        else
          preview_reference(input, layer - 1, ny, nx, ic)
        end
    value += v * 0.25_f32
  end
  layer < 3 && value < 0 ? value * 0.1_f32 : value
end

{% if flag?(:darwin) %}
  describe ML::QwenImage21::Studio::LatentPreviewDecoder do
    it "matches a fresh decode after local changes and reversions at boundaries" do
      dir = File.tempname("preview")
      Dir.mkdir(dir)
      begin
        preview_fixture(dir)
        decoder = ML::QwenImage21::Studio::LatentPreviewDecoder.load(dir, "qwen")
        input = Array(Float32).new(32 * 32 * 64, 0.0_f32)
        session = decoder.start(input)
        session.last_counts.should eq([1024, 1024, 4096, 16384])
        original = session.pixels
        input[0] = 2.0_f32
        input[-64] = -2.0_f32
        session.update(input).should eq(decoder.start(input).pixels)
        session.last_counts[0].should eq(2)
        session.last_counts[3].should be < 16384
        original.should_not eq(session.pixels)
        input[0] = 0.0_f32
        input[-64] = 0.0_f32
        session.update(input).should eq(original)
        session.update(input)
        session.last_counts.should eq([0, 0, 0, 0])
        original.size.should eq(512 * 512 * 4)
        expect_raises(ArgumentError) { session.update([Float32::NAN]) }
        input[1] = Float32::NAN
        expect_raises(ArgumentError) { session.update(input) }
      ensure
        FileUtils.rm_rf(dir)
      end
    end

    it "matches scalar convolution and shuffle at interior and padded boundaries" do
      dir = File.tempname("preview")
      Dir.mkdir(dir)
      begin
        preview_fixture(dir)
        decoder = ML::QwenImage21::Studio::LatentPreviewDecoder.load(dir, "qwen")
        input = Array(Float32).new(32 * 32 * 64) { |i| ((i * 17 % 41) - 20).to_f32 / 10 }
        pixels = decoder.start(input).pixels
        [0, 1, 3, 4, 15, 16, 127, 255, 510, 511].each do |y|
          [0, 1, 3, 4, 15, 16, 127, 255, 510, 511].each do |x|
            4.times do |c|
              v = preview_reference(input, 3, y, x, c)
              expected = ((v + 1.0_f32) * 127.5_f32).clamp(0.0_f32, 255.0_f32).round.to_u8
              pixels[(y * 512 + x) * 4 + c].should eq(expected)
            end
          end
        end
      ensure
        FileUtils.rm_rf(dir)
      end
    end

    it "rejects mismatched and truncated models and forces ideogram alpha" do
      dir = File.tempname("preview")
      Dir.mkdir(dir)
      begin
        preview_fixture(dir, "ideogram")
        expect_raises(ArgumentError) { ML::QwenImage21::Studio::LatentPreviewDecoder.load(dir, "qwen") }
        decoder = ML::QwenImage21::Studio::LatentPreviewDecoder.load(dir, "ideogram")
        pixels = decoder.start(Array(Float32).new(32 * 32 * 128, 0.0_f32)).pixels
        (3...pixels.size).step(4) { |i| pixels[i].should eq(255_u8) }
        File.write(File.join(dir, "weights.f32"), "")
        expect_raises(ArgumentError) { ML::QwenImage21::Studio::LatentPreviewDecoder.load(dir, "ideogram") }
      ensure
        FileUtils.rm_rf(dir)
      end
    end
  end
{% end %}
