require "../src/ml/core/png_decode"
require "../src/ml/models/ideogram46/metal/vae_encode"
require "../src/ml/models/qwen_image21/metal/vae_encode"
require "../src/ml/metal/process_lease"
alias ID = ML::Ideogram46::Metal::VaeDecode
alias QD = ML::QwenImage21::Metal::VaeDecode
alias QE = ML::QwenImage21::Metal::VaeEncode

STDOUT.sync = true
# Usage: encode|decode qwen|ideogram MODEL_DIR SIDE OUTPUT_DIR INPUT...
mode, model, weights, side, output_dir = ARGV.shift, ARGV.shift, ARGV.shift, ARGV.shift.to_i, ARGV.shift
raise "unsupported size" unless side.in?({192, 512})
grid = side // 16
raise "invalid mode" unless mode.in?("encode", "decode")
raise "invalid model" unless model.in?("qwen", "ideogram")
raise "no inputs" if ARGV.empty?
size = grid * grid * (model == "qwen" ? 64 : 128)
raise "duplicate input basenames" unless ARGV.map { |p| File.basename(p) }.uniq.size == ARGV.size
Dir.mkdir_p(output_dir)
lease = ML::Metal::ProcessLease.acquire
begin
  if mode == "encode"
    if model == "qwen"
      qe = QE::Encoder.new(weights)
    else
      ie = ID::Encoder.new(weights)
    end
  else
    if model == "qwen"
      qd = QD::Decoder.new(weights)
    else
      id = ID::Decoder.new(weights)
    end
  end
  ARGV.each do |input|
    name = File.basename(input, mode == "encode" ? ".png" : ".f32")
    start = Time.instant
    if mode == "encode"
      image = ML::PNG.read_rgba(input)
      raise "unexpected image dimensions" unless image[:width] == side && image[:height] == side
      pixels = image[:pixels].to_a
      pixels.each_index { |i| pixels[i] = 255_u8 if i % 4 == 3 }
      if e = qe
        z = e.encode_rgba8(pixels, side, side).values
      else
        z = ie.not_nil!.encode_for_decode(Bytes.new(pixels.to_unsafe, pixels.size), side, side)
      end
      raise "invalid latent" unless z.size == size && z.all?(&.finite?)
      File.open(File.join(output_dir, "#{name}.f32"), "wb") do |f|
        f.write(Bytes.new(z.to_unsafe.as(UInt8*), z.size*4))
      end
    else
      raise "invalid file size" unless File.size(input) == size * 4
      z = Array(Float32).new(size, 0_f32)
      File.open(input, "rb") { |f| f.read_fully(Bytes.new(z.to_unsafe.as(UInt8*), size*4)) }
      raise "invalid latent" unless z.all?(&.finite?)
      if d = qd
        raw = d.decode_rgba_f32(QD::LatentBundle.new(grid, grid, z))
        rgba = QD::Pixels.rgba8(raw, side, side)
      else
        raw = id.not_nil!.decode_rgb_f32(z, grid, grid)
        rgb = ID::Pixels.rgb8(raw, side, side)
        rgba = Array(UInt8).new(side*side*4) { |i| i % 4 == 3 ? 255_u8 : rgb[(i//4)*3 + i % 4] }
      end
      raise "invalid decode" unless raw.all?(&.finite?)
      ML::PNG.write(File.join(output_dir, "#{name}.png"), rgba, side, side, alpha: true)
    end
    puts "#{mode} #{model} #{name} ms=#{(Time.instant - start).total_milliseconds.round(1)}"
    GC.collect
  end
ensure
  lease.close
end
