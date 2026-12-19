require "json"
require "../src/ml/core/png_decode"
require "../src/ml/models/ideogram46/metal/vae_encode"
require "../src/ml/models/qwen_image21/metal/vae_encode"
require "../src/ml/metal/process_lease"

alias ID = ML::Ideogram46::Metal::VaeDecode
alias QD = ML::QwenImage21::Metal::VaeDecode

STDOUT.sync = true
model, weights, output_dir = ARGV
raise "usage: qwen|ideogram MODEL_DIR OUT_DIR" unless ARGV.size == 3 && model.in?("qwen", "ideogram")
side = 192
grid = side // 16
size = grid * grid * (model == "qwen" ? 64 : 128)
Dir.mkdir_p(output_dir)
lease = ML::Metal::ProcessLease.acquire
begin
  if model == "qwen"
    qd = QD::Decoder.new(weights)
  else
    id = ID::Decoder.new(weights)
  end
  puts "READY"
  while line = STDIN.gets
    name = line.chomp
    raise "invalid key" unless /\A[A-Za-z0-9_]+\z/.matches?(name)
    z = Array(Float32).new(size, 0_f32)
    STDIN.read_fully(Bytes.new(z.to_unsafe.as(UInt8*), size * 4))
    raise "invalid latent" unless z.all?(&.finite?)
    start = Time.instant
    if d = qd
      raw = d.decode_rgba_f32(QD::LatentBundle.new(grid, grid, z))
      rgba = QD::Pixels.rgba8(raw, side, side)
    else
      raw = id.not_nil!.decode_rgb_f32(z, grid, grid)
      rgb = ID::Pixels.rgb8(raw, side, side)
      rgba = Array(UInt8).new(side * side * 4) { |i| i % 4 == 3 ? 255_u8 : rgb[(i // 4) * 3 + i % 4] }
    end
    raise "invalid decode" unless raw.all?(&.finite?)
    ML::PNG.write(File.join(output_dir, "#{name}.png"), rgba, side, side, alpha: true)
    elapsed = (Time.instant - start).total_milliseconds
    puts({key: name, ms: elapsed}.to_json)
    GC.collect
  end
ensure
  lease.close
end
