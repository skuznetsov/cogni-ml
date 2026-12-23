# Decode raw 512x512 clean predictions with the same frozen native VAEs as the probe.
require "../src/ml/models/ideogram46/metal/vae_decode"
require "../src/ml/models/qwen_image21/metal/vae_decode"
require "../src/ml/metal/process_lease"

alias FabricIdeogram = ML::Ideogram46::Metal::VaeDecode
alias FabricQwen = ML::QwenImage21::Metal::VaeDecode

abort "usage: qwen|ideo MODEL OUTDIR INPUT.clean..." unless ARGV.size >= 4 && ARGV[0].in?("qwen", "ideo")
kind, model, output = ARGV.shift, ARGV.shift, ARGV.shift
raise "duplicate input basenames" if ARGV.map { |path| File.basename(path) }.uniq.size != ARGV.size
Dir.mkdir_p(output)
lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal unavailable" unless ML::Metal::Device.init!
  q = FabricQwen::Decoder.new(model) if kind == "qwen"
  i = FabricIdeogram::Decoder.new(model) if kind == "ideo"
  size = kind == "qwen" ? 65536 : 131072
  ARGV.each do |path|
    raise "expected a raw 512px field" unless path.ends_with?(".clean") && File.size(path) == 4 * size
    z = Array(Float32).new(size, 0_f32)
    File.open(path, "rb") { |f| f.read_fully(Bytes.new(z.to_unsafe.as(UInt8*), size * 4)) }
    raise "non-finite latent" unless z.all?(&.finite?)
    if decoder = q
      raw = decoder.decode_rgba_f32(FabricQwen::LatentBundle.new(32, 32, z))
      pixels = FabricQwen::Pixels.rgba8(raw, 512, 512)
    else
      raw = i.not_nil!.decode_rgb_f32(z)
      pixels = FabricIdeogram::Pixels.rgb8(raw, 512, 512)
    end
    raise "non-finite decode" unless raw.all?(&.finite?)
    dest = File.join(output, File.basename(path, ".clean") + ".png")
    ML::PNG.write(dest, pixels, 512, 512, alpha: kind == "qwen")
    puts dest
    GC.collect
  end
ensure
  lease.close
end
