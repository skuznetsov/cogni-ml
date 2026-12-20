# Replay exported scene latents without Studio, a bank or any source images.
require "../src/ml/models/qwen_image21/studio/scene_cutout_decoder"
alias Layers = ML::QwenImage21::Studio::SceneCutout
alias Renderer = ML::QwenImage21::Studio::SceneCutoutDecoder
abort "usage: replay CODEC MODEL_DIR OUTPUT_DIR INPUT.slm [...]" if ARGV.size < 4
model, weights, dest = ARGV.shift, ARGV.shift, ARGV.shift
abort "duplicate output name" unless ARGV.map { |p| File.basename(p, ".slm") }.uniq.size == ARGV.size
Dir.mkdir_p(dest)
lease = ML::Metal::ProcessLease.acquire
begin
  decoder = Renderer.new(model, weights)
  ARGV.each do |file|
    channels = model == "qwen" ? 64 : 128
    abort "invalid SLM file size" unless File.size(file).in?({Layers::Packet.size(channels), Layers::Packet.size(channels, true)})
    pixels = decoder.render(File.read(file).to_slice)
    ML::PNG.write(File.join(dest, File.basename(file, ".slm") + ".png"), pixels, 512, 512, alpha: true)
  end
ensure
  lease.close
end
