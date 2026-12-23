# Export or project the native VAE's after-SiLU, before-conv_out scene features.
require "../src/ml/models/ideogram46/metal/vae_decode"
require "../src/ml/models/qwen_image21/metal/vae_decode"
require "../src/ml/metal/process_lease"

alias PrintIdeogram = ML::Ideogram46::Metal::VaeDecode
alias PrintQwen = ML::QwenImage21::Metal::VaeDecode

abort "usage: qwen|ideo MODEL extract|project OUTDIR INPUT..." unless ARGV.size >= 5 && ARGV[0].in?("qwen", "ideo") && ARGV[2].in?("extract", "project")
kind, model, mode, output = ARGV.shift, ARGV.shift, ARGV.shift, ARGV.shift
channels = kind == "qwen" ? 144 : 128
latent_count = kind == "qwen" ? 65_536 : 131_072
feature_count = 512 * 512 * channels
extension = mode == "extract" ? ".clean" : ".f32"

# Check the whole batch before loading the model or creating any output.
bases = ARGV.map do |path|
  raise "expected #{extension} input: #{path}" unless path.ends_with?(extension)
  expected = (mode == "extract" ? latent_count : feature_count).to_i64 * sizeof(Float32)
  raise "incorrect input size: #{path}" unless File.file?(path) && File.size(path) == expected
  base = File.basename(path, extension)
  raise "empty output basename: #{path}" if base.empty?
  base
end
raise "duplicate output basenames" unless bases.uniq.size == bases.size
Dir.mkdir_p(output)
bases.each do |base|
  suffixes = mode == "extract" ? {".f32", ".png"} : {".png"}
  suffixes.each do |suffix|
    dest = File.join(output, base + suffix)
    raise "output already exists: #{dest}" if File.exists?(dest) || File.symlink?(dest)
  end
end

def read_f32(path : String, count : Int32) : Array(Float32)
  values = Array(Float32).new(count, 0_f32)
  File.open(path, "rb") { |f| f.read_fully(Bytes.new(values.to_unsafe.as(UInt8*), count * sizeof(Float32))) }
  raise "non-finite input: #{path}" unless values.all?(&.finite?)
  values
end

def write_features(path : String, features : ML::Tensor) : Nil
  # Read without changing the GPU tensor used for the baseline projection.
  values = features.buffer.not_nil!.read(features.numel)
  raise "non-finite scene activation" unless values.all?(&.finite?)
  File.open(path, "wb") { |f| f.write(Bytes.new(values.to_unsafe.as(UInt8*), values.size * sizeof(Float32))) }
end

lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal unavailable" unless ML::Metal::Device.init!
  q = PrintQwen::Decoder.new(model) if kind == "qwen"
  i = PrintIdeogram::Decoder.new(model) if kind == "ideo"
  ARGV.each_with_index do |path, index|
    base = File.join(output, bases[index])
    values = read_f32(path, mode == "extract" ? latent_count : feature_count)
    features = if mode == "extract"
                 if decoder = q
                   decoder.scene_activations(values, 32)
                 else
                   i.not_nil!.scene_activations(values, 32)
                 end
               else
                 ML::Tensor.from_array(values, ML::Shape.new(1, 512, 512, channels)).to_gpu
               end
    write_features(base + ".f32", features) if mode == "extract"
    raw = if decoder = q
            decoder.project_scene_activations(features)
          else
            i.not_nil!.project_scene_activations(features)
          end
    raise "non-finite projection" unless raw.all?(&.finite?)
    pixels = kind == "qwen" ? PrintQwen::Pixels.rgba8(raw, 512, 512) : PrintIdeogram::Pixels.rgb8(raw, 512, 512)
    ML::PNG.write(base + ".png", pixels, 512, 512, alpha: kind == "qwen")
    puts base + ".png"
    GC.collect
  end
ensure
  lease.close
end
