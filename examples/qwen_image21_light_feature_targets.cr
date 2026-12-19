# Offline teacher for the optional lighting feature predictor.
require "../src/ml/models/ideogram46/metal/vae_decode"
require "../src/ml/models/qwen_image21/metal/vae_decode"
require "../src/ml/models/qwen_image21/studio/scene_light_response"
require "../src/ml/metal/process_lease"

module LightFeatureTargets
  extend self
  alias QD = ML::QwenImage21::Metal::VaeDecode
  alias ID = ML::Ideogram46::Metal::VaeDecode

  private def bytes(values : Array(Float32))
    Bytes.new(values.to_unsafe.as(UInt8*), values.size * 4)
  end

  private def write(path, values)
    File.write(path + ".tmp", bytes(values))
    File.rename(path + ".tmp", path)
  end

  def extract(decoder, codec, head, dest, sources)
    channels = codec == "qwen" ? 64 : 128
    Dir.mkdir_p(dest)
    weights, bias = decoder.preview_parameters
    write(File.join(dest, "projection.f32"), weights)
    write(File.join(dest, "bias.f32"), bias)
    sources.each do |path|
      z = Array.new(1024 * channels, 0_f32)
      raise ArgumentError.new("expected a 32x32 HWC latent") unless File.size(path) == z.size * 4
      File.open(path, "rb") { |f| f.read_fully(bytes(z)) }
      scene = head.analyze(z)
      id = File.basename(path, ".f32")
      dir = File.join(dest, id)
      Dir.mkdir_p(dir)
      5.times do |i|
        started = Time.instant
        features, _ = decoder.preview_anchor(scene.render(scene.light * (1_f32 - 0.5_f32 * i)))
        write(File.join(dir, "#{i}.f32"), features.to_a)
        GC.collect
        puts({codec: codec, id: id, light: scene.light, step: i, ms: (Time.instant - started).total_milliseconds}.to_json)
      end
    end
  end
end

STDOUT.sync = true
abort "Usage: feature-targets CODEC HEAD_DIR VAE_DIR OUTPUT SOURCE.f32 [...]" if ARGV.size < 5
codec, model, weights, dest = ARGV.shift, ARGV.shift, ARGV.shift, ARGV.shift
abort "Unknown codec" unless {"qwen", "ideogram"}.includes?(codec)
abort "Duplicate source name" unless ARGV.map { |p| File.basename(p, ".f32") }.uniq.size == ARGV.size
head = ML::QwenImage21::Studio::SceneLightResponse.load(model, codec)
lease = ML::Metal::ProcessLease.acquire
begin
  decoder = codec == "qwen" ? LightFeatureTargets::QD::Decoder.new(weights) : LightFeatureTargets::ID::Decoder.new(weights)
  LightFeatureTargets.extract(decoder, codec, head, dest, ARGV)
ensure
  lease.close
end
