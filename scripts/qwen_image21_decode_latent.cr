#!/usr/bin/env crystal

require "../src/ml/core/png"
require "../src/ml/metal/process_lease"
require "../src/ml/models/qwen_image21/metal/vae_decode"

alias QwenVae = ML::QwenImage21::Metal::VaeDecode

unless ARGV.size.in?(3..4)
  STDERR.puts "usage: crystal run scripts/qwen_image21_decode_latent.cr -- MODEL_DIR LATENTS.json OUTPUT.png [OUTPUT.rgba.f32]"
  exit 2
end

model_dir = ARGV[0]
manifest_path = ARGV[1]
output_path = ARGV[2]
raw_path = ARGV[3]?
png_absolute_path = File.expand_path(output_path)
raw_absolute_path = raw_path.try { |path| File.expand_path(path) }

if raw_absolute_path == png_absolute_path
  STDERR.puts "qwen_image21_decode_latent: raw float and PNG outputs must use different paths"
  exit 2
end

begin
  lease = ML::Metal::ProcessLease.acquire
  begin
    raise "Apple Silicon Metal is unavailable" unless ML::Metal::Device.init!
    bundle = QwenVae::LatentBundle.load(manifest_path)
    load_started = Time.instant
    decoder = QwenVae::Decoder.new(model_dir)
    vae_load_ms = (Time.instant - load_started).total_milliseconds

    decode_started = Time.instant
    rgba_f32 = decoder.decode_rgba_f32(bundle)
    vae_decode_ms = (Time.instant - decode_started).total_milliseconds
    output_height = bundle.latent_height * QwenVae::SPATIAL_SCALE
    output_width = bundle.latent_width * QwenVae::SPATIAL_SCALE

    if raw_path
      QwenVae::Pixels.write_rgba_f32(raw_path, rgba_f32, output_height, output_width)
    end

    png_started = Time.instant
    rgba8 = QwenVae::Pixels.rgba8(rgba_f32, output_height, output_width)
    ML::PNG.write(png_absolute_path, rgba8, output_width, output_height, alpha: true)
    png_write_ms = (Time.instant - png_started).total_milliseconds
    puts "saved #{output_width}x#{output_height} RGBA image to #{output_path}"
    puts "timing vae_load_ms=#{vae_load_ms.round(3)} vae_decode_ms=#{vae_decode_ms.round(3)} png_write_ms=#{png_write_ms.round(3)}"
  ensure
    lease.close
  end
rescue ex
  STDERR.puts "qwen_image21_decode_latent: error: #{ex.message}"
  exit 2
end
