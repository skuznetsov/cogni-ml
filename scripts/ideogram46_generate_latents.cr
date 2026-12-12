#!/usr/bin/env crystal

require "../src/ml/models/ideogram46/metal/denoiser"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  usage = "usage: ideogram46-generate-latents MODEL INPUT.safetensors OUTPUT_DIR WIDTH HEIGHT [--tiled-attention]"
  tiled_attention = ARGV[5]? == "--tiled-attention"
  abort usage unless ARGV.size == 5 || (ARGV.size == 6 && tiled_attention)
  model_path, input, output, width_arg, height_arg = ARGV
  width = width_arg.to_i? || abort "invalid image width"
  height = height_arg.to_i? || abort "invalid image height"
  Dir.mkdir(output)
  started = Time.instant
  lease = ML::Metal::ProcessLease.acquire
  begin
    denoiser = ML::Ideogram46::Metal::Denoiser.load(model_path)
    puts "load_seconds=#{(Time.instant - started).total_seconds}"
    begin
      started = Time.instant
      latents = denoiser.generate(input, width, height, tiled_attention: tiled_attention) do |step, seconds|
        puts "step=#{step + 1} seconds=#{seconds}"
      end
      puts "denoise_seconds=#{(Time.instant - started).total_seconds}"
      path = File.join(output, "latent.f32")
      File.open(path, "w") do |file|
        file.write(Bytes.new(latents.to_unsafe.as(UInt8*), latents.size * sizeof(Float32)))
      end
      puts "latent=#{path}"
    ensure
      denoiser.release
    end
  ensure
    lease.close
  end
{% else %}
  abort "The Ideogram native denoiser requires Apple Silicon Metal"
{% end %}
