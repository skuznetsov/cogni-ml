#!/usr/bin/env crystal

require "../src/ml/models/ideogram46/metal/vae_decode"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  abort "usage: ideogram46-decode-latent MODEL_DIR INPUT.f32 OUTPUT.png|OUTPUT.ppm [OUTPUT.rgb.f32]" unless ARGV.size.in?(3..4)
  model_dir, input_path, output_path = ARGV[0..2]
  rgb_f32_path = ARGV[3]?
  expected_bytes = ML::Ideogram46::Metal::VaeDecode::LATENT_SIZE * sizeof(Float32)
  actual_bytes = File.size(input_path)
  unless actual_bytes == expected_bytes
    abort "expected a #{expected_bytes}-byte little-endian [1024,128] FP32 latent, got #{actual_bytes} bytes"
  end

  bytes = Bytes.new(expected_bytes)
  File.open(input_path, "rb") { |file| file.read_fully(bytes) }
  latent = Array(Float32).new(ML::Ideogram46::Metal::VaeDecode::LATENT_SIZE) do |index|
    IO::ByteFormat::LittleEndian.decode(Float32, bytes[index * 4, 4])
  end

  started = Time.instant
  decoder = ML::Ideogram46::Metal::VaeDecode::Decoder.new(model_dir)
  rgb_f32 = decoder.decode_rgb_f32(latent)
  pixels = ML::Ideogram46::Metal::VaeDecode::Pixels.rgb8(rgb_f32)
  if output_path.ends_with?(".ppm")
    ML::Ideogram46::Metal::VaeDecode::Pixels.write_ppm(output_path, pixels)
    puts "saved 512x512 RGB PPM to #{output_path}"
  elsif output_path.ends_with?(".png")
    ML::Ideogram46::Metal::VaeDecode::Pixels.write_png(output_path, pixels)
    puts "saved 512x512 RGB PNG to #{output_path}"
  else
    abort "output path must end with .png or .ppm"
  end
  ML::Ideogram46::Metal::VaeDecode::Pixels.write_rgb_f32(rgb_f32_path, rgb_f32) if rgb_f32_path
  puts "saved 512x512 RGB F32 to #{rgb_f32_path}" if rgb_f32_path
  puts "decode_seconds=#{(Time.instant - started).total_seconds}"
{% else %}
  abort "The Ideogram native VAE decoder requires Apple Silicon Metal"
{% end %}
