#!/usr/bin/env crystal

require "../src/ml/models/ideogram46/metal/vae_decode"
require "../src/ml/models/qwen_image21/edit_mask"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  args = ARGV.dup
  width = ML::Ideogram46::Metal::VaeDecode::OUTPUT_WIDTH
  height = ML::Ideogram46::Metal::VaeDecode::OUTPUT_HEIGHT
  if index = args.index("--size")
    abort "usage: --size WIDTH HEIGHT" unless index + 2 < args.size
    width = args[index + 1].to_i? || abort "invalid image width"
    height = args[index + 2].to_i? || abort "invalid image height"
    3.times { args.delete_at(index) }
  end
  grid_height, grid_width = ML::Ideogram46::Metal::VaeDecode::Geometry.grid_for_size(width, height)
  masked = args.size == 5 && args[3] == "--edit-mask"
  unless masked || (args.size.in?(3..4) && args[3]? != "--edit-mask")
    abort "usage: ideogram46-decode-latent MODEL_DIR INPUT.f32 OUTPUT.png|OUTPUT.ppm [OUTPUT.rgb.f32 | --edit-mask CONDITIONING_DIR] [--size WIDTH HEIGHT]"
  end
  model_dir, input_path, output_path = args[0..2]
  rgb_f32_path = args[3]? unless masked
  edit = ML::QwenImage21::EditMask.load(args[4]) if masked
  if edit
    abort "Masked Ideogram output requires a PNG path" unless output_path.ends_with?(".png")
    edit.check_output_geometry!(width, height)
  end
  expected_elements = grid_height * grid_width * ML::Ideogram46::Metal::VaeDecode::LATENT_FEATURES
  expected_bytes = expected_elements * sizeof(Float32)
  actual_bytes = File.size(input_path)
  unless actual_bytes == expected_bytes
    abort "expected a #{expected_bytes}-byte little-endian [#{grid_height * grid_width},128] FP32 latent, got #{actual_bytes} bytes"
  end

  bytes = Bytes.new(expected_bytes)
  File.open(input_path, "rb") { |file| file.read_fully(bytes) }
  latent = Array(Float32).new(expected_elements) do |index|
    IO::ByteFormat::LittleEndian.decode(Float32, bytes[index * 4, 4])
  end

  started = Time.instant
  lease = ML::Metal::ProcessLease.acquire
  begin
    load_started = Time.instant
    decoder = ML::Ideogram46::Metal::VaeDecode::Decoder.new(model_dir)
    puts "vae_load_seconds=#{(Time.instant - load_started).total_seconds}"
    decode_started = Time.instant
    reclaim = ML::Ideogram46::Metal::VaeDecode.reclaim_scratch?(masked, ML::Metal::Device.instance.name, height, width)
    rgb_f32 = decoder.decode_rgb_f32(latent, grid_height, grid_width, reclaim_scratch: reclaim)
    puts "vae_decode_seconds=#{(Time.instant - decode_started).total_seconds}"
    if reclaim || ENV["COGNI_IMAGE_VAE_RECLAIM"]?
      puts "ideogram_vae_reclaim=#{reclaim ? 1 : 0} ideogram_buffer_peak_bytes=#{ML::MetalBuffer.stats[:peak_bytes]}"
    end
  ensure
    lease.close
  end
  conversion_started = Time.instant
  pixels = ML::Ideogram46::Metal::VaeDecode::Pixels.rgb8(rgb_f32, height, width)
  puts "rgb_conversion_seconds=#{(Time.instant - conversion_started).total_seconds}"
  write_started = Time.instant
  if edit
    rgba = Array(UInt8).new(pixels.size // 3 * 4) do |index|
      pixel, channel = index.divmod(4)
      channel == 3 ? 255_u8 : pixels[pixel * 3 + channel]
    end
    ML::PNG.write(output_path, edit.compose(rgba), edit.width, edit.height, alpha: true)
    puts "saved #{edit.width}x#{edit.height} RGBA PNG to #{output_path}"
  elsif output_path.ends_with?(".ppm")
    ML::Ideogram46::Metal::VaeDecode::Pixels.write_ppm(output_path, pixels, height, width)
    puts "saved #{width}x#{height} RGB PPM to #{output_path}"
  elsif output_path.ends_with?(".png")
    ML::Ideogram46::Metal::VaeDecode::Pixels.write_png(output_path, pixels, height, width)
    puts "saved #{width}x#{height} RGB PNG to #{output_path}"
  else
    abort "output path must end with .png or .ppm"
  end
  puts "image_write_seconds=#{(Time.instant - write_started).total_seconds}"
  ML::Ideogram46::Metal::VaeDecode::Pixels.write_rgb_f32(rgb_f32_path, rgb_f32, height, width) if rgb_f32_path
  puts "saved #{width}x#{height} RGB F32 to #{rgb_f32_path}" if rgb_f32_path
  puts "decode_seconds=#{(Time.instant - started).total_seconds}"
{% else %}
  abort "The Ideogram native VAE decoder requires Apple Silicon Metal"
{% end %}
