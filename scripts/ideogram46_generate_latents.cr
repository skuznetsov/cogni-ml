#!/usr/bin/env crystal

require "../src/ml/models/ideogram46/metal/denoiser"
require "../src/ml/models/ideogram46/metal/vae_decode"
require "../src/ml/models/ideogram46/denoise_checkpoint"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  if ARGV[0]? == "--gpu-resident-eligible"
    abort "usage: ideogram46-generate-latents --gpu-resident-eligible INPUT.safetensors WIDTH HEIGHT" unless ARGV.size == 4
    width = ARGV[2].to_i? || abort "invalid image width"
    height = ARGV[3].to_i? || abort "invalid image height"
    exit(ML::Ideogram46::Metal::Denoiser.gpu_resident_eligible?(ARGV[1], width, height) ? 0 : 3)
  end

  usage = "usage: ideogram46-generate-latents MODEL INPUT.safetensors OUTPUT_DIR WIDTH HEIGHT [--steps N] [--tiled-attention] [--gpu-resident-to-vae BF16_MODEL OUTPUT.png]"
  args = ARGV.dup
  tiled_flags = args.count("--tiled-attention")
  abort usage if tiled_flags > 1
  tiled_attention = tiled_flags == 1
  args.delete("--tiled-attention") if tiled_attention

  vae_model = nil.as(String?)
  image_path = nil.as(String?)
  if index = args.index("--gpu-resident-to-vae")
    abort usage unless index + 3 == args.size
    vae_model = args[index + 1]
    image_path = args[index + 2]
    3.times { args.delete_at(index) }
  end
  default_steps = ML::Ideogram46::FlowMatch::DEFAULT_NUM_STEPS
  num_steps = default_steps
  if args.size == 7 && args[5] == "--steps"
    num_steps = args.pop.to_i? || abort "invalid denoise step count"
    args.pop
    abort "denoise step count must be positive" unless num_steps > 0
  end
  abort usage unless args.size == 5
  model_path, input, output, width_arg, height_arg = args
  width = width_arg.to_i? || abort "invalid image width"
  height = height_arg.to_i? || abort "invalid image height"

  if vae_model
    abort "GPU-resident Ideogram handoff requires COGNI_IMAGE_GPU_RESIDENT_LATENTS=1" unless ENV["COGNI_IMAGE_GPU_RESIDENT_LATENTS"]? == "1"
    abort "GPU-resident Ideogram handoff requires a PNG output path" unless image_path.not_nil!.ends_with?(".png")
  end

  stop_raw = ENV["COGNI_IMAGE_DENOISE_STOP_AFTER"]?
  resume_from = ENV["COGNI_IMAGE_DENOISE_RESUME_FROM"]?
  if num_steps != default_steps && (stop_raw || resume_from || vae_model)
    abort "A custom denoise step count requires a full run with latent output"
  end
  abort "GPU-resident Ideogram handoff does not support preview or resume" if vae_model && (stop_raw || resume_from)
  if stop_raw && resume_from
    abort "COGNI_IMAGE_DENOISE_STOP_AFTER and COGNI_IMAGE_DENOISE_RESUME_FROM are mutually exclusive"
  end
  stop_after = if stop_raw
                 unless stop_raw == "6"
                   abort "COGNI_IMAGE_DENOISE_STOP_AFTER currently supports only 6"
                 end
                 6
               else
                 num_steps
               end

  conditioning_sha256 = nil.as(String?)
  schedule_sha256 = nil.as(String?)
  resume_checkpoint = nil.as(ML::Ideogram46::DenoiseCheckpoint?)
  if stop_raw || resume_from
    conditioning_sha256 = ML::Ideogram46::DenoiseCheckpoint.conditioning_sha256(input)
    schedule_sha256 = ML::Ideogram46::DenoiseCheckpoint.schedule_sha256(width, height)
  end
  if directory = resume_from
    resume_checkpoint = ML::Ideogram46::DenoiseCheckpoint.load(
      directory, width, height, conditioning_sha256.not_nil!, schedule_sha256.not_nil!
    )
  end

  if resume_from
    if info = File.info?(output, false)
      unless info.directory? && !info.symlink? && File.realpath(output) == File.realpath(resume_from)
        abort "Resume may reuse only its checkpoint directory as the latent output"
      end
    else
      Dir.mkdir(output, 0o700)
    end
  elsif stop_raw
    Dir.mkdir(output, 0o700)
  else
    Dir.mkdir(output)
  end

  if checkpoint = resume_checkpoint
    puts "denoise_resume_completed_steps=#{checkpoint.next_step}"
  end
  puts "steps=#{num_steps}"
  started = Time.instant
  lease = ML::Metal::ProcessLease.acquire
  denoiser = nil.as(ML::Ideogram46::Metal::Denoiser?)
  resident = nil.as(ML::Ideogram46::Metal::Denoiser::ResidentLatent?)
  denoiser_released = false
  begin
    denoiser_load_started = Time.instant
    denoiser = ML::Ideogram46::Metal::Denoiser.load(model_path)
    if vae_model
      puts "denoise_load_seconds=#{(Time.instant - denoiser_load_started).total_seconds}"
      denoise_started = Time.instant
      resident = denoiser.not_nil!.generate_resident(input, width, height, tiled_attention: tiled_attention) do |step, seconds|
        puts "step=#{step + 1} seconds=#{seconds}"
      end
      puts "denoise_seconds=#{(Time.instant - denoise_started).total_seconds}"

      release_started = Time.instant
      denoiser.not_nil!.release
      denoiser = nil
      denoiser_released = true
      puts "dit_release_seconds=#{(Time.instant - release_started).total_seconds}"
      GC.collect

      puts "studio_stage=decoding"
      decode_started = Time.instant
      vae_load_started = Time.instant
      decoder = ML::Ideogram46::Metal::VaeDecode::Decoder.new(vae_model.not_nil!)
      puts "vae_load_seconds=#{(Time.instant - vae_load_started).total_seconds}"

      input_seconds = nil.as(Float64?)
      vae_started = Time.instant
      rgb_f32 = decoder.decode_rgb_f32(resident.not_nil!.buffer) do |seconds|
        input_seconds = seconds
        puts "vae_input_seconds=#{seconds}"
      end
      puts "vae_decode_seconds=#{(Time.instant - vae_started).total_seconds - input_seconds.not_nil!}"
      rgb_conversion_started = Time.instant
      pixels = ML::Ideogram46::Metal::VaeDecode::Pixels.rgb8(rgb_f32)
      puts "rgb_conversion_seconds=#{(Time.instant - rgb_conversion_started).total_seconds}"
      png_started = Time.instant
      ML::Ideogram46::Metal::VaeDecode::Pixels.write_png(image_path.not_nil!, pixels)
      puts "png_write_seconds=#{(Time.instant - png_started).total_seconds}"
      puts "saved 512x512 RGB PNG to #{image_path}"
      puts "decode_seconds=#{(Time.instant - decode_started).total_seconds}"
      puts "resident_path=1"

      if ENV["COGNI_IMAGE_DUMP_GPU_LATENTS"]? == "1"
        dump_started = Time.instant
        values = resident.not_nil!.buffer.read(resident.not_nil!.elements)
        raise "Ideogram denoiser produced non-finite latents" unless values.all?(&.finite?)
        path = File.join(output, "latent.f32")
        File.open(path, "w") do |file|
          file.write(Bytes.new(values.to_unsafe.as(UInt8*), values.size * sizeof(Float32)))
        end
        puts "latent=#{path}"
        puts "latent_dump_seconds=#{(Time.instant - dump_started).total_seconds}"
      end
      resident.try(&.release)
      resident = nil
      puts "total_seconds=#{(Time.instant - started).total_seconds}"
    else
      puts "load_seconds=#{(Time.instant - started).total_seconds}"
      denoiser = denoiser.not_nil!
      begin
        started = Time.instant
        result = denoiser.generate_segment(
          input, width, height, tiled_attention: tiled_attention,
          start_step: resume_checkpoint.try(&.next_step) || 0,
          stop_after: stop_after,
          initial_latent: resume_checkpoint.try(&.values),
          num_steps: num_steps,
        ) do |step, seconds|
          puts "step=#{step + 1} seconds=#{seconds}"
        end
        puts "denoise_seconds=#{(Time.instant - started).total_seconds}"

        if stop_raw
          checkpoint_state = result.checkpoint_state ||
                             raise "Ideogram preview did not produce its exact continuation state"
          ML::Ideogram46::DenoiseCheckpoint.write(
            output, checkpoint_state, width, height,
            conditioning_sha256.not_nil!, schedule_sha256.not_nil!
          )
          puts "denoise_checkpoint_next_step=6"
        end

        path = File.join(output, "latent.f32")
        File.open(path, "w") do |file|
          latents = result.latents
          file.write(Bytes.new(latents.to_unsafe.as(UInt8*), latents.size * sizeof(Float32)))
        end
        puts "latent=#{path}"
      ensure
        denoiser.release
        denoiser_released = true
      end
    end
  ensure
    resident.try(&.release)
    denoiser.try(&.release) unless denoiser_released
    lease.close
  end
{% else %}
  abort "The Ideogram native denoiser requires Apple Silicon Metal"
{% end %}
