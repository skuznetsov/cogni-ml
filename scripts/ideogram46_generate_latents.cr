#!/usr/bin/env crystal

require "../src/ml/models/ideogram46/metal/denoiser"
require "../src/ml/models/ideogram46/denoise_checkpoint"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  usage = "usage: ideogram46-generate-latents MODEL INPUT.safetensors OUTPUT_DIR WIDTH HEIGHT [--tiled-attention]"
  tiled_attention = ARGV[5]? == "--tiled-attention"
  abort usage unless ARGV.size == 5 || (ARGV.size == 6 && tiled_attention)
  model_path, input, output, width_arg, height_arg = ARGV
  width = width_arg.to_i? || abort "invalid image width"
  height = height_arg.to_i? || abort "invalid image height"

  stop_raw = ENV["COGNI_IMAGE_DENOISE_STOP_AFTER"]?
  resume_from = ENV["COGNI_IMAGE_DENOISE_RESUME_FROM"]?
  if stop_raw && resume_from
    abort "COGNI_IMAGE_DENOISE_STOP_AFTER and COGNI_IMAGE_DENOISE_RESUME_FROM are mutually exclusive"
  end
  stop_after = if stop_raw
                 unless stop_raw == "6"
                   abort "COGNI_IMAGE_DENOISE_STOP_AFTER currently supports only 6"
                 end
                 6
               else
                 ML::Ideogram46::FlowMatch::DEFAULT_NUM_STEPS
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
  started = Time.instant
  lease = ML::Metal::ProcessLease.acquire
  begin
    denoiser = ML::Ideogram46::Metal::Denoiser.load(model_path)
    puts "load_seconds=#{(Time.instant - started).total_seconds}"
    begin
      started = Time.instant
      result = denoiser.generate_segment(
        input, width, height, tiled_attention: tiled_attention,
        start_step: resume_checkpoint.try(&.next_step) || 0,
        stop_after: stop_after,
        initial_latent: resume_checkpoint.try(&.values),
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
    end
  ensure
    lease.close
  end
{% else %}
  abort "The Ideogram native denoiser requires Apple Silicon Metal"
{% end %}
