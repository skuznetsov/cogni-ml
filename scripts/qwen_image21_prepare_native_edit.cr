#!/usr/bin/env crystal

require "../src/ml/metal/process_lease"
require "../src/ml/models/qwen_image21/edit_mask"
require "../src/ml/models/qwen_image21/native_conditioning"
require "../src/ml/models/qwen_image21/metal/vae_encode"

alias NativeConditioning = ML::QwenImage21::NativeConditioning
alias EditTextEncoder = ML::QwenImage21::TextEncoder
alias EditVae = ML::QwenImage21::Metal::VaeEncode

unless ARGV.size.in?(5..7)
  abort "usage: qwen_image21_prepare_native_edit MODEL_DIR OUTPUT_DIR INPUT.png SEED INSTRUCTION [MASK.png [auto|X,Y,WIDTH,HEIGHT]]"
end

model_dir, output_dir, input_path, seed_arg, prompt = ARGV
mask_path = ARGV[5]?
abort "instruction must not be empty" if prompt.strip.empty?
seed = NativeConditioning.parse_seed(seed_arg)

begin
  started = Time.instant
  image = ML::PNG.read_rgba(input_path, max_side: NativeConditioning::MAX_IMAGE_SIDE)
  edit_mask = if mask_path
                mask = ML::PNG.read_gray8(mask_path, max_side: NativeConditioning::MAX_IMAGE_SIDE)
                ML::QwenImage21::EditMask.new(image, mask, ARGV[6]?)
              end
  pixels, width, height = (edit_mask.try(&.source_for_conditioning) || image).values
  if !width.divisible_by?(32) || !height.divisible_by?(32) || width * height < 65_536
    raise ArgumentError.new("edit input must have sides divisible by 32 and at least 65536 pixels")
  end
  if width * height // (32 * 32) >= ML::GGUF::QwenImage21ConditioningBundle::MAX_ENCODER_ROWS
    raise ArgumentError.new("edit input exceeds the conditioning sequence capacity")
  end
  image_loaded = Time.instant
  text_encoder = EditTextEncoder.new(model_dir)
  begin
    text = text_encoder.encode_edit(prompt, pixels, width, height, progress: ENV["QWEN_IMAGE21_TEXT_PROGRESS"]? == "1")
  ensure
    text_encoder.close
  end
  text_done = Time.instant
  GC.collect

  lease = ML::Metal::ProcessLease.acquire
  begin
    raise "Apple Silicon Metal is unavailable" unless ML::Metal::Device.init!
    vae = EditVae::Encoder.new(model_dir)
    vae_loaded = Time.instant
    reference = vae.encode_rgba8(pixels.to_a, height, width)
  ensure
    lease.close
  end
  vae_done = Time.instant

  latent_height = height // NativeConditioning::VAE_SCALE_FACTOR
  latent_width = width // NativeConditioning::VAE_SCALE_FACTOR
  unless reference.latent_height == latent_height && reference.latent_width == latent_width
    raise ArgumentError.new("native reference geometry differs from the input PNG")
  end
  if text.encoder_img_mask.count(true) * 4 != latent_height * latent_width
    raise ArgumentError.new("native vision placeholders do not match the reference latent grid")
  end
  latents = NativeConditioning.target_noise(latent_height * latent_width * NativeConditioning::LATENT_CHANNELS, seed)
  manifest = NativeConditioning.write_bundle(
    output_dir, prompt, width, height, seed, text.sequence_length, text.encoder_hidden_states,
    latents, "float32", "native-pcg32-box-muller",
    valid_mask: text.encoder_hidden_states_mask, image_mask: text.encoder_img_mask,
    reference_latents: reference.values,
  )
  edit_mask.try(&.save(output_dir))
  if edit_mask && ARGV[6]?
    puts "context_window=#{edit_mask.window}"
  end
  puts "conditioning=#{manifest}"
  puts "timing png_read_ms=#{(image_loaded - started).total_milliseconds.round(3)} " \
       "vision_text_ms=#{(text_done - image_loaded).total_milliseconds.round(3)} " \
       "vae_encode_ms=#{(vae_done - vae_loaded).total_milliseconds.round(3)} " \
       "bundle_write_ms=#{(Time.instant - vae_done).total_milliseconds.round(3)}"
rescue ex
  STDERR.puts "qwen_image21_prepare_native_edit: error: #{ex.message}"
  exit 2
end
