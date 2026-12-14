#!/usr/bin/env crystal

require "../src/ml/metal/process_lease"
require "../src/ml/models/qwen_image21/edit_mask"
require "../src/ml/models/qwen_image21/native_conditioning"
require "../src/ml/models/qwen_image21/metal/vae_encode"

alias NativeConditioning = ML::QwenImage21::NativeConditioning
alias EditTextEncoder = ML::QwenImage21::TextEncoder
alias EditVae = ML::QwenImage21::Metal::VaeEncode

unless ARGV.size >= 5
  abort "usage: qwen_image21_prepare_native_edit MODEL_DIR OUTPUT_DIR INPUT.png SEED INSTRUCTION [MASK.png [auto|X,Y,WIDTH,HEIGHT]] [--edit-reference-image DONOR_512.png [--edit-reference-image DONOR2_512.png]]"
end

model_dir = ARGV[0]
output_dir = ARGV[1]
input_path = ARGV[2]
seed_arg = ARGV[3]
prompt = ARGV[4]
optional_args = [] of String
5.upto(ARGV.size - 1) { |index| optional_args << ARGV[index] } if ARGV.size > 5
donor_paths = [] of String
remaining_args = [] of String
index = 0
while index < optional_args.size
  if optional_args[index] == "--edit-reference-image"
    if donor_paths.size >= EditTextEncoder::MAX_REFERENCE_DONORS
      abort "--edit-reference-image may be supplied at most twice"
    end
    donor_paths << (optional_args[index + 1]? || abort "--edit-reference-image requires a PNG path")
    index += 2
  else
    remaining_args << optional_args[index]
    index += 1
  end
end
unless remaining_args.size <= 2
  abort "usage: qwen_image21_prepare_native_edit MODEL_DIR OUTPUT_DIR INPUT.png SEED INSTRUCTION [MASK.png [auto|X,Y,WIDTH,HEIGHT]] [--edit-reference-image DONOR_512.png [--edit-reference-image DONOR2_512.png]]"
end
mask_path = remaining_args[0]?
context_window = remaining_args[1]?
abort "a context window requires a mask" if context_window && !mask_path
abort "instruction must not be empty" if prompt.strip.empty?
seed = NativeConditioning.parse_seed(seed_arg)

begin
  started = Time.instant
  image = ML::PNG.read_rgba(input_path, max_side: NativeConditioning::MAX_IMAGE_SIDE)
  edit_mask = if mask_path
                mask = ML::PNG.read_gray8(mask_path, max_side: NativeConditioning::MAX_IMAGE_SIDE)
                ML::QwenImage21::EditMask.new(image, mask, context_window)
              end
  pixels, width, height = (edit_mask.try(&.source_for_conditioning) || image).values
  if !width.divisible_by?(32) || !height.divisible_by?(32) || width * height < 65_536
    raise ArgumentError.new("edit input must have sides divisible by 32 and at least 65536 pixels")
  end
  donors = donor_paths.map do |path|
    donor = ML::PNG.read_rgba(path, max_side: 512)
    if donor[:width] != 512 || donor[:height] != 512
      raise ArgumentError.new("edit reference images must be prepared 512x512 PNGs")
    end
    donor
  end
  vision_slot_side = (ML::GGUF::Qwen3VLVision::PATCH_SIZE * ML::GGUF::Qwen3VLVision::MERGE_SIZE).to_i64
  vision_slot_area = vision_slot_side * vision_slot_side
  # Preserve the per-image geometry envelope for native vision/VAE.
  # Donors already have a fixed size; the encoder accounts for the actual
  # sum of image slots and text rows after tokenization.
  if width.to_i64 * height.to_i64 // vision_slot_area >= 1024
    raise ArgumentError.new("edit source exceeds the current per-image vision geometry budget")
  end
  image_loaded = Time.instant
  text_encoder = EditTextEncoder.new(model_dir)
  begin
    text = if donors.empty?
             text_encoder.encode_edit(prompt, pixels, width, height,
               progress: ENV["QWEN_IMAGE21_TEXT_PROGRESS"]? == "1",
             )
           else
             donor_inputs = donors.map { |donor| {donor[:pixels], donor[:width], donor[:height]} }
             text_encoder.encode_edit_with_donors(
               prompt, pixels, width, height, donor_inputs,
               progress: ENV["QWEN_IMAGE21_TEXT_PROGRESS"]? == "1")
           end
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
    donor_references = donors.map do |donor|
      vae.encode_rgba8(donor[:pixels].to_a, donor[:height], donor[:width])
    end
  ensure
    lease.close
  end
  vae_done = Time.instant

  latent_height = height // NativeConditioning::VAE_SCALE_FACTOR
  latent_width = width // NativeConditioning::VAE_SCALE_FACTOR
  unless reference.latent_height == latent_height && reference.latent_width == latent_width
    raise ArgumentError.new("native reference geometry differs from the input PNG")
  end
  unless donor_references.all? { |encoded| encoded.latent_height == 32 && encoded.latent_width == 32 }
    raise ArgumentError.new("native donor reference geometry differs from its 512x512 PNG")
  end
  reference_shapes = if donor_references.empty?
                       nil
                     else
                       shapes = [] of StaticArray(Int32, 3)
                       shapes << StaticArray[1, latent_height, latent_width]
                       donor_references.each do |encoded|
                         shapes << StaticArray[1, encoded.latent_height, encoded.latent_width]
                       end
                       shapes
                     end
  condition_tokens = latent_height * latent_width + donor_references.sum { |encoded| encoded.latent_height * encoded.latent_width }
  if text.encoder_img_mask.count(true) * 4 != condition_tokens
    raise ArgumentError.new("native vision placeholders do not match the ordered reference latent grids")
  end
  reference_latents = if donor_references.empty?
                        reference.values
                      else
                        values = reference.values.dup
                        donor_references.each { |encoded| values.concat(encoded.values) }
                        values
                      end
  latents = NativeConditioning.target_noise(latent_height * latent_width * NativeConditioning::LATENT_CHANNELS, seed)
  manifest = NativeConditioning.write_bundle(
    output_dir, prompt, width, height, seed, text.sequence_length, text.encoder_hidden_states,
    latents, "float32", "native-pcg32-box-muller",
    valid_mask: text.encoder_hidden_states_mask, image_mask: text.encoder_img_mask,
    reference_latents: reference_latents,
    reference_shapes: reference_shapes,
  )
  edit_mask.try(&.save(output_dir))
  if edit_mask && context_window
    puts "context_window=#{edit_mask.window}"
  end
  puts "conditioning=#{manifest}"
  puts "timing png_read_ms=#{(image_loaded - started).total_milliseconds.round(3)} " \
       "vision_text_ms=#{(text_done - image_loaded).total_milliseconds.round(3)} " \
       "vae_encode_ms=#{(vae_done - vae_loaded).total_milliseconds.round(3)} " \
       "bundle_write_ms=#{(Time.instant - vae_done).total_milliseconds.round(3)}"
rescue error : ML::QwenImage21::ContextCapacity::Error
  STDERR.puts "#{ML::QwenImage21::ContextCapacity::ERROR_PREFIX}#{error.message}"
  exit 2
rescue ex
  STDERR.puts "qwen_image21_prepare_native_edit: error: #{ex.message}"
  exit 2
end
