#!/usr/bin/env crystal

require "digest/sha256"
require "json"
require "random/pcg32"
require "../src/ml/models/qwen_image21/text_encoder"
require "../src/ml/gguf/qwen_image21_conditioning_bundle"

private SCHEMA         = "qwen-image21-conditioning"
private PAYLOAD_NAME   = ML::GGUF::QwenImage21ConditioningBundle::PAYLOAD_FILE
private MANIFEST_NAME  = "qwen_image21_conditioning.json"
private MAX_IMAGE_SIDE = 4096

private def parse_positive_int(text : String, label : String) : Int32
  value = text.to_i?
  abort "#{label} must be an integer" unless value && value > 0
  value.to_i32
rescue OverflowError
  abort "#{label} is out of range"
end

private def parse_seed(text : String) : Int64
  value = text.to_i64?
  abort "seed must be an integer in [0, 2^63-1]" unless value && value >= 0
  value
rescue OverflowError
  abort "seed must be an integer in [0, 2^63-1]"
end

private def target_noise(count : Int32, seed : Int64) : Array(Float32)
  # This portable route is used only when no exact reference bundle is supplied.
  random = Random::PCG32.new(seed.to_u64)
  output = Array(Float32).new(count, 0_f32)
  (count // 2).times do |index|
    radius = Math.sqrt(-2.0 * Math.log(1.0 - random.rand))
    angle = 2.0 * Math::PI * random.rand
    output[2 * index] = (radius * Math.cos(angle)).to_f32
    output[2 * index + 1] = (radius * Math.sin(angle)).to_f32
  end
  output
end

private def float_bytes(values : Array(Float32)) : Bytes
  io = IO::Memory.new(values.size * sizeof(Float32))
  values.each do |value|
    raise ArgumentError.new("conditioning tensor contains a non-finite float") unless value.finite?
    io.write_bytes(value, IO::ByteFormat::LittleEndian)
  end
  io.to_slice
end

private def build_payload(
  hidden : Array(Float32),
  retained_rows : Int32,
  initial_latents : Array(Float32),
  target_tokens : Int32,
) : Bytes
  hidden_bytes = float_bytes(hidden)
  expected_hidden_bytes = retained_rows * ML::QwenImage21::TextEncoder::HIDDEN_SIZE * 4
  raise ArgumentError.new("native text encoder output shape mismatch") unless hidden_bytes.size == expected_hidden_bytes
  raise ArgumentError.new("initial target latent shape mismatch") unless initial_latents.size == target_tokens * 64
  latent_bytes = float_bytes(initial_latents)
  payload = IO::Memory.new
  payload.write(hidden_bytes)
  retained_rows.times { payload.write_byte(1_u8) }
  retained_rows.times { payload.write_byte(0_u8) }
  payload.write(latent_bytes)
  payload.to_slice
end

private def tensor_descriptor(
  json : JSON::Builder,
  dtype : String,
  shape : Array(Int32),
  offset : Int32,
  nbytes : Int32,
) : Nil
  json.object do
    json.field "dtype", dtype
    json.field "shape", shape
    json.field "offset_bytes", offset
    json.field "nbytes", nbytes
  end
end

private def write_bundle(
  output_dir : String,
  prompt : String,
  width : Int32,
  height : Int32,
  seed : Int64,
  rows : Int32,
  hidden : Array(Float32),
  initial_latents : Array(Float32),
  noise_source_dtype : String,
  noise_generator_algorithm : String,
) : String
  output_dir = File.expand_path(output_dir)
  manifest_path = File.join(output_dir, MANIFEST_NAME)
  payload_path = File.join(output_dir, PAYLOAD_NAME)

  target_tokens = (height // 16) * (width // 16)
  payload = build_payload(hidden, rows, initial_latents, target_tokens)
  latent_height, latent_width = height // 16, width // 16
  hidden_nbytes = rows * ML::QwenImage21::TextEncoder::HIDDEN_SIZE * 4
  mask_nbytes = rows
  latents_nbytes = target_tokens * 64 * 4
  manifest = JSON.build(indent: 2) do |json|
    json.object do
      json.field "schema", SCHEMA
      json.field "schema_version", 1
      json.field "model" do
        json.object do
          json.field "repo", ML::QwenImage21::TextEncoder::MODEL_REPO
          json.field "revision", ML::QwenImage21::TextEncoder::MODEL_REVISION
          json.field "pipeline_class", ML::QwenImage21::TextEncoder::PIPELINE_CLASS
          json.field "text_encoder_class", ML::QwenImage21::TextEncoder::TEXT_ENCODER_CLASS
        end
      end
      json.field "prompt", prompt
      json.field "image" do
        json.object do
          json.field "width", width
          json.field "height", height
          json.field "vae_scale_factor", 16
          json.field "latent_height", latent_height
          json.field "latent_width", latent_width
          json.field "img_shapes", [[1, latent_height, latent_width]]
        end
      end
      json.field "noise" do
        json.object do
          json.field "seed", seed
          json.field "generator_device", "cpu"
          json.field "source_dtype", noise_source_dtype
          json.field "layout", "tokens_hwc"
          json.field "generator_algorithm", noise_generator_algorithm
        end
      end
      json.field "runtime" do
        json.object do
          json.field "device", "cpu"
          json.field "torch_version", "not_applicable"
          json.field "diffusers_version", "not_applicable"
          json.field "diffusers_commit", ML::QwenImage21::TextEncoder::DIFFUSERS_COMMIT
        end
      end
      json.field "payload_file", PAYLOAD_NAME
      json.field "payload_nbytes", payload.size
      json.field "payload_sha256", Digest::SHA256.hexdigest(payload)
      json.field "tensors" do
        json.object do
          json.field "encoder_hidden_states" do
            tensor_descriptor(json, "float32-le", [rows, ML::QwenImage21::TextEncoder::HIDDEN_SIZE], 0, hidden_nbytes)
          end
          json.field "encoder_hidden_states_mask" do
            tensor_descriptor(json, "uint8", [rows], hidden_nbytes, mask_nbytes)
          end
          json.field "encoder_img_mask" do
            tensor_descriptor(json, "uint8", [rows], hidden_nbytes + mask_nbytes, mask_nbytes)
          end
          json.field "initial_target_latents" do
            tensor_descriptor(json, "float32-le", [target_tokens, 64], hidden_nbytes + 2 * mask_nbytes, latents_nbytes)
          end
        end
      end
    end
  end

  reserved = false
  begin
    # The leaf directory is the exclusive reservation. It must be new; this
    # prevents another invocation from racing writes into a shared output dir.
    Dir.mkdir_p(File.dirname(output_dir))
    Dir.mkdir(output_dir)
    reserved = true
    File.write(payload_path, payload)
    File.write(manifest_path, manifest + "\n")
  rescue error
    if reserved
      File.delete(manifest_path) if File.file?(manifest_path)
      File.delete(payload_path) if File.file?(payload_path)
      Dir.delete(output_dir) if Dir.exists?(output_dir) && Dir.empty?(output_dir)
    end
    raise error
  end
  manifest_path
end

unless (6..7).includes?(ARGV.size)
  abort "usage: crystal run scripts/qwen_image21_prepare_native_conditioning.cr -- MODEL_DIR OUTPUT_DIR WIDTH HEIGHT SEED PROMPT [REFERENCE_CONDITIONING_JSON]"
end

model_dir, output_dir, width_arg, height_arg, seed_arg, prompt = ARGV[0, 6]
abort "prompt must not be empty" if prompt.empty?
width = parse_positive_int(width_arg, "width")
height = parse_positive_int(height_arg, "height")
seed = parse_seed(seed_arg)
unless width <= MAX_IMAGE_SIDE && height <= MAX_IMAGE_SIDE && width % 32 == 0 && height % 32 == 0
  abort "image width and height must be multiples of 32 and at most #{MAX_IMAGE_SIDE} pixels"
end
target_tokens = (height // 16) * (width // 16)
abort "target image must use complete four-token VLM slots" unless target_tokens % 4 == 0

started = Time.instant
encoder = ML::QwenImage21::TextEncoder.new(model_dir)
begin
  model_loaded = Time.instant
  prompt_input = ML::QwenImage21::TextEncoder.prepare_prompt(prompt, encoder.tokenizer)
  tokenized_at = Time.instant
  if ENV["QWEN_IMAGE21_TEXT_TRACE"]? == "1"
    puts "conditioning_prompt=#{prompt.inspect}"
    puts "raw_template_text=#{prompt_input.raw_template_text.inspect}"
    puts "raw_token_ids=#{prompt_input.raw_token_ids}"
    puts "raw_tokens=#{prompt_input.raw_token_ids.size} drop_idx=#{prompt_input.drop_idx} " \
         "retained_rows=#{prompt_input.retained_rows} retained_token_ids=#{prompt_input.retained_token_ids}"
  end

  text_started = Time.instant
  hidden = encoder.encode(prompt_input, progress: ENV["QWEN_IMAGE21_TEXT_PROGRESS"]? == "1")
  text_done = Time.instant

  reference_path = ARGV[6]?
  latents : Array(Float32)
  noise_source_dtype : String
  noise_generator_algorithm : String
  if reference_path
    reference = ML::GGUF::QwenImage21ConditioningBundle.load(reference_path)
    unless reference.seed == seed && reference.image_width == width && reference.image_height == height
      raise ArgumentError.new("reference conditioning must match seed and image dimensions")
    end
    latents = reference.initial_target_latents
    reference_manifest = JSON.parse(File.read(reference_path))
    noise_source_dtype = reference_manifest["noise"]["source_dtype"].as_s
    if algorithm = reference_manifest["noise"]["generator_algorithm"]?.try(&.as_s?)
      noise_generator_algorithm = "copied:#{algorithm}"
    else
      torch_version = reference_manifest["runtime"]["torch_version"]?.try(&.as_s?)
      noise_generator_algorithm = if torch_version && torch_version != "not_applicable"
                                    "torch-cpu-reference-copy"
                                  else
                                    "reference-bundle-copy"
                                  end
    end
  else
    latents = target_noise(target_tokens * 64, seed)
    noise_source_dtype = "float32"
    noise_generator_algorithm = "native-pcg32-box-muller"
  end

  write_started = Time.instant
  manifest_path = write_bundle(
    output_dir, prompt, width, height, seed,
    prompt_input.retained_rows.size.to_i32, hidden, latents, noise_source_dtype, noise_generator_algorithm,
  )
  write_done = Time.instant
  puts "conditioning=#{manifest_path}"
  puts "timing model_load_ms=#{(model_loaded - started).total_milliseconds.round(3)} " \
       "tokenizer_ms=#{(tokenized_at - model_loaded).total_milliseconds.round(3)} " \
       "text_encoder_ms=#{(text_done - text_started).total_milliseconds.round(3)} " \
       "bundle_write_ms=#{(write_done - write_started).total_milliseconds.round(3)}"
ensure
  encoder.close
end
