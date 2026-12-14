#!/usr/bin/env crystal

require "../src/ml/models/qwen_image21/native_conditioning"
require "../src/ml/models/qwen_image21/conditioning_worker_protocol"

alias NativeConditioning = ML::QwenImage21::NativeConditioning

alias TextEncoder = ML::QwenImage21::TextEncoder
alias Worker = ML::QwenImage21::ConditioningWorkerProtocol

private def validate(width : Int32, height : Int32, prompt : String) : Nil
  raise ArgumentError.new("prompt must not be empty") if prompt.empty?
  unless {width, height}.all? { |side| side > 0 && side <= NativeConditioning::MAX_IMAGE_SIDE && side % 32 == 0 }
    raise ArgumentError.new("image width and height must be positive multiples of 32 and at most #{NativeConditioning::MAX_IMAGE_SIDE} pixels")
  end
end

private def prepare(encoder : TextEncoder, output_dir : String, width : Int32, height : Int32,
                    seed : Int64, prompt : String, reference_path : String?, model_load_ms : Float64)
  target_tokens = (height // 16) * (width // 16)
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
    latents = NativeConditioning.target_noise(target_tokens * 64, seed)
    noise_source_dtype = "float32"
    noise_generator_algorithm = "native-pcg32-box-muller"
  end

  write_started = Time.instant
  manifest_path = NativeConditioning.write_bundle(
    output_dir, prompt, width, height, seed,
    prompt_input.retained_rows.size.to_i32, hidden, latents, noise_source_dtype, noise_generator_algorithm,
  )
  write_done = Time.instant
  puts "conditioning=#{manifest_path}"
  puts "timing model_load_ms=#{model_load_ms.round(3)} " \
       "tokenizer_ms=#{(tokenized_at - model_loaded).total_milliseconds.round(3)} " \
       "text_encoder_ms=#{(text_done - text_started).total_milliseconds.round(3)} " \
       "bundle_write_ms=#{(write_done - write_started).total_milliseconds.round(3)}"
end

if ARGV.size == 2 && ARGV[0] == "--studio-worker"
  model_dir = ARGV[1]
  snapshot = Worker::CheckpointSnapshot.new(
    %w[model_index.json processor/tokenizer.json text_encoder/config.json text_encoder/model.safetensors.index.json]
      .map { |path| File.join(model_dir, path) } + Dir.glob(File.join(model_dir, "text_encoder", "*.safetensors")))
  started = Time.instant
  encoder = TextEncoder.new(model_dir, retain_weight_mappings: true)
  load_ms = (Time.instant - started).total_milliseconds
  begin
    Worker.serve(snapshot) do |request|
      validate(request.width, request.height, request.prompt)
      prepare(encoder, request.output_dir, request.width, request.height, request.seed, request.prompt, nil, load_ms)
      load_ms = 0.0
    end
  ensure
    encoder.close
  end
else
  unless (6..7).includes?(ARGV.size)
    abort "usage: crystal run scripts/qwen_image21_prepare_native_conditioning.cr -- MODEL_DIR OUTPUT_DIR WIDTH HEIGHT SEED PROMPT [REFERENCE_CONDITIONING_JSON]"
  end
  model_dir, output_dir, width_arg, height_arg, seed_arg, prompt = ARGV[0, 6]
  width = NativeConditioning.parse_positive_int(width_arg, "width")
  height = NativeConditioning.parse_positive_int(height_arg, "height")
  seed = NativeConditioning.parse_seed(seed_arg)
  validate(width, height, prompt)
  started = Time.instant
  encoder = TextEncoder.new(model_dir)
  begin
    prepare(encoder, output_dir, width, height, seed, prompt, ARGV[6]?, (Time.instant - started).total_milliseconds)
  rescue error : ML::QwenImage21::ContextCapacity::Error
    STDERR.puts "#{ML::QwenImage21::ContextCapacity::ERROR_PREFIX}#{error.message}"
    exit 2
  ensure
    encoder.close
  end
end
