#!/usr/bin/env crystal

require "../src/ml/models/ideogram46/text_encoder"
require "../src/ml/models/qwen_image21/edit_mask"
require "../src/ml/models/qwen_image21/conditioning_worker_protocol"
require "../src/ml/models/ideogram46/native_reference_input"
require "../src/ml/models/ideogram46/metal/vae_encode"
require "../src/ml/metal/process_lease"

alias IdeogramVae = ML::Ideogram46::Metal::VaeDecode
alias TextEncoder = ML::Ideogram46::TextEncoder
alias EditMask = ML::QwenImage21::EditMask
alias Worker = ML::QwenImage21::ConditioningWorkerProtocol

private def noise(count : Int32, seed : UInt64) : Array(Float32)
  rng = Random::PCG32.new(seed)
  result = Array(Float32).new(count, 0_f32)
  (count // 2).times do |index|
    radius = Math.sqrt(-2.0 * Math.log(1.0 - rng.rand))
    angle = 2.0 * Math::PI * rng.rand
    result[2 * index] = (radius * Math.cos(angle)).to_f32
    result[2 * index + 1] = (radius * Math.sin(angle)).to_f32
  end
  result
end

private def write_input(path : String, text : Array(Float32), tokens : Int32, latent : Bytes, rows : Int32,
                        reference : Array(Float32)?)
  text_bytes = text.size * sizeof(Float32)
  reference_start = text_bytes + latent.size
  reference_rows = reference ? reference.size // IdeogramVae::REF_FEATURES : 0
  tensors = {
    "text" => {dtype: "F32", shape: {tokens, ML::Ideogram46::TextEncoder::CHANNELS},
               data_offsets: {0, text_bytes}},
    "latent" => {dtype: "F32", shape: {rows, 128}, data_offsets: {text_bytes, reference_start}},
  }
  if reference
    tensors["reference"] = {dtype: "F32", shape: {reference_rows, IdeogramVae::REF_FEATURES},
                            data_offsets: {reference_start, reference_start + reference.size * sizeof(Float32)}}
  end
  metadata = tensors.to_json
  padding = (8 - metadata.bytesize % 8) % 8
  File.open(path, "wb") do |file|
    file.write_bytes((metadata.bytesize + padding).to_u64, IO::ByteFormat::LittleEndian)
    file << metadata << (" " * padding)
    file.write(Bytes.new(text.to_unsafe.as(UInt8*), text_bytes))
    file.write(latent)
    if reference
      file.write(Bytes.new(reference.to_unsafe.as(UInt8*), reference.size * sizeof(Float32)))
    end
  end
end

private def validate_geometry(width : Int32, height : Int32) : Nil
  unless width > 0 && height > 0 && width % 16 == 0 && height % 16 == 0 &&
         width.to_i64 * height <= 4096_i64 * 4096
    raise ArgumentError.new("Image dimensions must be positive multiples of 16 with at most 4096² pixels")
  end
end

private def prepare(encoder : TextEncoder, model_dir : String, output_dir : String,
                    width : Int32, height : Int32, seed : UInt64, prompt : String,
                    source : String? = nil, edit : EditMask? = nil,
                    donor_pixels : Array(Bytes) = [] of Bytes)
  raise ArgumentError.new("Ideogram donor references require an edit base image") if !donor_pixels.empty? && !edit
  rows = (width // 16) * (height // 16)
  ids = encoder.tokenize(prompt, reference_edit: !edit.nil?)
  puts "tokens=#{ids.to_json}"
  started = Time.instant
  text = encoder.encode(ids, text_only_generation: edit.nil? && source.nil?)
  puts "text_seconds=#{(Time.instant - started).total_seconds}"
  puts "text_metal_down_projection count=#{encoder.streamed_down_projection_count} rows=#{ids.size}"
  puts "text_metal_attention count=#{encoder.streamed_attention_projection_count} rows=#{ids.size}"
  puts "text_metal_gqa count=#{encoder.streamed_gqa_count} rows=#{ids.size}"
  if encoder.streamed_gqa_count > 0 || encoder.streamed_gqa_fallback_rows > 0
    puts "text_metal_gqa_timing elapsed_ms=#{encoder.streamed_gqa_elapsed.total_milliseconds.round(3)} fallback_head_rows=#{encoder.streamed_gqa_fallback_rows}"
  end
  puts "text_metal_gate_up count=#{encoder.streamed_gate_up_projection_count} rows=#{ids.size}"
  reference, donor_references = if edit
                                  {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
                                    image = edit.source_for_conditioning
                                    lease = ML::Metal::ProcessLease.acquire
                                    begin
                                      raise "Apple Silicon Metal is unavailable" unless ML::Metal::Device.init!
                                      vae_encoder = IdeogramVae::Encoder.new(model_dir)
                                      base = vae_encoder.encode_reference(image[:pixels], width, height)
                                      donors = donor_pixels.map do |pixels|
                                        vae_encoder.encode_reference(pixels, IdeogramVae::OUTPUT_WIDTH, IdeogramVae::OUTPUT_HEIGHT)
                                      end
                                      {base, donors}
                                    ensure
                                      lease.close
                                    end
                                  {% else %}
                                    abort "Ideogram reference encoding requires Apple Silicon Metal"
                                  {% end %}
                                else
                                  {nil.as(Array(Float32)?), [] of Array(Float32)}
                                end
  latent = Bytes.new(rows * 128 * sizeof(Float32))
  if source
    checkpoint = ML::Video::CheckpointFile.new(source)
    begin
      info = checkpoint.tensors["latent"]
      unless info.dtype.f32? && info.shape == [rows.to_i64, 128_i64]
        abort "Unexpected reference latent shape or dtype"
      end
      checkpoint.copy_raw(info, latent)
    ensure
      checkpoint.close
    end
  else
    values = noise(rows * 128, seed)
    latent.copy_from(Bytes.new(values.to_unsafe.as(UInt8*), latent.size))
  end
  Dir.mkdir(output_dir)
  path = File.join(output_dir, "input.safetensors")
  references = ML::Ideogram46::NativeReferenceInput.pack_features(reference, donor_references)
  write_input(path, text, ids.size, latent, rows, references)
  edit.try(&.save(output_dir))
  puts "input=#{path}"
end

if ARGV.size == 2 && ARGV[0] == "--studio-worker"
  model_dir = ARGV[1]
  snapshot = Worker::CheckpointSnapshot.new(
    %w[tokenizer/tokenizer.json text_encoder/config.json text_encoder/model.safetensors]
      .map { |path| File.join(model_dir, path) })
  encoder = TextEncoder.new(model_dir, retain_weight_mappings: true)
  begin
    Worker.serve(snapshot) do |request|
      validate_geometry(request.width, request.height)
      prepare(encoder, model_dir, request.output_dir, request.width, request.height, request.seed.to_u64, request.prompt)
    end
  ensure
    encoder.close
  end
else
  editing = ARGV[6]? == "--edit" && ARGV.size >= 10
  unless editing || (6..7).includes?(ARGV.size)
    abort "usage: ideogram46-prepare-native-input BF16_MODEL OUTPUT_DIR WIDTH HEIGHT SEED PROMPT [REFERENCE_INPUT | --edit SOURCE.png MASK.png WINDOW [--edit-reference-image DONOR_1.png [--edit-reference-image DONOR_2.png]]]"
  end
  donor_paths = [] of String
  if editing
    donor_index = 10
    while donor_index < ARGV.size
      unless ARGV[donor_index]? == "--edit-reference-image" && ARGV[donor_index + 1]?
        abort "Expected --edit-reference-image followed by a local donor PNG."
      end
      donor_paths << ARGV[donor_index + 1]
      if donor_paths.size > ML::Ideogram46::NativeReferenceInput::MAX_DONOR_IMAGES
        abort "Native Ideogram accepts at most two ordered donor images."
      end
      donor_index += 2
    end
  end
  model_dir, output_dir, width_arg, height_arg, seed_arg, prompt = ARGV
  width, height = width_arg.to_i, height_arg.to_i
  validate_geometry(width, height)
  edit = if editing
           source_image = ML::PNG.read_rgba(ARGV[7])
           mask = ML::PNG.read_gray8(ARGV[8])
           window = ARGV[9]
           selection = EditMask.new(source_image, mask, window == "full" ? nil : window, auto_size: IdeogramVae::OUTPUT_WIDTH)
           selection.check_output_geometry!(width, height)
           unless width == IdeogramVae::OUTPUT_WIDTH && height == IdeogramVae::OUTPUT_HEIGHT
             abort "Native Ideogram reference editing supports a 512x512 context window"
           end
           selection
         end
  donor_pixels = donor_paths.map { |path| ML::Ideogram46::NativeReferenceInput.read_donor_png(path) }
  seed = seed_arg.to_u64
  encoder = TextEncoder.new(model_dir)
  begin
    source = ARGV[6]? unless editing
    prepare(encoder, model_dir, output_dir, width, height, seed, prompt, source, edit, donor_pixels)
  ensure
    encoder.close
  end
end
