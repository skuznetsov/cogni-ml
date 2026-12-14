require "digest/sha256"
require "json"
require "random/pcg32"
require "./text_encoder"
require "./conditioning_bundle"

module ML::QwenImage21::NativeConditioning
  extend self

  private alias Bundle = ML::GGUF::QwenImage21ConditioningBundle
  private SCHEMA           = "qwen-image21-conditioning"
  private PAYLOAD_NAME     = Bundle::PAYLOAD_FILE
  private MANIFEST_NAME    = "qwen_image21_conditioning.json"
  MAX_IMAGE_SIDE   = Bundle::MAX_IMAGE_SIDE
  VAE_SCALE_FACTOR = Bundle::VAE_SCALE_FACTOR
  LATENT_CHANNELS  = Bundle::LATENT_CHANNELS

  def parse_positive_int(text : String, label : String) : Int32
    value = text.to_i?
    abort "#{label} must be an integer" unless value && value > 0
    value.to_i32
  rescue OverflowError
    abort "#{label} is out of range"
  end

  def parse_seed(text : String) : Int64
    value = text.to_i64?
    abort "seed must be an integer in [0, 2^63-1]" unless value && value >= 0
    value
  rescue OverflowError
    abort "seed must be an integer in [0, 2^63-1]"
  end

  def target_noise(count : Int32, seed : Int64) : Array(Float32)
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

  private def write_floats(io : IO, values : Array(Float32)) : Nil
    values.each do |value|
      raise ArgumentError.new("conditioning tensor contains a non-finite float") unless value.finite?
      io.write_bytes(value, IO::ByteFormat::LittleEndian)
    end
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

  def write_bundle(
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
    *,
    valid_mask : Array(Bool) = Array.new(rows, true),
    image_mask : Array(Bool) = Array.new(rows, false),
    reference_latents : Array(Float32)? = nil,
    reference_shapes : Array(StaticArray(Int32, 3))? = nil,
  ) : String
    output_dir = File.expand_path(output_dir)
    manifest_path = File.join(output_dir, MANIFEST_NAME)
    payload_path = File.join(output_dir, PAYLOAD_NAME)

    latent_height, latent_width = height // VAE_SCALE_FACTOR, width // VAE_SCALE_FACTOR
    target_shape = StaticArray[1, latent_height, latent_width]
    target_tokens = latent_height * latent_width
    latent_values = target_tokens * LATENT_CHANNELS
    reference_shape_list = if reference_latents
                             reference_shapes || [StaticArray[1, latent_height, latent_width]]
                           else
                             raise ArgumentError.new("reference shapes require reference latents") if reference_shapes
                             [] of StaticArray(Int32, 3)
                           end
    valid_reference_count = reference_latents ? reference_shape_list.size.in?(1..2) : reference_shape_list.empty?
    unless valid_reference_count && reference_shape_list.all? do |shape|
             max_latent_side = Bundle::MAX_IMAGE_SIDE // VAE_SCALE_FACTOR
             shape[0] == 1 && shape[1].in?(2..max_latent_side) && shape[2].in?(2..max_latent_side) &&
             shape[1].even? && shape[2].even?
           end
      raise ArgumentError.new("native conditioning supports at most two valid reference image shapes")
    end
    reference_tokens = reference_shape_list.sum { |shape| shape[1] * shape[2] }
    version = reference_shape_list.size == 2 ? 3 : (reference_shape_list.empty? ? 1 : 2)
    unless rows.in?(1..Bundle::MAX_ENCODER_ROWS) && hidden.size == rows * Bundle::CONTEXT_DIM &&
           valid_mask.size == rows && image_mask.size == rows
      raise ArgumentError.new("native text encoder output shape mismatch")
    end
    expected_reference_runs = reference_shape_list.map { |shape| shape[1] * shape[2] // 4 }
    actual_reference_runs = [] of Int32
    image_index = 0
    while image_index < image_mask.size
      if image_mask[image_index]
        first = image_index
        while image_index < image_mask.size && image_mask[image_index]
          image_index += 1
        end
        actual_reference_runs << (image_index - first).to_i32
      else
        image_index += 1
      end
    end
    unless actual_reference_runs == expected_reference_runs
      raise ArgumentError.new("native image mask does not match ordered reference image shapes")
    end
    unless initial_latents.size == latent_values &&
           (reference_latents.nil? || reference_latents.size == reference_tokens * LATENT_CHANNELS)
      raise ArgumentError.new("native latent shape mismatch")
    end
    hidden_nbytes = hidden.size * sizeof(Float32)
    latents_nbytes = latent_values * sizeof(Float32)
    latent_offset = hidden_nbytes + 2 * rows
    reference_offset = latent_offset + latents_nbytes
    reference_nbytes = reference_tokens * LATENT_CHANNELS * sizeof(Float32)
    output = IO::Memory.new(reference_offset + (reference_latents ? reference_nbytes : 0))
    write_floats(output, hidden)
    valid_mask.each { |valid| output.write_byte(valid ? 1_u8 : 0_u8) }
    image_mask.each { |image| output.write_byte(image ? 1_u8 : 0_u8) }
    write_floats(output, initial_latents)
    write_floats(output, reference_latents) if reference_latents
    payload = output.to_slice
    manifest = JSON.build(indent: 2) do |json|
      json.object do
        json.field "schema", SCHEMA
        json.field "schema_version", version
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
            json.field "vae_scale_factor", VAE_SCALE_FACTOR
            json.field "latent_height", latent_height
            json.field "latent_width", latent_width
            json.field "img_shapes", reference_shape_list + [target_shape]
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
            json.field "device", reference_latents ? "cpu+metal" : "cpu"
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
              tensor_descriptor(json, "float32-le", [rows, Bundle::CONTEXT_DIM], 0, hidden_nbytes)
            end
            json.field "encoder_hidden_states_mask" do
              tensor_descriptor(json, "uint8", [rows], hidden_nbytes, rows)
            end
            json.field "encoder_img_mask" do
              tensor_descriptor(json, "uint8", [rows], hidden_nbytes + rows, rows)
            end
            json.field "initial_target_latents" do
              tensor_descriptor(json, "float32-le", [target_tokens, LATENT_CHANNELS], latent_offset, latents_nbytes)
            end
            if reference_latents
              json.field "reference_latents" do
                tensor_descriptor(json, "float32-le", [reference_tokens, LATENT_CHANNELS], reference_offset, reference_nbytes)
              end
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
end
