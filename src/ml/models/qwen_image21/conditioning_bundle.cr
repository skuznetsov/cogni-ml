require "json"
require "digest/sha256"

# Versioned conditioning boundary for the Qwen-Image 2.1 Metal denoiser.
module ML::GGUF
  class QwenImage21ConditioningBundle
    PAYLOAD_FILE     = "qwen_image21_conditioning.bin"
    CONTEXT_DIM      = 4096
    LATENT_CHANNELS  =   64
    VAE_SCALE_FACTOR =   16
    MAX_IMAGE_SIDE   = 4096
    # The binary format uses Int32 offsets. Leave room for every latent and
    # both masks even when all four image shapes are at the format maximum.
    MAX_ENCODER_ROWS = (Int32::MAX - 4 * (MAX_IMAGE_SIDE // VAE_SCALE_FACTOR)**2 *
                                     LATENT_CHANNELS * sizeof(Float32)) // (CONTEXT_DIM * sizeof(Float32) + 2)

    getter prompt : String
    getter seed : Int64
    getter model_revision : String
    getter conditioning_payload_sha256 : String
    getter image_width : Int32
    getter image_height : Int32
    getter latent_width : Int32
    getter latent_height : Int32
    getter img_shapes : Array(StaticArray(Int32, 3))
    getter encoder_hidden_states : Array(Float32)
    getter encoder_hidden_states_mask : Array(Bool)
    getter encoder_img_mask : Array(Bool)
    getter initial_target_latents : Array(Float32)
    getter reference_latents : Array(Float32)

    def initialize(
      @prompt, @seed, @model_revision, @conditioning_payload_sha256, @image_width, @image_height,
      @latent_width, @latent_height, @img_shapes, @encoder_hidden_states,
      @encoder_hidden_states_mask, @encoder_img_mask, @initial_target_latents,
      @reference_latents = [] of Float32,
    )
    end

    def self.load(manifest_path : String) : self
      manifest = File.read(manifest_path)
      payload_path = File.join(File.dirname(manifest_path), PAYLOAD_FILE)
      raise ArgumentError.new("conditioning payload not found: #{payload_path}") unless File.file?(payload_path)
      parse(manifest, File.read(payload_path).to_slice)
    end

    def self.parse(manifest_json : String, payload : Bytes) : self
      manifest = JSON.parse(manifest_json)
      expect(manifest["schema"].as_s == "qwen-image21-conditioning", "unsupported conditioning schema")
      version = manifest["schema_version"].as_i
      expect(version.in?(1..4), "unsupported conditioning schema version")
      model = manifest["model"]
      expect(model["repo"].as_s == "Qwen/Qwen-Image-2.1", "wrong conditioning model")
      revision = model["revision"].as_s
      expect(!revision.empty?, "missing conditioning model revision")
      prompt = manifest["prompt"].as_s
      expect(!prompt.empty?, "empty conditioning prompt")
      seed = manifest["noise"]["seed"].as_i64

      image = manifest["image"]
      width = image["width"].as_i
      height = image["height"].as_i
      expect(width.in?(32..MAX_IMAGE_SIDE) && height.in?(32..MAX_IMAGE_SIDE), "image dimensions out of range")
      expect(width.divisible_by?(32) && height.divisible_by?(32), "image dimensions must be multiples of 32")
      expect(image["vae_scale_factor"].as_i == VAE_SCALE_FACTOR, "wrong VAE spatial factor")
      latent_width = image["latent_width"].as_i
      latent_height = image["latent_height"].as_i
      expect(latent_width == width // VAE_SCALE_FACTOR && latent_height == height // VAE_SCALE_FACTOR,
        "Qwen-Image 2.1 latent grid must be unpatched image/16")
      shape_descriptors = image["img_shapes"].as_a
      editing = version > 1
      expect(shape_descriptors.size == version, "conditioning img_shapes count mismatch")
      shapes = shape_descriptors.map do |descriptor|
        shape = descriptor.as_a.map(&.as_i)
        expect(shape.size == 3 && shape[0] == 1, "conditioning shape must describe one frame")
        max_latent_side = MAX_IMAGE_SIDE // VAE_SCALE_FACTOR
        expect(shape[1..].all? { |side| side.in?(2..max_latent_side) && side.even? },
          "conditioning latent sides must be even and within bounds")
        StaticArray[shape[0], shape[1], shape[2]]
      end
      expect(shapes.last == StaticArray[1, latent_height, latent_width], "target img_shapes mismatch")
      target_tokens = latent_width * latent_height
      reference_shapes = shapes[0, shapes.size - 1]
      reference_tokens = reference_shapes.sum { |shape| shape[1] * shape[2] }

      tensors = manifest["tensors"]
      expect(manifest["payload_file"].as_s == PAYLOAD_FILE, "conditioning payload file mismatch")
      expect(manifest["payload_nbytes"].as_i == payload.size, "conditioning payload length mismatch")
      payload_sha256 = Digest::SHA256.hexdigest(payload)
      expect(manifest["payload_sha256"].as_s == payload_sha256, "conditioning payload checksum mismatch")
      state_descriptor = tensors["encoder_hidden_states"]
      state_shape = state_descriptor["shape"].as_a.map(&.as_i)
      expect(state_shape.size == 2 && state_shape[1] == CONTEXT_DIM, "Qwen3-VL context width mismatch")
      text_tokens = state_shape[0]
      expect(text_tokens.in?(1..MAX_ENCODER_ROWS), "encoder sequence length out of range")
      offset = 0
      state_bytes = tensor_bytes(state_descriptor, "float32-le", [text_tokens, CONTEXT_DIM], offset)
      offset += state_bytes
      valid_descriptor = tensors["encoder_hidden_states_mask"]
      valid_bytes = tensor_bytes(valid_descriptor, "uint8", [text_tokens], offset)
      offset += valid_bytes
      image_descriptor = tensors["encoder_img_mask"]
      image_bytes = tensor_bytes(image_descriptor, "uint8", [text_tokens], offset)
      offset += image_bytes
      latent_descriptor = tensors["initial_target_latents"]
      latent_bytes = tensor_bytes(latent_descriptor, "float32-le", [target_tokens, LATENT_CHANNELS], offset)
      latent_offset = offset
      offset += latent_bytes
      reference_offset = offset
      if editing
        offset += tensor_bytes(tensors["reference_latents"], "float32-le", [reference_tokens, LATENT_CHANNELS], offset)
      end
      expect(payload.size == offset, "conditioning payload length mismatch")

      hidden = read_floats(payload[0, state_bytes])
      valid = read_mask(payload[state_bytes, valid_bytes])
      image_mask = read_mask(payload[state_bytes + valid_bytes, image_bytes])
      expect(valid.any?, "conditioning has no valid text tokens")
      expect(image_mask.count(true) == reference_tokens // 4, "image placeholder count does not match the reference latent grid")
      reference_slot_counts = reference_shapes.map { |shape| shape[1] * shape[2] // 4 }
      image_runs = [] of Int32
      row = 0
      while row < image_mask.size
        if image_mask[row]
          first = row
          while row < image_mask.size && image_mask[row]
            expect(valid[row], "reference image placeholders must be valid")
            row += 1
          end
          image_runs << (row - first).to_i32
        else
          row += 1
        end
      end
      expect(image_runs == reference_slot_counts, "reference image placeholders must match ordered image blocks")
      latents = read_floats(payload[latent_offset, latent_bytes])
      reference = read_floats(payload[reference_offset, offset - reference_offset])
      new(prompt, seed, revision, payload_sha256, width, height, latent_width, latent_height,
        shapes, hidden, valid, image_mask, latents, reference)
    end

    private def self.tensor_bytes(descriptor : JSON::Any, dtype : String, shape : Array(Int32), offset : Int32) : Int32
      expect(descriptor["dtype"].as_s == dtype, "conditioning tensor dtype mismatch")
      expect(descriptor["shape"].as_a.map(&.as_i) == shape, "conditioning tensor shape mismatch")
      expect(descriptor["offset_bytes"].as_i == offset, "conditioning tensor offset mismatch")
      expected_bytes = shape.product * (dtype == "float32-le" ? 4 : 1)
      expect(descriptor["nbytes"].as_i == expected_bytes, "conditioning tensor byte size mismatch")
      expected_bytes
    end

    private def self.read_floats(data : Bytes) : Array(Float32)
      Array(Float32).new(data.size // 4) do |index|
        value = IO::ByteFormat::LittleEndian.decode(Float32, data[index * 4, 4])
        expect(value.finite?, "conditioning contains a non-finite float")
        value
      end
    end

    private def self.read_mask(data : Bytes) : Array(Bool)
      Array(Bool).new(data.size) do |index|
        value = data[index]
        expect(value <= 1, "conditioning mask is not binary")
        value == 1
      end
    end

    private def self.expect(condition : Bool, message : String) : Nil
      raise ArgumentError.new(message) unless condition
    end
  end
end
