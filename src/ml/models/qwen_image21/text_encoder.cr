require "digest/sha256"
require "json"
require "../qwen35/tokenizer"
require "../qwen3vl/block"
require "../qwen3vl/weights"
require "../qwen3vl/metal_streamed_projections"
require "../qwen3vl/vision"

module ML::QwenImage21
  # The text-only Qwen-Image 2.1 path consumes all 36 Qwen3-VL decoder blocks
  # and keeps the final block output before the model's final RMSNorm.
  class TextEncoder
    HIDDEN_SIZE = ML::GGUF::Qwen3VLTextWeights::HIDDEN_SIZE
    MAX_TOKENS  = 1024

    MODEL_REPO         = "Qwen/Qwen-Image-2.1"
    MODEL_REVISION     = ML::GGUF::Qwen3VLTextWeights::EXPECTED_MODEL_REVISION
    TEXT_ENCODER_CLASS = "Qwen3VLForConditionalGeneration"
    PIPELINE_CLASS     = "QwenImage21Pipeline"
    PROCESSOR_CLASS    = "Qwen3VLProcessor"

    SYSTEM_PROMPT         = "Comprehend and analyze the provided prompt."
    IMAGE_TOKEN_ID        = 151655
    VISION_START_TOKEN_ID = 151652
    VISION_END_TOKEN_ID   = 151653

    TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    DIFFUSERS_COMMIT = "8b3c707ebd3ec4881f4190cf42931da07eaf3b65"

    private PRETOKENIZER = /(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/

    struct PromptInput
      getter prompt : String
      getter raw_template_text : String
      getter raw_token_ids : Array(Int32)
      getter drop_idx : Int32
      getter retained_rows : Array(Int32)
      getter retained_token_ids : Array(Int32)

      def initialize(@prompt, @raw_template_text, @raw_token_ids, @drop_idx,
                     @retained_rows, @retained_token_ids)
      end
    end

    struct EditConditioning
      getter encoder_hidden_states : Array(Float32)
      getter encoder_hidden_states_mask : Array(Bool)
      getter encoder_img_mask : Array(Bool)
      getter sequence_length : Int32

      def initialize(@encoder_hidden_states, @encoder_hidden_states_mask,
                     @encoder_img_mask, @sequence_length)
      end
    end

    getter model_dir : String
    getter tokenizer : ML::GGUF::Qwen35Tokenizer

    @weights : ML::GGUF::Qwen3VLTextWeights
    @closed : Bool

    def initialize(model_dir : String, *, @retain_weight_mappings : Bool = false)
      @model_dir = File.realpath(model_dir)
      raise ArgumentError.new("Qwen-Image 2.1 model path is not a directory") unless Dir.exists?(@model_dir)
      validate_model_index!
      @tokenizer = load_tokenizer(File.join(@model_dir, "processor", "tokenizer.json"))
      @weights = ML::GGUF::Qwen3VLTextWeights.from_directory(File.join(@model_dir, "text_encoder"))
      @closed = false
    end

    # Match QwenImage21Pipeline._get_qwen_prompt_embeds exactly for a single
    # text-only prompt: its raw T2I template, processor NFC normalization,
    # non-truncating tokenization, and drop count derived from the system row.
    def self.prepare_prompt(prompt : String, tokenizer : ML::GGUF::Qwen35Tokenizer) : PromptInput
      raise ArgumentError.new("prompt must not be empty") if prompt.empty?
      system_text = "<|im_start|>system\n#{SYSTEM_PROMPT}<|im_end|>\n"
      raw_template = "#{system_text}<|im_start|>user\n#{prompt}<|im_end|>\n<|im_start|>assistant\n"
      normalized_template = raw_template.unicode_normalize(:nfc)
      raw_ids = tokenizer.encode_native_only(normalized_template)
      system_ids = tokenizer.encode_native_only(system_text.unicode_normalize(:nfc))
      drop_idx = system_ids.size.to_i32
      unless drop_idx > 0 && raw_ids.size > drop_idx && raw_ids[0, drop_idx] == system_ids
        raise ArgumentError.new("Qwen-Image 2.1 tokenization no longer begins with the expected system-message prefix")
      end
      retained_count = raw_ids.size - drop_idx
      raise ArgumentError.new("retained Qwen-Image 2.1 prompt exceeds #{MAX_TOKENS} tokens") if retained_count > MAX_TOKENS

      retained_rows = Array(Int32).new(retained_count) { |index| (drop_idx + index).to_i32 }
      retained_ids = raw_ids[drop_idx, retained_count]
      if retained_ids.includes?(IMAGE_TOKEN_ID)
        raise ArgumentError.new("text-to-image prompt contains the reserved <|image_pad|> token")
      end
      PromptInput.new(prompt, raw_template, raw_ids, drop_idx, retained_rows, retained_ids)
    end

    # Return the retained pre-final-RMSNorm decoder output as Float32 values
    # whose bits are exactly the BF16 values produced at each module boundary.
    def encode(input : PromptInput, *, progress : Bool = false) : Array(Float32)
      raise ArgumentError.new("Qwen-Image 2.1 text encoder is closed") if @closed
      token_count = input.raw_token_ids.size.to_i32
      attention_mask = Array(Bool).new(token_count, true)
      hidden = @weights.embedding_rows_f32(input.raw_token_ids)
      config = text_block_config
      metal_projections = ML::GGUF::Qwen3VLTextMetalProjections.for_rows(token_count, retain_weight_mappings: @retain_weight_mappings)

      begin
        0.upto(ML::GGUF::Qwen3VLTextWeights::NUM_LAYERS - 1) do |layer|
          layer_started = Time.instant
          hidden = forward_layer(hidden, attention_mask, layer.to_i32, config, metal_projections)
          if progress
            elapsed_ms = (Time.instant - layer_started).total_milliseconds.round(3)
            down_route = metal_projections.try(&.down_enabled?) ? "metal" : "cpu"
            gate_up_route = metal_projections.try(&.gate_up_enabled?) ? "metal" : "cpu"
            attention_route = metal_projections.try(&.attention_enabled?) ? "metal" : "cpu"
            puts "text_layer index=#{layer} elapsed_ms=#{elapsed_ms} tokens=#{token_count} down_projection=#{down_route} gate_up_projection=#{gate_up_route} attention_projection=#{attention_route}"
          end
        end
        if progress && (session = metal_projections)
          puts "text_metal_down_projection count=#{session.down_projection_count} rows=#{token_count}" if session.down_enabled?
          puts "text_metal_gate_up count=#{session.gate_up_projection_count} rows=#{token_count}" if session.gate_up_enabled?
          puts "text_metal_attention count=#{session.attention_projection_count} rows=#{token_count}" if session.attention_enabled?
          if session.gqa_enabled?
            puts "text_metal_gqa count=#{session.gqa_count} rows=#{token_count}"
            puts "text_metal_gqa_timing elapsed_ms=#{session.gqa_elapsed.total_milliseconds.round(3)} fallback_head_rows=#{session.gqa_fallback_rows}"
          end
        end

        retained = Array(Float32).new(input.retained_rows.size * HIDDEN_SIZE)
        input.retained_rows.each do |row|
          offset = row * HIDDEN_SIZE
          HIDDEN_SIZE.times { |column| retained << hidden[offset + column] }
        end
        raise "Qwen-Image 2.1 text encoder produced non-finite features" unless retained.all?(&.finite?)
        retained
      ensure
        metal_projections.try(&.close)
      end
    end

    # Encode one processor-identity RGBA image and an edit prompt through the
    # pinned Qwen3-VL vision and text stacks. Insert merged visual features
    # before the text stack, then return its retained pre-final-RMSNorm rows.
    def encode_edit(prompt : String, rgba : Bytes, width : Int32, height : Int32,
                    *, progress : Bool = false) : EditConditioning
      raise ArgumentError.new("Qwen-Image 2.1 text encoder is closed") if @closed
      pixels = ML::GGUF::Qwen3VLVision.prepare_rgba(rgba, width, height)
      image_slots = pixels.grid_height * pixels.grid_width // 4
      raise ArgumentError.new("edit image must produce at least one image slot") unless image_slots > 0

      effective_prompt = prompt.empty? ? " " : prompt
      system_text = "<|im_start|>system\n#{SYSTEM_PROMPT}<|im_end|>\n"
      image_placeholders = String.build(image_slots * "<|image_pad|>".bytesize) do |io|
        image_slots.times { io << "<|image_pad|>" }
      end
      raw_template = "#{system_text}<|im_start|>user\n<image1><|vision_start|>#{image_placeholders}<|vision_end|>#{effective_prompt}<|im_end|>\n<|im_start|>assistant\n"
      normalized_template = raw_template.unicode_normalize(:nfc)
      raw_token_ids = @tokenizer.encode_native_only(normalized_template)
      system_ids = @tokenizer.encode_native_only(system_text.unicode_normalize(:nfc))
      drop_idx = system_ids.size
      unless drop_idx > 0 && raw_token_ids.size > drop_idx && raw_token_ids[0, drop_idx] == system_ids
        raise ArgumentError.new("Qwen-Image 2.1 edit template does not begin with the pinned system prefix")
      end
      unless raw_token_ids.count(IMAGE_TOKEN_ID) == image_slots
        raise ArgumentError.new("Qwen-Image 2.1 edit template image-pad count differs from processor grid")
      end
      retained_count = raw_token_ids.size - drop_idx
      if retained_count > MAX_TOKENS
        raise ArgumentError.new("retained Qwen-Image 2.1 edit prompt exceeds #{MAX_TOKENS} tokens")
      end
      first_image = raw_token_ids.index(IMAGE_TOKEN_ID) || raise ArgumentError.new("edit template has no image pad")
      unless first_image == 22 && first_image > 0 &&
             raw_token_ids[first_image - 1] == VISION_START_TOKEN_ID &&
             raw_token_ids[first_image + image_slots]? == VISION_END_TOKEN_ID
        raise ArgumentError.new("Qwen-Image 2.1 edit template image markers differ from the pinned processor rows")
      end

      positions = edit_position_ids(raw_token_ids, pixels.grid_height, pixels.grid_width)
      unless positions.size == raw_token_ids.size
        raise "Qwen-Image 2.1 edit position ids do not match input rows"
      end
      image_mask_raw = raw_token_ids.map { |token_id| token_id == IMAGE_TOKEN_ID }

      # Validate and tokenize the template before loading the visual stack; a
      # malformed or overlong request must fail before the model work begins.
      vision_weights = ML::GGUF::Qwen3VLVisionWeights.new(File.join(@model_dir, "text_encoder"))
      vision_output = begin
        ML::GGUF::Qwen3VLVision.encode(pixels, vision_weights, progress: progress)
      ensure
        vision_weights.close
      end
      unless vision_output.merged_features.size == image_slots * HIDDEN_SIZE &&
             vision_output.deepstack_features.size == 3 &&
             vision_output.deepstack_features.all? { |features| features.size == image_slots * HIDDEN_SIZE }
        raise "Qwen-Image 2.1 vision features do not match processor image slots"
      end

      raw_hidden = @weights.embedding_rows_f32(raw_token_ids)
      image_slot = 0
      raw_token_ids.each_with_index do |token_id, row|
        next unless token_id == IMAGE_TOKEN_ID
        source = image_slot * HIDDEN_SIZE
        destination = row * HIDDEN_SIZE
        HIDDEN_SIZE.times do |column|
          raw_hidden[destination + column] = vision_output.merged_features[source + column]
        end
        image_slot += 1
      end
      unless image_slot == image_slots
        raise "Qwen-Image 2.1 edit template consumed #{image_slot} of #{image_slots} image slots"
      end

      attention_mask = Array(Bool).new(raw_token_ids.size, true)
      config = text_block_config
      ML::GGUF::Qwen3VLTextWeights::NUM_LAYERS.times do |layer|
        layer_started = Time.instant
        deepstack = layer < vision_output.deepstack_features.size ? vision_output.deepstack_features[layer] : nil
        raw_hidden = ML::GGUF::Qwen3VLTextBlock.forward(
          raw_hidden, attention_mask, @weights.block_weights(layer.to_i32), config,
          position_ids: positions,
          visual_token_mask: deepstack ? image_mask_raw : nil,
          deepstack_visual_embeds: deepstack,
        )
        if progress
          elapsed_ms = (Time.instant - layer_started).total_milliseconds.round(3)
          puts "text_layer index=#{layer} elapsed_ms=#{elapsed_ms} tokens=#{raw_token_ids.size} image_slots=#{image_slots}"
        end
      end

      retained = Array(Float32).new(retained_count * HIDDEN_SIZE)
      hidden_mask = Array(Bool).new(retained_count, true)
      image_mask = Array(Bool).new(retained_count) { |index| image_mask_raw[drop_idx + index] }
      drop_idx.upto(raw_token_ids.size - 1) do |row|
        offset = row * HIDDEN_SIZE
        HIDDEN_SIZE.times { |column| retained << raw_hidden[offset + column] }
      end
      raise "Qwen-Image 2.1 edit encoder produced non-finite features" unless retained.all?(&.finite?)
      EditConditioning.new(retained, hidden_mask, image_mask, retained_count.to_i32)
    end

    def close : Nil
      return if @closed
      @weights.close
      @closed = true
    end

    private def forward_layer(hidden : Array(Float32), attention_mask : Array(Bool),
                              layer : Int32,
                              config : ML::GGUF::Qwen3VLTextBlockConfig,
                              metal_projections : ML::GGUF::Qwen3VLTextMetalProjections?) : Array(Float32)
      weights = @weights.block_weights(layer,
        include_attention_projections: !metal_projections.try(&.attention_enabled?),
        include_gate_up_projection: !metal_projections.try(&.gate_up_enabled?),
        include_down_projection: !metal_projections.try(&.down_enabled?))
      attention_projections = if metal_projections && metal_projections.attention_enabled?
                                metal_projections.attention_projections(
                                  @weights.projection_source(layer, "self_attn.q_proj"),
                                  @weights.projection_source(layer, "self_attn.k_proj"),
                                  @weights.projection_source(layer, "self_attn.v_proj"),
                                  @weights.projection_source(layer, "self_attn.o_proj"))
                              end
      gate_up_projection = if metal_projections && metal_projections.gate_up_enabled?
                             metal_projections.gate_up_projection(
                               @weights.projection_source(layer, "mlp.gate_proj"),
                               @weights.projection_source(layer, "mlp.up_proj"))
                           end
      down_projection = if metal_projections && metal_projections.down_enabled?
                          metal_projections.down_projection(@weights.projection_source(layer, "mlp.down_proj"))
                        end
      ML::GGUF::Qwen3VLTextBlock.forward(
        hidden, attention_mask, weights, config,
        streamed_gqa_attention: metal_projections.try { |session| session.gqa_attention if session.gqa_enabled? },
        streamed_attention_projections: attention_projections,
        streamed_gate_up_projection: gate_up_projection,
        streamed_down_projection: down_projection,
      )
    end

    private def text_block_config : ML::GGUF::Qwen3VLTextBlockConfig
      ML::GGUF::Qwen3VLTextBlockConfig.new(
        hidden_dim: HIDDEN_SIZE,
        heads: ML::GGUF::Qwen3VLTextWeights::NUM_ATTENTION_HEADS,
        kv_heads: ML::GGUF::Qwen3VLTextWeights::NUM_KEY_VALUE_HEADS,
        head_dim: ML::GGUF::Qwen3VLTextWeights::HEAD_DIM,
        intermediate_dim: ML::GGUF::Qwen3VLTextWeights::INTERMEDIATE_SIZE,
        attention_arithmetic: ML::GGUF::Qwen3VLTextBlockConfig::AttentionArithmetic::SdpaF32,
        projection_backend: ML::GGUF::Qwen3VLTextBlockConfig::ProjectionBackend.for_bf16_checkpoint,
      )
    end

    private def edit_position_ids(token_ids : Array(Int32), grid_height : Int32,
                                  grid_width : Int32) : Array(Tuple(Int32, Int32, Int32))
      merge_size = 2
      merged_height = grid_height // merge_size
      merged_width = grid_width // merge_size
      output = Array(Tuple(Int32, Int32, Int32)).new(token_ids.size)
      current_position = 0
      index = 0
      while index < token_ids.size
        if token_ids[index] == IMAGE_TOKEN_ID
          image_index = 0
          while index < token_ids.size && token_ids[index] == IMAGE_TOKEN_ID
            row = image_index // merged_width
            column = image_index % merged_width
            output << {current_position, current_position + row, current_position + column}
            index += 1
            image_index += 1
          end
          unless image_index == merged_height * merged_width
            raise ArgumentError.new("Qwen-Image 2.1 edit image-pad run differs from processor grid")
          end
          current_position += Math.max(grid_height, grid_width) // merge_size
        else
          output << {current_position, current_position, current_position}
          current_position += 1
          index += 1
        end
      end
      output
    end

    private def validate_model_index! : Nil
      path = File.join(@model_dir, "model_index.json")
      root = JSON.parse(File.read(path))
      unless root["_class_name"]?.try(&.as_s?) == PIPELINE_CLASS
        raise ArgumentError.new("model_index.json must identify #{PIPELINE_CLASS}")
      end
      text_encoder = root["text_encoder"]?.try(&.as_a?)
      unless text_encoder && text_encoder.size == 2 &&
             text_encoder[0].as_s? == "transformers" && text_encoder[1].as_s? == TEXT_ENCODER_CLASS
        raise ArgumentError.new("model_index.json must select #{TEXT_ENCODER_CLASS}")
      end
      processor = root["processor"]?.try(&.as_a?)
      unless processor && processor.size == 2 &&
             processor[0].as_s? == "transformers" && processor[1].as_s? == PROCESSOR_CLASS
        raise ArgumentError.new("model_index.json must select #{PROCESSOR_CLASS}")
      end
    end

    private def load_tokenizer(path : String) : ML::GGUF::Qwen35Tokenizer
      bytes = File.read(path)
      unless Digest::SHA256.hexdigest(bytes) == TOKENIZER_SHA256
        raise ArgumentError.new("unsupported Qwen-Image 2.1 tokenizer.json")
      end
      root = JSON.parse(bytes)
      raise ArgumentError.new("tokenizer normalizer must be NFC") unless root["normalizer"]["type"].as_s == "NFC"
      model = root["model"]
      unless model["type"].as_s == "BPE" && model["dropout"]?.try(&.raw).nil?
        raise ArgumentError.new("unsupported Qwen-Image 2.1 tokenizer model")
      end

      vocab_hash = model["vocab"].as_h
      added = root["added_tokens"].as_a
      max_id = (vocab_hash.values.map(&.as_i) + added.map { |entry| entry["id"].as_i }).max
      vocab = Array(String).new(max_id + 1, "")
      kinds = Array(Int32).new(max_id + 1, 0)
      vocab_hash.each do |piece, id_value|
        id = id_value.as_i
        raise ArgumentError.new("Qwen-Image 2.1 tokenizer vocabulary ID is out of range") unless 0 <= id < vocab.size
        raise ArgumentError.new("duplicate Qwen-Image 2.1 tokenizer ID #{id}") unless vocab[id].empty?
        vocab[id] = piece
      end
      added.each do |entry|
        id = entry["id"].as_i
        token = entry["content"].as_s
        if entry["single_word"].as_bool || entry["lstrip"].as_bool ||
           entry["rstrip"].as_bool || entry["normalized"].as_bool
          raise ArgumentError.new("unsupported Qwen-Image 2.1 added-token flags")
        end
        raise ArgumentError.new("duplicate Qwen-Image 2.1 tokenizer ID #{id}") unless vocab[id].empty?
        vocab[id] = token
        kinds[id] = 3
      end
      raise ArgumentError.new("Qwen-Image 2.1 tokenizer vocabulary is not contiguous") if vocab.any?(&.empty?)

      token_to_id = {} of String => Int32
      vocab.each_with_index do |piece, id|
        raise ArgumentError.new("duplicate Qwen-Image 2.1 tokenizer piece #{piece.inspect}") if token_to_id.has_key?(piece)
        token_to_id[piece] = id.to_i32
      end
      merges = {} of Tuple(String, String) => Int32
      model["merges"].as_a.each_with_index do |merge, rank|
        pair = merge.as_a.map(&.as_s)
        raise ArgumentError.new("malformed Qwen-Image 2.1 BPE merge") unless pair.size == 2
        merges[{pair[0], pair[1]}] = rank.to_i32
      end
      raise ArgumentError.new("Qwen-Image 2.1 tokenizer has no BPE merges") if merges.empty?

      tokenizer = ML::GGUF::Qwen35Tokenizer.new(
        vocab, 151645, 151643, false, path,
        token_to_id: token_to_id,
        bpe_ranks: merges,
        token_types: kinds,
        pretokenizer: PRETOKENIZER,
      )
      {
        "<|im_start|>"     => 151644,
        "<|im_end|>"       => 151645,
        "<|vision_start|>" => VISION_START_TOKEN_ID,
        "<|vision_end|>"   => VISION_END_TOKEN_ID,
        "<|image_pad|>"    => IMAGE_TOKEN_ID,
      }.each do |piece, expected_id|
        unless token_to_id[piece]? == expected_id
          raise ArgumentError.new("Qwen-Image 2.1 tokenizer has an unexpected ID for #{piece}")
        end
      end
      tokenizer
    end
  end
end
