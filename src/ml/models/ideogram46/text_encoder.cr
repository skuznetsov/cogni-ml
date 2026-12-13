require "digest/sha256"
require "json"
require "../qwen35/tokenizer"
require "../qwen3vl/block"
require "../qwen3vl/metal_streamed_projections"
require "../../video/checkpoint"

module ML::Ideogram46
  # Text-only generation uses equal RoPE axes and attends to the preceding
  # text tokens. No image token can contribute to any of these activations.
  class TextEncoder
    HIDDEN     = 4096
    TAPS       = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35}
    CHANNELS   = HIDDEN * TAPS.size
    MAX_TOKENS = 2048

    private VOCAB         = 151936
    private CONFIG_SHA    = "24db0009fc4d7801f0d1698b489a8ac3a3f38de0330088fd18444ea274e6b756"
    private TOKENIZER_SHA = "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506"
    private PRETOKENIZER  = /(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/

    private alias Checkpoint = ML::Video::CheckpointFile
    private alias Tensor = ML::Video::CheckpointTensor
    private alias Block = ML::GGUF::Qwen3VLTextBlock
    private alias BlockConfig = ML::GGUF::Qwen3VLTextBlockConfig
    private alias BlockWeights = ML::GGUF::Qwen3VLTextBlockWeights
    private alias MetalProjections = ML::GGUF::Qwen3VLTextMetalProjections
    @tokenizer : ML::GGUF::Qwen35Tokenizer
    @retained_checkpoint : Checkpoint?
    @closed = false
    getter streamed_attention_projection_count : Int32 = 0
    getter streamed_gqa_count : Int32 = 0
    getter streamed_gqa_fallback_rows : Int32 = 0
    getter streamed_gqa_elapsed : Time::Span = Time::Span.zero
    getter streamed_down_projection_count : Int32 = 0
    getter streamed_gate_up_projection_count : Int32 = 0

    def initialize(model_dir : String, *, @retain_weight_mappings : Bool = false)
      encoder_dir = File.join(model_dir, "text_encoder")
      config = File.read(File.join(encoder_dir, "config.json"))
      unless Digest::SHA256.hexdigest(config) == CONFIG_SHA
        raise ArgumentError.new("Unsupported Ideogram BF16 text encoder config")
      end
      @weights_path = File.join(encoder_dir, "model.safetensors")
      @tokenizer = load_tokenizer(File.join(model_dir, "tokenizer", "tokenizer.json"))
    end

    def tokenize(prompt : String, *, reference_edit : Bool = false) : Array(Int32)
      text = "<|im_start|>user\n#{prompt}<|im_end|>\n"
      text += "<|im_start|>assistant\n" unless reference_edit
      ids = @tokenizer.encode(text.unicode_normalize)
      unless ids.size <= MAX_TOKENS
        raise ArgumentError.new("Ideogram text prompt exceeds #{MAX_TOKENS} tokens")
      end
      ids
    end

    # Compact causal computation with the native Qwen3-VL BF16 arithmetic.
    # Output is [token, hidden channel, tap] flattened to [token, 53248].
    def encode(tokens : Array(Int32), *, text_only_generation : Bool = false) : Array(Float32)
      unless 0 < tokens.size <= MAX_TOKENS && tokens.all? { |id| 0 <= id < VOCAB }
        raise ArgumentError.new("Invalid Ideogram text token IDs")
      end
      {% unless flag?(:darwin) %}
        raise "Ideogram native text encoding requires Apple Accelerate"
      {% end %}
      raise ArgumentError.new("Ideogram text encoder is closed") if @closed
      snapshot = File.info(@weights_path)
      checkpoint = if @retain_weight_mappings && text_only_generation
                     @retained_checkpoint ||= Checkpoint.new(@weights_path, expected_info: snapshot)
                   else
                     Checkpoint.new(@weights_path, expected_info: snapshot)
                   end
      @streamed_attention_projection_count = 0
      @streamed_gqa_count = 0
      @streamed_gqa_fallback_rows = 0
      @streamed_gqa_elapsed = Time::Span.zero
      @streamed_down_projection_count = 0
      @streamed_gate_up_projection_count = 0
      metal_projections = nil.as(MetalProjections?)
      begin
        checkpoint.unchanged!(snapshot) if checkpoint == @retained_checkpoint
        tensors = checkpoint.tensors
        embedding = tensor(tensors, "language_model.embed_tokens.weight", VOCAB, HIDDEN)
        hidden = read_embedding_rows(checkpoint, embedding, tokens, snapshot)
        mask = Array(Bool).new(tokens.size, true)
        packed = Array(Float32).new(tokens.size * CHANNELS, 0_f32)
        config = BlockConfig.new(HIDDEN, 32, 8, 128, 12288,
          attention_arithmetic: BlockConfig::AttentionArithmetic::SdpaF32,
          projection_backend: BlockConfig::ProjectionBackend.for_bf16_checkpoint)
        metal_projections = MetalProjections.for_rows(tokens.size.to_i32, retain_weight_mappings: @retain_weight_mappings) if text_only_generation
        tap = 0
        36.times do |layer|
          prefix = "language_model.layers.#{layer}."
          weights = block_weights(checkpoint, tensors, prefix,
            include_attention_projections: !metal_projections.try(&.attention_enabled?),
            include_gate_up_projection: !metal_projections.try(&.gate_up_enabled?),
            include_down_projection: !metal_projections.try(&.down_enabled?))
          attention_projections = if metal_projections && metal_projections.attention_enabled?
                                    query = tensor(tensors, prefix + "self_attn.q_proj.weight", HIDDEN, HIDDEN)
                                    key = tensor(tensors, prefix + "self_attn.k_proj.weight", 1024, HIDDEN)
                                    value = tensor(tensors, prefix + "self_attn.v_proj.weight", 1024, HIDDEN)
                                    output = tensor(tensors, prefix + "self_attn.o_proj.weight", HIDDEN, HIDDEN)
                                    metal_projections.attention_projections(
                                      {checkpoint: checkpoint, tensor: query}, {checkpoint: checkpoint, tensor: key},
                                      {checkpoint: checkpoint, tensor: value}, {checkpoint: checkpoint, tensor: output})
                                  end
          gate_up_projection = if metal_projections && metal_projections.gate_up_enabled?
                                 gate = tensor(tensors, prefix + "mlp.gate_proj.weight", 12288, HIDDEN)
                                 up = tensor(tensors, prefix + "mlp.up_proj.weight", 12288, HIDDEN)
                                 metal_projections.gate_up_projection({checkpoint: checkpoint, tensor: gate},
                                   {checkpoint: checkpoint, tensor: up})
                               end
          down_projection = if metal_projections && metal_projections.down_enabled?
                              down = tensor(tensors, prefix + "mlp.down_proj.weight", HIDDEN, 12288)
                              metal_projections.down_projection({checkpoint: checkpoint, tensor: down})
                            end
          hidden = Block.forward(
            hidden, mask, weights, config,
            streamed_gqa_attention: metal_projections.try { |session| session.gqa_attention if session.gqa_enabled? },
            streamed_attention_projections: attention_projections,
            streamed_gate_up_projection: gate_up_projection,
            streamed_down_projection: down_projection,
          )
          if layer == TAPS[tap]
            hidden.each_with_index { |value, index| packed[index * TAPS.size + tap] = value }
            tap += 1
          end
        end
        @streamed_attention_projection_count = metal_projections.try(&.attention_projection_count) || 0
        @streamed_gqa_count = metal_projections.try(&.gqa_count) || 0
        @streamed_gqa_fallback_rows = metal_projections.try(&.gqa_fallback_rows) || 0
        @streamed_gqa_elapsed = metal_projections.try(&.gqa_elapsed) || Time::Span.zero
        @streamed_down_projection_count = metal_projections.try(&.down_projection_count) || 0
        @streamed_gate_up_projection_count = metal_projections.try(&.gate_up_projection_count) || 0
        raise "Ideogram text encoder produced non-finite features" unless packed.all?(&.finite?)
        packed
      ensure
        begin
          metal_projections.try(&.close)
        ensure
          checkpoint.close unless checkpoint == @retained_checkpoint
        end
      end
    end

    def close : Nil
      @closed = true
      @retained_checkpoint.try(&.close)
      @retained_checkpoint = nil
    end

    private def load_tokenizer(path : String) : ML::GGUF::Qwen35Tokenizer
      bytes = File.read(path)
      unless Digest::SHA256.hexdigest(bytes) == TOKENIZER_SHA
        raise ArgumentError.new("Unsupported Ideogram tokenizer")
      end
      root = JSON.parse(bytes)
      model = root["model"]
      vocab = Array(String).new(VOCAB, "")
      token_to_id = {} of String => Int32
      kinds = Array(Int32).new(VOCAB, 0)
      model["vocab"].as_h.each do |text, entry|
        id = entry.as_i
        vocab[id] = text
        token_to_id[text] = id
      end
      root["added_tokens"].as_a.each do |entry|
        id, text = entry["id"].as_i, entry["content"].as_s
        vocab[id] = text
        token_to_id[text] = id
        kinds[id] = 3
      end
      merges = {} of Tuple(String, String) => Int32
      model["merges"].as_a.each_with_index do |pair, rank|
        merges[{pair[0].as_s, pair[1].as_s}] = rank
      end
      ML::GGUF::Qwen35Tokenizer.new(vocab, 151645, 151643, false, path,
        token_to_id: token_to_id, bpe_ranks: merges, token_types: kinds, pretokenizer: PRETOKENIZER)
    end

    private def block_weights(checkpoint : Checkpoint, tensors : Hash(String, Tensor), prefix : String,
                              *, include_attention_projections : Bool,
                              include_gate_up_projection : Bool, include_down_projection : Bool) : BlockWeights
      BlockWeights.new(
        input_layernorm: read(checkpoint, tensor(tensors, prefix + "input_layernorm.weight", HIDDEN)),
        q_proj: include_attention_projections ? read(checkpoint, tensor(tensors, prefix + "self_attn.q_proj.weight", HIDDEN, HIDDEN)) : [] of Float32,
        k_proj: include_attention_projections ? read(checkpoint, tensor(tensors, prefix + "self_attn.k_proj.weight", 1024, HIDDEN)) : [] of Float32,
        v_proj: include_attention_projections ? read(checkpoint, tensor(tensors, prefix + "self_attn.v_proj.weight", 1024, HIDDEN)) : [] of Float32,
        q_norm: read(checkpoint, tensor(tensors, prefix + "self_attn.q_norm.weight", 128)),
        k_norm: read(checkpoint, tensor(tensors, prefix + "self_attn.k_norm.weight", 128)),
        o_proj: include_attention_projections ? read(checkpoint, tensor(tensors, prefix + "self_attn.o_proj.weight", HIDDEN, HIDDEN)) : [] of Float32,
        post_attention_layernorm: read(checkpoint, tensor(tensors, prefix + "post_attention_layernorm.weight", HIDDEN)),
        gate_proj: include_gate_up_projection ? read(checkpoint, tensor(tensors, prefix + "mlp.gate_proj.weight", 12288, HIDDEN)) : [] of Float32,
        up_proj: include_gate_up_projection ? read(checkpoint, tensor(tensors, prefix + "mlp.up_proj.weight", 12288, HIDDEN)) : [] of Float32,
        down_proj: include_down_projection ? read(checkpoint, tensor(tensors, prefix + "mlp.down_proj.weight", HIDDEN, 12288)) : [] of Float32,
      )
    end

    private def tensor(tensors : Hash(String, Tensor), name : String, *dimensions : Int32) : Tensor
      info = tensors[name]
      unless info.dtype.bf16? && info.shape == dimensions.to_a.map(&.to_i64)
        raise ArgumentError.new("Invalid Ideogram text tensor #{name}")
      end
      info
    end

    private def read(checkpoint : Checkpoint, info : Tensor) : Array(Float32)
      bytes = Bytes.new(info.data_bytes.to_i32)
      checkpoint.copy_raw(info, bytes)
      Array(Float32).new(info.n_elements.to_i32) { |index| bf16_at(bytes, index) }
    end

    private def read_embedding_rows(checkpoint : Checkpoint, info : Tensor, tokens : Array(Int32),
                                    snapshot : File::Info) : Array(Float32)
      row_bytes = HIDDEN * sizeof(UInt16)
      bytes = Bytes.new(row_bytes)
      rows = Array(Float32).new(tokens.size * HIDDEN, 0_f32)
      checkpoint.validate_tensor!(info)
      File.open(checkpoint.path) do |file|
        opened = file.info
        unless opened.same_file?(snapshot) && opened.size == snapshot.size &&
               opened.modification_time == snapshot.modification_time
          raise ArgumentError.new("Ideogram embedding checkpoint changed after admission")
        end
        base = checkpoint.data_offset + info.data_start
        tokens.each_with_index do |id, token|
          file.read_at(base + id.to_i64 * row_bytes, row_bytes) { |reader| reader.read_fully(bytes) }
          HIDDEN.times { |channel| rows[token * HIDDEN + channel] = bf16_at(bytes, channel) }
        end
      end
      checkpoint.unchanged!
      rows
    end

    private def bf16_at(bytes : Bytes, index : Int32) : Float32
      ((bytes[index * 2].to_u32 << 16) | (bytes[index * 2 + 1].to_u32 << 24)).unsafe_as(Float32)
    end
  end
end
