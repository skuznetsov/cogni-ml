require "json"
require "../../formats/safetensors/reader"

module ML::GGUF
  struct Qwen3VLVisionBlockWeights
    getter norm1_weight : Array(Float32)
    getter norm1_bias : Array(Float32)
    getter qkv_weight : Array(Float32)
    getter qkv_bias : Array(Float32)
    getter proj_weight : Array(Float32)
    getter proj_bias : Array(Float32)
    getter norm2_weight : Array(Float32)
    getter norm2_bias : Array(Float32)
    getter fc1_weight : Array(Float32)
    getter fc1_bias : Array(Float32)
    getter fc2_weight : Array(Float32)
    getter fc2_bias : Array(Float32)

    def initialize(@norm1_weight, @norm1_bias, @qkv_weight, @qkv_bias,
                   @proj_weight, @proj_bias, @norm2_weight, @norm2_bias,
                   @fc1_weight, @fc1_bias, @fc2_weight, @fc2_bias)
    end
  end

  struct Qwen3VLVisionMergerWeights
    getter norm_weight : Array(Float32)
    getter norm_bias : Array(Float32)
    getter fc1_weight : Array(Float32)
    getter fc1_bias : Array(Float32)
    getter fc2_weight : Array(Float32)
    getter fc2_bias : Array(Float32)

    def initialize(@norm_weight, @norm_bias, @fc1_weight, @fc1_bias,
                   @fc2_weight, @fc2_bias)
    end
  end

  # Lazily expands selected BF16 vision tensors from the pinned model's first
  # safetensors shard. A single transformer block is loaded per call, keeping
  # the full 27-layer vision stack out of resident Float32 memory.
  class Qwen3VLVisionWeights
    HIDDEN_SIZE       = 1152
    INTERMEDIATE_SIZE = 4304
    NUM_HEADS         =   16
    HEAD_DIM          =   72
    NUM_LAYERS        =   27
    MERGED_SIZE       = 4608
    OUTPUT_SIZE       = 4096
    PATCH_SIZE        =   16
    PATCH_INPUT_SIZE  = 3 * 2 * PATCH_SIZE * PATCH_SIZE
    PATCH_COUNT       = 2304
    DEEPSTACK_LAYERS  = [8, 16, 24]

    getter text_encoder_dir : String
    getter shard_path : String

    @file : SafetensorsFile?
    @tensor_infos : Hash(String, SafeTensorInfo)
    @mutex : Mutex
    @closed : Bool

    def initialize(text_encoder_dir : String)
      @text_encoder_dir = File.realpath(text_encoder_dir)
      raise ArgumentError.new("qwen3vl vision weights: text encoder path is not a directory") unless Dir.exists?(@text_encoder_dir)
      validate_config!
      weight_map = read_weight_map!
      required = self.class.required_tensor_shapes
      missing = required.keys.reject { |name| weight_map.has_key?(name) }
      raise ArgumentError.new("qwen3vl vision weights: index missing #{missing.first}") unless missing.empty?

      shard_name = weight_map["model.visual.patch_embed.proj.weight"]
      required.each_key do |name|
        unless weight_map[name] == shard_name
          raise ArgumentError.new("qwen3vl vision weights: tensor #{name} is not in the patch shard")
        end
      end
      @shard_path = resolve_shard_path!(shard_name)
      @tensor_infos = {} of String => SafeTensorInfo
      @file = nil
      @mutex = Mutex.new
      @closed = false

      file : SafetensorsFile? = nil
      begin
        file = SafetensorsFile.new(@shard_path)
        @file = file
        required.each do |name, expected_shape|
          info = file.not_nil!.tensor(name) || raise ArgumentError.new("qwen3vl vision weights: shard missing tensor #{name}")
          unless info.dtype.bf16? && info.shape == expected_shape
            raise ArgumentError.new("qwen3vl vision weights: tensor #{name} dtype or shape mismatch")
          end
          info.validate_size!
          @tensor_infos[name] = info
        end
      rescue error
        file.try(&.close)
        @file = nil
        raise error
      end
    end

    def self.required_tensor_shapes : Hash(String, Array(Int64))
      hidden = HIDDEN_SIZE.to_i64
      intermediate = INTERMEDIATE_SIZE.to_i64
      merged = MERGED_SIZE.to_i64
      output = OUTPUT_SIZE.to_i64
      shapes = {
        "model.visual.patch_embed.proj.weight" => [hidden, 3_i64, 2_i64, PATCH_SIZE.to_i64, PATCH_SIZE.to_i64],
        "model.visual.patch_embed.proj.bias"   => [hidden],
        "model.visual.pos_embed.weight"        => [PATCH_COUNT.to_i64, hidden],
      } of String => Array(Int64)

      NUM_LAYERS.times do |layer|
        prefix = "model.visual.blocks.#{layer}."
        shapes[prefix + "norm1.weight"] = [hidden]
        shapes[prefix + "norm1.bias"] = [hidden]
        shapes[prefix + "attn.qkv.weight"] = [3_i64 * hidden, hidden]
        shapes[prefix + "attn.qkv.bias"] = [3_i64 * hidden]
        shapes[prefix + "attn.proj.weight"] = [hidden, hidden]
        shapes[prefix + "attn.proj.bias"] = [hidden]
        shapes[prefix + "norm2.weight"] = [hidden]
        shapes[prefix + "norm2.bias"] = [hidden]
        shapes[prefix + "mlp.linear_fc1.weight"] = [intermediate, hidden]
        shapes[prefix + "mlp.linear_fc1.bias"] = [intermediate]
        shapes[prefix + "mlp.linear_fc2.weight"] = [hidden, intermediate]
        shapes[prefix + "mlp.linear_fc2.bias"] = [hidden]
      end

      4.times do |merger|
        prefix = merger == 0 ? "model.visual.merger." : "model.visual.deepstack_merger_list.#{merger - 1}."
        norm_width = merger == 0 ? hidden : merged
        shapes[prefix + "norm.weight"] = [norm_width]
        shapes[prefix + "norm.bias"] = [norm_width]
        shapes[prefix + "linear_fc1.weight"] = [merged, merged]
        shapes[prefix + "linear_fc1.bias"] = [merged]
        shapes[prefix + "linear_fc2.weight"] = [output, merged]
        shapes[prefix + "linear_fc2.bias"] = [output]
      end
      shapes
    end

    def patch_embed_weights : NamedTuple(weight: Array(Float32), bias: Array(Float32))
      @mutex.synchronize do
        {
          weight: read_tensor_unlocked("model.visual.patch_embed.proj.weight"),
          bias:   read_tensor_unlocked("model.visual.patch_embed.proj.bias"),
        }
      end
    end

    def position_embeddings : Array(Float32)
      @mutex.synchronize { read_tensor_unlocked("model.visual.pos_embed.weight") }
    end

    def block_weights(layer : Int32) : Qwen3VLVisionBlockWeights
      unless 0 <= layer < NUM_LAYERS
        raise ArgumentError.new("qwen3vl vision weights: layer index #{layer} outside 0...#{NUM_LAYERS}")
      end
      prefix = "model.visual.blocks.#{layer}."
      @mutex.synchronize do
        Qwen3VLVisionBlockWeights.new(
          read_tensor_unlocked(prefix + "norm1.weight"),
          read_tensor_unlocked(prefix + "norm1.bias"),
          read_tensor_unlocked(prefix + "attn.qkv.weight"),
          read_tensor_unlocked(prefix + "attn.qkv.bias"),
          read_tensor_unlocked(prefix + "attn.proj.weight"),
          read_tensor_unlocked(prefix + "attn.proj.bias"),
          read_tensor_unlocked(prefix + "norm2.weight"),
          read_tensor_unlocked(prefix + "norm2.bias"),
          read_tensor_unlocked(prefix + "mlp.linear_fc1.weight"),
          read_tensor_unlocked(prefix + "mlp.linear_fc1.bias"),
          read_tensor_unlocked(prefix + "mlp.linear_fc2.weight"),
          read_tensor_unlocked(prefix + "mlp.linear_fc2.bias"),
        )
      end
    end

    # merger=0 is the final vision merger; 1..3 are DeepStack mergers.
    def merger_weights(merger : Int32) : Qwen3VLVisionMergerWeights
      raise ArgumentError.new("qwen3vl vision weights: merger index outside 0...4") unless 0 <= merger < 4
      prefix = merger == 0 ? "model.visual.merger." : "model.visual.deepstack_merger_list.#{merger - 1}."
      @mutex.synchronize do
        Qwen3VLVisionMergerWeights.new(
          read_tensor_unlocked(prefix + "norm.weight"),
          read_tensor_unlocked(prefix + "norm.bias"),
          read_tensor_unlocked(prefix + "linear_fc1.weight"),
          read_tensor_unlocked(prefix + "linear_fc1.bias"),
          read_tensor_unlocked(prefix + "linear_fc2.weight"),
          read_tensor_unlocked(prefix + "linear_fc2.bias"),
        )
      end
    end

    def close : Nil
      @mutex.synchronize do
        return if @closed
        @file.try(&.close)
        @file = nil
        @closed = true
      end
    end

    def closed? : Bool
      @mutex.synchronize { @closed }
    end

    private def read_tensor_unlocked(name : String) : Array(Float32)
      raise ArgumentError.new("qwen3vl vision weights: loader is closed") if @closed
      info = @tensor_infos[name]? || raise ArgumentError.new("qwen3vl vision weights: tensor #{name} is not validated")
      file = @file || raise ArgumentError.new("qwen3vl vision weights: shard is unavailable")
      file.read_tensor_f32(info)
    end

    private def validate_config! : Nil
      path = File.join(@text_encoder_dir, "config.json")
      root = JSON.parse(File.read(path)).as_h
      vision = root["vision_config"]?.try(&.as_h?)
      raise ArgumentError.new("qwen3vl vision weights: config.json is missing vision_config") unless vision
      expected = {
        "hidden_size"             => HIDDEN_SIZE,
        "intermediate_size"       => INTERMEDIATE_SIZE,
        "num_heads"               => NUM_HEADS,
        "depth"                   => NUM_LAYERS,
        "patch_size"              => PATCH_SIZE,
        "temporal_patch_size"     => 2,
        "spatial_merge_size"      => 2,
        "num_position_embeddings" => PATCH_COUNT,
        "out_hidden_size"         => OUTPUT_SIZE,
      }
      expected.each do |key, value|
        unless vision[key]?.try(&.as_i?) == value
          raise ArgumentError.new("qwen3vl vision weights: config #{key} mismatch")
        end
      end
      deepstack = vision["deepstack_visual_indexes"]?.try(&.as_a?)
      unless deepstack && deepstack.map(&.as_i) == DEEPSTACK_LAYERS
        raise ArgumentError.new("qwen3vl vision weights: config DeepStack layers mismatch")
      end
      unless root["dtype"]?.try(&.as_s?) == "bfloat16" &&
             vision["hidden_act"]?.try(&.as_s?) == "gelu_pytorch_tanh"
        raise ArgumentError.new("qwen3vl vision weights: unsupported config dtype or activation")
      end
    end

    private def read_weight_map! : Hash(String, String)
      path = File.join(@text_encoder_dir, "model.safetensors.index.json")
      root = JSON.parse(File.read(path)).as_h
      entries = root["weight_map"]?.try(&.as_h?)
      raise ArgumentError.new("qwen3vl vision weights: index missing weight_map") unless entries
      entries.each_with_object({} of String => String) do |(name, shard), output|
        output[name] = shard.as_s
      end
    end

    private def resolve_shard_path!(shard_name : String) : String
      unless File.basename(shard_name) == shard_name && shard_name.ends_with?(".safetensors")
        raise ArgumentError.new("qwen3vl vision weights: unsafe shard name")
      end
      path = File.join(@text_encoder_dir, shard_name)
      resolved = File.realpath(path)
      root = @text_encoder_dir.ends_with?(File::SEPARATOR) ? @text_encoder_dir : "#{@text_encoder_dir}#{File::SEPARATOR}"
      unless resolved.starts_with?(root) && File.file?(resolved)
        raise ArgumentError.new("qwen3vl vision weights: shard escapes text encoder directory")
      end
      resolved
    end
  end
end
