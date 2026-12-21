require "json"
require "../qwen3vl/vision_weights"

module ML::GGUF
  # Dense MLX vision tensors may be distributed across multiple model shards.
  class Qwen4VisionWeights
    NUM_LAYERS        =   27
    HIDDEN_SIZE       = 1152
    INTERMEDIATE_SIZE = 4304
    MERGED_SIZE       = 4608
    OUTPUT_SIZE       = 2048

    @files = {} of String => SafetensorsFile
    @infos = {} of String => SafeTensorInfo
    @mutex = Mutex.new
    @closed = false

    def initialize(dir : String)
      root = File.realpath(dir)
      validate_config!(root)
      index = JSON.parse(File.read(File.join(root, "model.safetensors.index.json")))
      map = index["weight_map"].as_h
      begin
        self.class.required_tensor_shapes.each do |name, shape|
          shard = map[name]?.try(&.as_s?) || raise ArgumentError.new("qwen4 vision: index missing #{name}")
          unless File.basename(shard) == shard && shard.ends_with?(".safetensors")
            raise ArgumentError.new("qwen4 vision: unsafe shard name")
          end
          file = @files[shard]? || begin
            path = File.realpath(File.join(root, shard))
            raise ArgumentError.new("qwen4 vision: shard escapes model directory") unless path.starts_with?("#{root}#{File::SEPARATOR}")
            @files[shard] = SafetensorsFile.new(path, tensor_prefix: "vision_tower.")
          end
          info = file.tensor(name) || raise ArgumentError.new("qwen4 vision: shard missing #{name}")
          unless info.dtype.bf16? && info.shape == shape
            raise ArgumentError.new("qwen4 vision: dtype or shape mismatch for #{name}")
          end
          info.validate_size!
          if info.data_start < 0 || file.data_offset + info.data_end > File.size(file.path)
            raise ArgumentError.new("qwen4 vision: tensor outside shard for #{name}")
          end
          @infos[name] = info
        end
      rescue error
        @files.each_value(&.close)
        raise error
      end
      @shards = {} of String => String
      self.class.required_tensor_shapes.each_key { |name| @shards[name] = map[name].as_s }
    end

    def self.required_tensor_shapes : Hash(String, Array(Int64))
      h = HIDDEN_SIZE.to_i64
      i = INTERMEDIATE_SIZE.to_i64
      m = MERGED_SIZE.to_i64
      o = OUTPUT_SIZE.to_i64
      shapes = {
        "vision_tower.patch_embed.proj.weight"  => [h, 2_i64, 16_i64, 16_i64, 3_i64],
        "vision_tower.patch_embed.proj.bias"    => [h],
        "vision_tower.pos_embed.weight"         => [2304_i64, h],
        "vision_tower.merger.norm.weight"       => [h],
        "vision_tower.merger.norm.bias"         => [h],
        "vision_tower.merger.linear_fc1.weight" => [m, m],
        "vision_tower.merger.linear_fc1.bias"   => [m],
        "vision_tower.merger.linear_fc2.weight" => [o, m],
        "vision_tower.merger.linear_fc2.bias"   => [o],
      } of String => Array(Int64)
      NUM_LAYERS.times do |layer|
        p = "vision_tower.blocks.#{layer}."
        shapes[p + "norm1.weight"] = [h]
        shapes[p + "norm1.bias"] = [h]
        shapes[p + "attn.qkv.weight"] = [h * 3, h]
        shapes[p + "attn.qkv.bias"] = [h * 3]
        shapes[p + "attn.proj.weight"] = [h, h]
        shapes[p + "attn.proj.bias"] = [h]
        shapes[p + "norm2.weight"] = [h]
        shapes[p + "norm2.bias"] = [h]
        shapes[p + "mlp.linear_fc1.weight"] = [i, h]
        shapes[p + "mlp.linear_fc1.bias"] = [i]
        shapes[p + "mlp.linear_fc2.weight"] = [h, i]
        shapes[p + "mlp.linear_fc2.bias"] = [h]
      end
      shapes
    end

    # Convert MLX Conv3d [out, time, height, width, channel] to
    # [out, channel, time, height, width] for the shared patch projection.
    def self.canonical_patch_weights(raw : Array(Float32)) : Array(Float32)
      plane = 2 * 16 * 16
      raise ArgumentError.new("qwen4 vision: invalid patch size") unless raw.size == HIDDEN_SIZE * plane * 3
      result = Array(Float32).new(raw.size, 0_f32)
      HIDDEN_SIZE.times do |out_channel|
        3.times do |channel|
          plane.times do |pixel|
            result[(out_channel * 3 + channel) * plane + pixel] = raw[(out_channel * plane + pixel) * 3 + channel]
          end
        end
      end
      result
    end

    def patch_embed_weights : NamedTuple(weight: Array(Float32), bias: Array(Float32))
      @mutex.synchronize do
        {weight: self.class.canonical_patch_weights(read_unlocked("vision_tower.patch_embed.proj.weight")),
         bias:   read_unlocked("vision_tower.patch_embed.proj.bias")}
      end
    end

    def position_embeddings : Array(Float32)
      @mutex.synchronize { read_unlocked("vision_tower.pos_embed.weight") }
    end

    def block_weights(layer : Int32) : Qwen3VLVisionBlockWeights
      raise ArgumentError.new("qwen4 vision: invalid layer") unless 0 <= layer < NUM_LAYERS
      p = "vision_tower.blocks.#{layer}."
      @mutex.synchronize do
        Qwen3VLVisionBlockWeights.new(
          read_unlocked(p + "norm1.weight"), read_unlocked(p + "norm1.bias"),
          read_unlocked(p + "attn.qkv.weight"), read_unlocked(p + "attn.qkv.bias"),
          read_unlocked(p + "attn.proj.weight"), read_unlocked(p + "attn.proj.bias"),
          read_unlocked(p + "norm2.weight"), read_unlocked(p + "norm2.bias"),
          read_unlocked(p + "mlp.linear_fc1.weight"), read_unlocked(p + "mlp.linear_fc1.bias"),
          read_unlocked(p + "mlp.linear_fc2.weight"), read_unlocked(p + "mlp.linear_fc2.bias"))
      end
    end

    def merger_weights : Qwen3VLVisionMergerWeights
      p = "vision_tower.merger."
      @mutex.synchronize do
        Qwen3VLVisionMergerWeights.new(
          read_unlocked(p + "norm.weight"), read_unlocked(p + "norm.bias"),
          read_unlocked(p + "linear_fc1.weight"), read_unlocked(p + "linear_fc1.bias"),
          read_unlocked(p + "linear_fc2.weight"), read_unlocked(p + "linear_fc2.bias"))
      end
    end

    def close : Nil
      @mutex.synchronize do
        return if @closed
        @files.each_value(&.close)
        @files.clear
        @closed = true
      end
    end

    private def read_unlocked(name : String) : Array(Float32)
      raise ArgumentError.new("qwen4 vision: loader is closed") if @closed
      @files[@shards[name]].read_tensor_f32(@infos[name])
    end

    private def validate_config!(root : String) : Nil
      config = JSON.parse(File.read(File.join(root, "config.json")))
      vision = config["vision_config"]?.try(&.as_h?) || raise ArgumentError.new("qwen4 vision: missing config")
      unless vision["model_type"]?.try(&.as_s?) == "qwen4_moe_vision"
        raise ArgumentError.new("qwen4 vision: unsupported tower type")
      end
      expected = {
        "hidden_size" => HIDDEN_SIZE, "intermediate_size" => INTERMEDIATE_SIZE,
        "num_heads" => 16, "depth" => NUM_LAYERS, "patch_size" => 16,
        "temporal_patch_size" => 2, "spatial_merge_size" => 2, "in_channels" => 3,
        "num_position_embeddings" => 2304, "out_hidden_size" => OUTPUT_SIZE,
      }
      expected.each do |key, value|
        raise ArgumentError.new("qwen4 vision: config #{key} mismatch") unless vision[key]?.try(&.as_i?) == value
      end
      unless vision["hidden_act"]?.try(&.as_s?) == "gelu_pytorch_tanh" &&
             vision["deepstack_visual_indexes"]?.try(&.as_a?).try(&.empty?)
        raise ArgumentError.new("qwen4 vision: unsupported activation or DeepStack")
      end
    end
  end
end
