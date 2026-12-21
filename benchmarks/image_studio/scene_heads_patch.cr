# Offline intervention on the attention value aggregation, before W_O.
class SceneHeadsPatch
  LAYERS = {3, 6}
  COUNT  = 256 * 4096
  class_property current : SceneHeadsPatch? = nil
  getter baselines = {} of Int32 => ML::MetalBuffer
  getter masks = {} of Int32 => ML::MetalBuffer
  getter mode = :capture
  getter visited = [] of Int32
  @checks = {} of Int32 => Tuple(ML::MetalBuffer, ML::MetalBuffer)

  def initialize(heads : Array(Tuple(Int32, Int32)))
    raise "invalid heads" unless heads.uniq == heads && heads.all? { |l, h| LAYERS.includes?(l) && 0 <= h < 32 }
    LAYERS.each do |layer|
      mask = ML::MetalBuffer.new(32_i64 * 4, ML::StorageMode::Shared)
      32.times { |h| mask.contents.as(UInt32*)[h] = heads.includes?({layer, h}) ? 1_u32 : 0_u32 }
      @masks[layer] = mask
    end
  end

  def run(mode : Symbol, &)
    raise "nested patch" if SceneHeadsPatch.current
    @mode = mode
    @visited.clear
    SceneHeadsPatch.current = self
    begin
      result = yield
      raise "missing attention layers" unless @visited == LAYERS.to_a
      verify_rows if mode == :verify
      result
    ensure
      @checks.each_value { |a, b| a.release; b.release }
      @checks.clear
      SceneHeadsPatch.current = nil
    end
  end

  def close
    @baselines.each_value(&.release)
    @masks.each_value(&.release)
    @baselines.clear
    @masks.clear
  end

  def observe(encoder, layer, output)
    raise "duplicate layer" if @visited.includes?(layer)
    @visited << layer
    if @mode == :capture
      raise "duplicate baseline" if @baselines.has_key?(layer)
      buf = ML::MetalBuffer.new(COUNT.to_i64 * 4, ML::StorageMode::Shared)
      @baselines[layer] = buf
      ML::GGUF::QwenImage21MetalBlock.copy_scene_heads(encoder, output, buf, COUNT)
    else
      if @mode == :verify
        a = ML::MetalBuffer.new(COUNT.to_i64 * 4, ML::StorageMode::Shared)
        b = ML::MetalBuffer.new(COUNT.to_i64 * 4, ML::StorageMode::Shared)
        @checks[layer] = {a, b}
        ML::GGUF::QwenImage21MetalBlock.copy_scene_heads(encoder, output, a, COUNT)
      end
      ML::GGUF::QwenImage21MetalBlock.patch_scene_heads(encoder, output, @baselines[layer], @masks[layer])
      if @mode == :verify
        ML::GGUF::QwenImage21MetalBlock.copy_scene_heads(encoder, output, @checks[layer][1], COUNT)
      end
    end
  end

  private def verify_rows
    LAYERS.each do |layer|
      before, after = @checks[layer]
      a = before.contents.as(UInt32*)
      b = after.contents.as(UInt32*)
      baseline = @baselines[layer].contents.as(UInt32*)
      mask = @masks[layer].contents.as(UInt32*)
      changed = 0
      COUNT.times do |i|
        selected = mask[(i % 4096) // 128] != 0
        expected = selected ? baseline[i] : a[i]
        raise "incorrect restored lane" unless b[i] == expected
        changed += 1 if selected && a[i] != baseline[i]
      end
      raise "selected heads did not change" if 32.times.any? { |h| mask[h] != 0 } && changed == 0
    end
  end
end

module ML::GGUF::QwenImage21MetalBlock
  SCENE_HEADS_SOURCE = <<-METAL
  #include <metal_stdlib>
  using namespace metal;
  kernel void scene_heads_restore(device float *av [[buffer(0)]],
      device const float *baseline [[buffer(1)]],
      device const uint *mask [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < 256 * 4096 && mask[(i % 4096) / 128]) av[i] = baseline[i];
  }
  METAL

  def self.copy_scene_heads(encoder, src, dst, count)
    encode_copy_f32(encoder, src, dst, count)
  end

  def self.patch_scene_heads(encoder, output, baseline, mask)
    pipeline = ML::Metal::PipelineCache.get("scene_heads_restore") {
      ML::Metal::ComputePipeline.new("scene_heads_restore", SCENE_HEADS_SOURCE)
    }
    encoder.set_pipeline(pipeline)
    encoder.set_buffer(output, 0, ML::Metal::BufferAccess::ReadWrite)
    encoder.set_buffer(baseline, 1)
    encoder.set_buffer(mask, 2)
    encoder.dispatch_1d(SceneHeadsPatch::COUNT, 256)
  end

  private def self.encode_attention(
    encoder : ML::Metal::ComputeEncoder,
    q : ML::MetalBuffer, k : ML::MetalBuffer, v : ML::MetalBuffer,
    image_ids : ML::MetalBuffer, key_valid : ML::MetalBuffer,
    output : ML::MetalBuffer, total_tokens : Int32,
    query_tokens : Int32, query_offset : Int32,
    config : QwenImage21BlockConfig, dense_suffix : Bool = false,
    *, fast_mma : Bool = false, cached_shape : StaticArray(Int32, 3)? = nil,
    split_shape : StaticArray(Int32, 3)? = nil,
    q_token_offset : Int32 = 0, k_token_offset : Int32 = 0,
    v_token_offset : Int32 = 0, output_token_offset : Int32 = 0,
  ) : Nil
    previous_def
    if (patch = SceneHeadsPatch.current) && (trace = SceneInfluence.active) && SceneHeadsPatch::LAYERS.includes?(trace.layer)
      raise "unexpected AV layout" unless query_tokens == 256 && config.heads == 32 && config.head_dim == 128 && output_token_offset == 0
      patch.observe(encoder, trace.layer, output)
    end
  end
end
