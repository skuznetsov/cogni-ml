# Benchmark-only taps on the cached target path. Buffers contain token-major heads.
require "./scene_pivot_qk"

class SceneHeads
  LAYERS = [3, 6]
  COUNT  = 256 * 4096
  class_property current : SceneHeads? = nil
  getter attended = {} of Int32 => ML::MetalBuffer

  def initialize
    @pivot = PivotQK.new(LAYERS)
  end

  def capture(&)
    raise "nested heads capture" if SceneHeads.current
    SceneHeads.current = self
    begin
      @pivot.capture { yield }
    ensure
      SceneHeads.current = nil
    end
    raise "missing attention output" unless LAYERS.all? { |i| @attended.has_key?(i) }
  end

  def observe(encoder, layer, output, tokens, query_tokens, config)
    return unless LAYERS.includes?(layer)
    raise "unexpected attention shape" unless tokens - query_tokens > 0 && query_tokens == 256 && config.heads == 32 && config.head_dim == 128
    raise "duplicate attention" if @attended.has_key?(layer)
    dst = ML::MetalBuffer.new(COUNT.to_i64 * 4, ML::StorageMode::Shared)
    @attended[layer] = dst
    ML::GGUF::QwenImage21MetalBlock.copy_pivot_buffer(encoder, output, dst, COUNT)
  end

  def data(layer, name)
    return @pivot.data(layer, name) unless name == "av"
    ptr = @attended[layer].contents
    values = ptr.as(Float32*)
    COUNT.times { |i| raise "nonfinite attention" unless values[i].finite? }
    Bytes.new(ptr.as(UInt8*), COUNT * 4)
  end

  def close
    @pivot.close
    @attended.each_value(&.release)
    @attended.clear
  end
end

module ML::GGUF::QwenImage21MetalBlock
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
    if (heads = SceneHeads.current) && (pivot = PivotQK.current)
      raise "unexpected AV offset" unless output_token_offset == 0
      heads.observe(encoder, pivot.cursor - 1, output, total_tokens, query_tokens, config)
    end
  end
end
