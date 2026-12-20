# Benchmark-only capture of target Q/K around RMS normalization and RoPE.
class PivotQK
  LAYERS = [3, 10, 18, 28]
  COUNT  = 256 * 4096
  class_property current : PivotQK? = nil
  getter cursor = 0
  getter buffers = {} of Tuple(Int32, String) => ML::MetalBuffer

  def capture(&)
    raise "nested capture" if PivotQK.current
    @cursor = 0
    PivotQK.current = self
    begin
      result = yield
      raise "missing layers" unless LAYERS.all? { |i| {"q", "k", "qr", "kr"}.all? { |s| @buffers.has_key?({i, s}) } } && @cursor > LAYERS.last
      result
    ensure
      PivotQK.current = nil
    end
  end

  def observe(encoder, q, k, tokens, config, &)
    i = @cursor
    @cursor += 1
    return unless LAYERS.includes?(i)
    raise "unexpected target shape" unless tokens == 256 && config.heads * config.head_dim == 4096
    save(encoder, i, "q", q)
    save(encoder, i, "k", k)
    yield
    save(encoder, i, "qr", q)
    save(encoder, i, "kr", k)
    true
  end

  private def save(encoder, layer, name, source)
    key = {layer, name}
    raise "duplicate capture" if @buffers.has_key?(key)
    dst = ML::MetalBuffer.new(COUNT.to_i64 * 4, ML::StorageMode::Shared)
    @buffers[key] = dst
    ML::GGUF::QwenImage21MetalBlock.copy_pivot_buffer(encoder, source, dst, COUNT)
  end

  def data(layer, name)
    ptr = @buffers[{layer, name}].contents.as(UInt8*)
    bytes = Bytes.new(ptr, COUNT * 4)
    values = @buffers[{layer, name}].contents.as(Float32*)
    COUNT.times { |i| raise "non-finite #{layer} #{name}" unless values[i].finite? }
    bytes
  end

  def close
    @buffers.each_value(&.release)
    @buffers.clear
  end
end

module ML::GGUF::QwenImage21MetalBlock
  def self.copy_pivot_buffer(encoder : ML::Metal::ComputeEncoder, src : ML::MetalBuffer, dst : ML::MetalBuffer, count : Int32)
    encode_copy_f32(encoder, src, dst, count)
  end

  private def self.encode_qk_rms_rope(
    encoder : ML::Metal::ComputeEncoder,
    q : ML::MetalBuffer, k : ML::MetalBuffer,
    q_weight : ML::MetalBuffer, k_weight : ML::MetalBuffer,
    positions : ML::MetalBuffer, tokens : Int32,
    config : QwenImage21BlockConfig,
  ) : Nil
    capture = PivotQK.current
    if capture
      i = capture.cursor
      if PivotQK::LAYERS.includes?(i)
        capture.observe(encoder, q, k, tokens, config) { previous_def }
        return
      end
      capture.observe(encoder, q, k, tokens, config) { }
    end
    previous_def
  end
end
