# Benchmark-only capture of target Q/K around RMS normalization and RoPE.
class PivotQK
  class Stop < Exception
  end

  LAYERS = [3, 10, 18, 28]
  COUNT  = 256 * 4096
  class_property current : PivotQK? = nil
  getter cursor = 0
  getter buffers = {} of Tuple(Int32, String) => ML::MetalBuffer
  getter stop_blocks : Int32?
  getter stopped = false

  def initialize(@layers : Array(Int32) = LAYERS, @stop_blocks : Int32? = nil, @query_only : Bool = false)
    raise "invalid capture layers" if @layers.empty? || @layers != @layers.sort || @layers.uniq != @layers
    raise "query-only capture needs a terminal stop" if @query_only && (@layers.size != 1 || @stop_blocks != @layers.last + 1)
    if n = @stop_blocks
      raise "invalid stop depth" unless n > @layers.last && n <= 32
    end
  end

  def includes?(layer : Int32) : Bool
    @layers.includes?(layer)
  end

  def capture(&)
    raise "nested capture" if PivotQK.current
    raise "capture cannot be reused" if @stopped || !@buffers.empty?
    @cursor = 0
    PivotQK.current = self
    begin
      result = begin
        yield
      rescue Stop
        raise "unexpected stop" unless @stop_blocks && @stopped
        nil
      end
      raise "stop not exercised" if @stop_blocks && !@stopped
      kinds = @query_only ? ["q"] : ["q", "k", "qr", "kr"]
      raise "missing layers" unless @layers.all? { |i| kinds.all? { |s| @buffers.has_key?({i, s}) } } && @cursor > @layers.last
      result
    ensure
      PivotQK.current = nil
    end
  end

  def stop!(probe, command, encoder)
    raise "profiling prevents early stop" if probe || ENV["QWEN_IMAGE21_PROFILE"]? == "1" || ENV["QWEN_IMAGE21_PROFILE"]? == "phases"
    # Copies and all preceding kernels must complete before stack buffers unwind.
    encoder.end_encoding
    command.commit
    command.wait
    @stopped = true
    raise Stop.new
  end

  def observe(encoder, q, k, tokens, config, &)
    i = @cursor
    @cursor += 1
    return unless includes?(i)
    raise "unexpected target shape" unless tokens == 256 && config.heads * config.head_dim == 4096
    save(encoder, i, "q", q)
    return true if @query_only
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
  private def self.phase_boundary(
    probe : QwenImage21MetalPhaseRecorder?,
    command : ML::Metal::CommandBuffer, encoder : ML::Metal::ComputeEncoder,
    phase : String,
  ) : {ML::Metal::CommandBuffer, ML::Metal::ComputeEncoder}
    if phase == "rope" && (capture = PivotQK.current) && capture.stop_blocks == capture.cursor
      capture.stop!(probe, command, encoder)
    end
    previous_def
  end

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
      if capture.includes?(i)
        capture.observe(encoder, q, k, tokens, config) { previous_def }
        return
      end
      capture.observe(encoder, q, k, tokens, config) { }
    end
    previous_def
  end
end
