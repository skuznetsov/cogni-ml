# Offline FFN measurements for the fixed-noise wrist draft experiment.
# Capture only the selected target rows after the text prefix is cached.
class DraftFFN
  LAYERS = [15, 28, 29, 30]
  COUNT  = 256 * 4096
  class_property current : DraftFFN? = nil
  getter cursor = 0
  getter gates = {} of Int32 => ML::MetalBuffer
  getter projections = {} of Int32 => ML::MetalBuffer

  def capture(&)
    raise "nested capture" if DraftFFN.current
    @cursor = 0
    DraftFFN.current = self
    begin
      result = yield
      raise "missing FFN layers" unless LAYERS.all? { |i| @gates.has_key?(i) } && @cursor > LAYERS.last
      result
    ensure
      DraftFFN.current = nil
    end
  end

  def observe(encoder, gate, projected, count)
    i = @cursor
    @cursor += 1
    return unless LAYERS.includes?(i)
    raise "unexpected target extent" unless count == COUNT
    raise "capture already populated" if @gates.has_key?(i)
    @gates[i] = ML::MetalBuffer.new(count.to_i64 * 4, ML::StorageMode::Shared)
    @projections[i] = ML::MetalBuffer.new(count.to_i64 * 4, ML::StorageMode::Shared)
    ML::GGUF::QwenImage21MetalBlock.copy_draft_buffer(encoder, gate, @gates[i], count)
    ML::GGUF::QwenImage21MetalBlock.copy_draft_buffer(encoder, projected, @projections[i], count)
  end

  def delta(zero : DraftFFN, layer : Int32) : Array(Float32)
    g = @gates[layer].contents.as(Float32*)
    p = @projections[layer].contents.as(Float32*)
    zg = zero.gates[layer].contents.as(Float32*)
    zp = zero.projections[layer].contents.as(Float32*)
    Array(Float32).new(256 * 64) do |i|
      sum = 0.0
      64.times do |k|
        j = (i // 64) * 4096 + (i % 64) * 64 + k
        sum += g[j].to_f64 * p[j].to_f64 - zg[j].to_f64 * zp[j].to_f64
      end
      value = (sum / 64).to_f32
      raise "non-finite delta" unless value.finite?
      value
    end
  end

  def close
    @gates.each_value(&.release)
    @projections.each_value(&.release)
    @gates.clear
    @projections.clear
  end
end

module ML::GGUF::QwenImage21MetalBlock
  def self.copy_draft_buffer(encoder : ML::Metal::ComputeEncoder, src : ML::MetalBuffer, dst : ML::MetalBuffer, count : Int32)
    encode_copy_f32(encoder, src, dst, count)
  end

  private def self.encode_residual_gate_add(
    encoder : ML::Metal::ComputeEncoder,
    state : ML::MetalBuffer, gate : ML::MetalBuffer,
    projected : ML::MetalBuffer, output : ML::MetalBuffer,
    count : Int32,
  ) : Nil
    DraftFFN.current.try(&.observe(encoder, gate, projected, count))
    previous_def
  end
end
