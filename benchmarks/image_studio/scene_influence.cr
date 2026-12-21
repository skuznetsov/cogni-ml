# Only required by the offline influence exporter. The intervention overwrites
# one row of the target residual stream, never the cached text prefix or weights.
class SceneInfluence
  TOKENS =  256
  DIM    = 4096
  COUNT  = TOKENS * DIM
  TAPS   = {"H3", "A3", "H4", "H7", "H11"}

  class_property active : SceneInfluence? = nil
  getter layer = -1
  getter row : ML::MetalBuffer?
  getter source : Int32

  def initialize(@source = 0, replacement : Array(Float32)? = nil)
    raise "invalid token" unless 0 <= @source < TOKENS
    @buffers = {} of String => ML::MetalBuffer
    if replacement
      raise "invalid intervention" unless replacement.size == DIM && replacement.all?(&.finite?)
      buf = ML::MetalBuffer.new(DIM.to_i64 * 4, ML::StorageMode::Shared)
      buf.contents.as(Float32*).copy_from(replacement.to_unsafe, DIM)
      @row = buf
    end
  end

  def advance(tokens, dim)
    raise "expected a cached image-only forward" unless {tokens, dim} == {TOKENS, DIM}
    @layer += 1
  end

  def buffer(name)
    raise "duplicate tap" if @buffers.has_key?(name)
    @buffers[name] = ML::MetalBuffer.new(COUNT.to_i64 * 4, ML::StorageMode::Shared)
  end

  def capture(&)
    raise "nested or reused capture" if SceneInfluence.active || @layer != -1
    SceneInfluence.active = self
    begin
      yield
      raise "unexpected capture depth" unless @layer == 10 && @buffers.keys.sort == TAPS.to_a.sort
      snapshots = {} of String => Array(Float32)
      @buffers.each do |name, buf|
        values = Array(Float32).new(COUNT, 0_f32)
        values.to_unsafe.copy_from(buf.contents.as(Float32*), COUNT)
        raise "non-finite tap" unless values.all?(&.finite?)
        snapshots[name] = values
      end
      snapshots
    ensure
      SceneInfluence.active = nil
      @buffers.each_value(&.release)
      @row.try(&.release)
    end
  end
end

module ML::GGUF::QwenImage21MetalBlock
  private def self.encode_layernorm_modulate_gate(
    encoder : ML::Metal::ComputeEncoder,
    input : ML::MetalBuffer, modulation : ML::MetalBuffer,
    normalized : ML::MetalBuffer, gate : ML::MetalBuffer,
    tokens : Int32, dim : Int32, eps : Float32,
  ) : Nil
    if trace = SceneInfluence.active
      trace.advance(tokens, dim)
      if trace.layer == 3
        if row = trace.row
          encode_copy_f32(encoder, row, input, dim, destination_offset: trace.source * dim)
        end
        encode_copy_f32(encoder, input, trace.buffer("H3"), SceneInfluence::COUNT)
      end
    end
    previous_def
  end

  private def self.encode_residual_layernorm_modulate_gate(
    encoder : ML::Metal::ComputeEncoder,
    hidden : ML::MetalBuffer, projected : ML::MetalBuffer,
    gate1 : ML::MetalBuffer, modulation : ML::MetalBuffer,
    state : ML::MetalBuffer, normalized : ML::MetalBuffer,
    gate2 : ML::MetalBuffer, tokens : Int32, dim : Int32, eps : Float32,
  ) : Nil
    if (trace = SceneInfluence.active) && trace.layer == 3
      encode_copy_f32(encoder, projected, trace.buffer("A3"), SceneInfluence::COUNT)
    end
    previous_def
  end

  private def self.encode_residual_gate_add(
    encoder : ML::Metal::ComputeEncoder,
    state : ML::MetalBuffer, gate : ML::MetalBuffer,
    projected : ML::MetalBuffer, output : ML::MetalBuffer,
    count : Int32,
  ) : Nil
    previous_def
    if (trace = SceneInfluence.active) && {3, 6, 10}.includes?(trace.layer)
      raise "invalid residual extent" unless count == SceneInfluence::COUNT
      encode_copy_f32(encoder, output, trace.buffer("H#{trace.layer + 1}"), count)
    end
  end
end
