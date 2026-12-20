# Offline single-process instrumentation. Preserve the exact gate and projected
# FFN inputs so a donor patch uses the production fused multiply-add kernel.
class WristTrace
  class_property current : WristTrace? = nil
  getter gates = [] of ML::MetalBuffer
  getter projections = [] of ML::MetalBuffer
  getter cursor = 0
  getter patch = [] of Int32
  getter? capturing = false
  COUNT = 256 * 4096

  def advance
    i = @cursor
    @cursor += 1
    i
  end

  def record(@capturing : Bool, @patch : Array(Int32), &)
    raise "nested FFN capture" if WristTrace.current
    @cursor = 0
    WristTrace.current = self
    begin
      result = yield
      raise "invalid trace length" unless @cursor > 0 && @cursor == @gates.size && @cursor == @projections.size
      result
    ensure
      WristTrace.current = nil
    end
  end

  def close
    @gates.each(&.release)
    @projections.each(&.release)
  end

  def compare(other : WristTrace)
    raise "different layer counts" unless @gates.size == other.gates.size
    @gates.map_with_index do |g, i|
      gate = g.contents.as(Float32*)
      alt_gate = other.gates[i].contents.as(Float32*)
      a = @projections[i].contents.as(Float32*)
      b = other.projections[i].contents.as(Float32*)
      energy = delta = palm = 0.0
      # Fixed distal-hand box on the 45-degree view. This only partitions
      # diagnostics, it never limits the model's input or output.
      256.times do |token|
        row = 0.0
        4096.times do |ch|
          j = token * 4096 + ch
          raise "unexpected change of time gate" unless gate[j] == alt_gate[j]
          x, y = gate[j].to_f64 * a[j], alt_gate[j].to_f64 * b[j]
          energy += (x * x + y * y) * 0.5
          row += (x - y) ** 2
        end
        delta += row
        palm += row if token % 16 >= 7 && (2..10).includes?(token // 16)
      end
      raise "invalid residual" unless energy.finite? && delta.finite? && energy > 0 && delta > 0
      {layer: i, relative_l2: Math.sqrt(delta / energy), rms: Math.sqrt(delta / COUNT), palm_fraction: palm / delta}
    end
  end
end

module ML::GGUF::QwenImage21MetalBlock
  private def self.encode_residual_gate_add(
    encoder : ML::Metal::ComputeEncoder,
    state : ML::MetalBuffer, gate : ML::MetalBuffer,
    projected : ML::MetalBuffer, output : ML::MetalBuffer,
    count : Int32,
  ) : Nil
    if trace = WristTrace.current
      raise "expected one cached 256-token target" unless count == WristTrace::COUNT
      # In multi-step trials only the t=1 pass receives a transplant.
      return previous_def if !trace.capturing? && trace.cursor == trace.gates.size
      i = trace.advance
      if trace.capturing?
        save_gate = allocate(count.to_i64 * 4, trace.gates)
        save_proj = allocate(count.to_i64 * 4, trace.projections)
        encode_copy_f32(encoder, gate, save_gate, count)
        encode_copy_f32(encoder, projected, save_proj, count)
      elsif trace.patch.includes?(i)
        return previous_def(encoder, state, trace.gates[i], trace.projections[i], output, count)
      end
    end
    previous_def
  end
end

module WristBench
  def trace(dest)
    folder = File.join(dest, "trace")
    output = File.join(folder, "result")
    Dir.mkdir(output)
    prep = {"up", "down", "hold"}.to_h do |name|
      {name, Q::QwenImage21ConditioningBundle.load(File.join(folder, name, "qwen_image21_conditioning.json"))}
    end
    src = prep["up"]
    prep.each_value do |c|
      raise "changed geometry" unless c.img_shapes == [StaticArray[1, 16, 16], StaticArray[1, 16, 16]]
      raise "noise changed" unless bytes(c.initial_target_latents) == bytes(src.initial_target_latents)
      raise "reference changed" unless bytes(c.reference_latents) == bytes(src.reference_latents)
      raise "layout changed" unless c.encoder_img_mask == src.encoder_img_mask && c.encoder_hidden_states_mask == src.encoder_hidden_states_mask
    end
    stacks = prep.transform_values { Q::QwenImage21MetalLayerStackBackend.new }
    taps = {"up" => WristTrace.new, "down" => WristTrace.new}
    active = Array.new(256, true)
    decoder = VAE::Decoder.new(ENV["QWEN_IMAGE21_MODEL_DIR"])
    model = Q::QwenImage21Weights.from_gguf(ENV["QWEN_IMAGE21_GGUF"])
    begin
      emit = ->(name : String, z : Array(Float32)) do
        File.write(File.join(output, name + ".f32"), bytes(z))
        save(output, name + ".png", decode(decoder, z))
        puts name
      end
      # A fresh prefix per directive. Never use the narrow presentation
      # mask for this test: the distal fingers must be able to move.
      prep.each do |name, c|
        z, t = trajectory(c, model, stacks[name], active, "free", 1.0_f32, 1)
        raise "missing directive prefix build" unless t[:cache_builds] == 1
        emit.call(name + "-1", z)
        if tap = taps[name]?
          replay, stats = tap.record(true, [] of Int32) do
            trajectory(c, model, stacks[name], active, "free", 1.0_f32, 1)
          end
          raise "tap disturbed output" unless stats[:cache_hits] == 1 && bytes(z) == bytes(replay)
        end
      end
      layers = taps["up"].compare(taps["down"])
      top = layers.sort_by { |l| -l[:rms] }.first(4).map(&.[:layer])
      low = layers.sort_by { |l| l[:rms] }.first(4).map(&.[:layer])
      File.write(File.join(output, "trace.json"), {top: top, low: low, layers: layers}.to_json)
      puts "top=#{top} low=#{low}"
      [["up", "up"], ["up", "down"], ["down", "up"]].each do |pair|
        donor, receiver = pair
        groups = donor == receiver ? {"self" => (0...layers.size).to_a} : {"top" => top, "low" => low}
        groups.each do |name, ids|
          patch, stats = taps[donor].record(false, ids) do
            trajectory(prep[receiver], model, stacks[receiver], active, "free", 1.0_f32, 1)
          end
          raise "invalid patch route" unless stats[:cache_hits] == 1
          if donor == receiver
            raise "self-patch changed output" unless bytes(patch) == bytes(read_latent(File.join(output, donor + "-1.f32")))
          end
          emit.call("#{receiver}-from-#{donor}-#{name}", patch)
          next if donor == receiver
          finish, stats4 = taps[donor].record(false, ids) do
            trajectory(prep[receiver], model, stacks[receiver], active, "free", 1.0_f32, 4)
          end
          raise "invalid follow-up route" unless stats4[:cache_hits] == 4
          emit.call("#{receiver}-from-#{donor}-#{name}-4", finish)
        end
      end
      taps.each_value(&.close)
      taps.clear
      prep.each do |name, c|
        z, t = trajectory(c, model, stacks[name], active, "free", 1.0_f32, 4)
        raise "missed prefix" unless t[:cache_hits] == 4
        emit.call(name + "-4", z)
      end
    ensure
      taps.each_value(&.close)
      stacks.each_value(&.close)
      model.close
    end
  end
end
