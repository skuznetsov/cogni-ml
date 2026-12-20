# Offline 256px Qwen edit experiment. The mask is a latent constraint,
# independent of the separate coverage used for presenting the final patch.
module WristFlow
  extend self

  def support(mask : Bytes)
    raise ArgumentError.new("expected a 256px mask") unless mask.size == 256 * 256
    active = Array(Bool).new(256, false)
    mask.each_with_index do |v, i|
      active[(i // 4096) * 16 + (i % 256) // 16] = true if v > 0
    end
    raise ArgumentError.new("empty support") unless active.any?
    active
  end

  def indices(side : Int32, active : Array(Bool))
    raise ArgumentError.new("invalid geometry") unless side.in?({6, 8, 16}) && active.size == 256
    offset = (16 - side) // 2
    ids = Array(Int32).new(side * side) { |i| (i // side + offset) * 16 + i % side + offset }
    unless ids.count { |i| active[i] } == active.count(true)
      raise ArgumentError.new("compact target misses editable tokens")
    end
    ids
  end

  def run(source : Array(Float32), noise : Array(Float32), active : Array(Bool),
          side : Int32, clamp : Bool, strength : Float32, steps : Int32, &)
    unless source.size == 256 * 64 && noise.size == source.size && strength.in?(0.0_f32..1.0_f32) &&
           steps.in?(1..4) && (clamp || side == 16)
      raise ArgumentError.new("unsupported wrist trajectory")
    end
    ids = indices(side, active)
    start = Array(Float32).new(ids.size * 64) { |i| source[ids[i // 64] * 64 + i % 64] }
    eps = Array(Float32).new(start.size) { |i| noise[ids[i // 64] * 64 + i % 64] }
    # All strategies start at the same noise level, including the one-step control.
    state = Array(Float32).new(start.size) { |i| (1 - strength) * start[i] + strength * eps[i] }
    steps.times do |step|
      t = strength * (steps - step) / steps
      next_t = strength * (steps - step - 1) / steps
      velocity = yield state, t
      raise "invalid velocity" unless velocity.size == state.size && velocity.all?(&.finite?)
      state.size.times do |i|
        if clamp && !active[ids[i // 64]]
          # Reinject the source at the next sigma, using the same noise realization.
          state[i] = next_t == 0 ? start[i] : (1 - next_t) * start[i] + next_t * eps[i]
        else
          state[i] += (next_t - t) * velocity[i]
        end
      end
    end
    result = source.dup
    state.each_with_index { |v, i| result[ids[i // 64] * 64 + i % 64] = v }
    raise "invalid output" unless result.all?(&.finite?)
    result
  end
end
