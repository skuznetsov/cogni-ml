# Device sampleTimestamps pairs CPU nanoseconds with device-specific GPU
# ticks. Check the scale against uptime bracketing both calls, independently
# of the command durations that we want to explain.
module Dory2Reference::G32::StageClock
  record Anchor, cpu : UInt64, gpu : UInt64, before_ns : Int64, after_ns : Int64

  def self.ns_per_tick(first : Anchor, last : Anchor) : Float64
    unless 0 < first.cpu < last.cpu && 0 < first.gpu < last.gpu &&
           0 < first.before_ns <= first.after_ns < last.before_ns <= last.after_ns
      raise ArgumentError.new("invalid Metal clock anchors")
    end
    cpu_ns = (last.cpu - first.cpu).to_f64
    min_ns = last.before_ns - first.after_ns
    max_ns = last.after_ns - first.before_ns
    # Allow rounding and bounded skew between uptime and the device API.
    skew = Math.max(10_000.0, max_ns * 0.001)
    unless min_ns - skew <= cpu_ns <= max_ns + skew
      raise ArgumentError.new("Metal CPU timestamps disagree with uptime")
    end
    cpu_ns / (last.gpu - first.gpu)
  end

  def self.check_duration!(ticks : UInt64, scale : Float64, command_seconds : Float64) : Nil
    # The serial passes must fit in their own command. Account for clock
    # rounding, never normalize sampled intervals to match the parent.
    ns = ticks * scale
    unless ns.finite? && ns > 0 && command_seconds.finite? && command_seconds > 0 &&
           ns <= command_seconds * 1e9 + 10_000
      raise ArgumentError.new("invalid sampled duration for GPU command")
    end
  end
end
