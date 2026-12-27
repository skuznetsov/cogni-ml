# Offline accounting for Metal command-buffer GPU timestamps in host-clock seconds.
module G32CommandSpans
  # Metal reports zero for unavailable GPU timestamps. Permit only tiny clock
  # rounding at the host interval edges, and clamp it before accounting.
  EDGE_TOLERANCE_SECONDS = 1e-6

  struct Summary
    getter union_seconds : Float64
    getter internal_gap_seconds : Float64
    getter leading_seconds : Float64
    getter trailing_seconds : Float64
    getter envelope_seconds : Float64
    getter max_gap_seconds : Float64
    # Multiplicity-weighted excess: sum of command durations minus their union.
    getter overlap_seconds : Float64
    getter sum_seconds : Float64

    def initialize(@union_seconds, @internal_gap_seconds, @leading_seconds,
                   @trailing_seconds, @envelope_seconds, @max_gap_seconds,
                   @overlap_seconds, @sum_seconds)
    end
  end

  # Each span supplies start_seconds and end_seconds. Missing, zero, reversed,
  # nonfinite, or materially out-of-host timestamps invalidate the whole run.
  def self.summarize(spans, host_start_seconds : Float64, host_end_seconds : Float64,
                     expected_count : Int32) : Summary
    unless expected_count > 0 && spans.size == expected_count
      raise ArgumentError.new("expected a positive, exact command count")
    end
    unless host_start_seconds.finite? && host_end_seconds.finite? &&
           host_start_seconds >= 0 && host_end_seconds > host_start_seconds
      raise ArgumentError.new("invalid host interval")
    end

    intervals = [] of Tuple(Float64, Float64)
    sum = 0.0
    spans.each do |span|
      start_time = span[:start_seconds]
      end_time = span[:end_seconds]
      unless start_time && end_time && start_time.finite? && end_time.finite? &&
             start_time > 0 && end_time > start_time
        raise ArgumentError.new("invalid GPU command timestamps")
      end
      if start_time < host_start_seconds - EDGE_TOLERANCE_SECONDS ||
         end_time > host_end_seconds + EDGE_TOLERANCE_SECONDS
        raise ArgumentError.new("GPU command timestamps outside host interval")
      end
      start_time = Math.max(start_time, host_start_seconds)
      end_time = Math.min(end_time, host_end_seconds)
      unless end_time > start_time
        raise ArgumentError.new("GPU command has no duration inside host interval")
      end
      intervals << {start_time, end_time}
      sum += end_time - start_time
    end
    raise ArgumentError.new("nonfinite duration sum") unless sum.finite?

    intervals.sort_by! { |interval| interval[0] }
    first_start = intervals.first[0]
    current_start, current_end = intervals.first
    union = 0.0
    gaps = 0.0
    max_gap = 0.0
    intervals.each_with_index do |interval, index|
      next if index == 0
      start_time, end_time = interval
      if start_time > current_end
        union += current_end - current_start
        gap = start_time - current_end
        gaps += gap
        max_gap = Math.max(max_gap, gap)
        current_start, current_end = start_time, end_time
      else
        current_end = Math.max(current_end, end_time)
      end
    end
    union += current_end - current_start
    Summary.new(union, gaps, first_start - host_start_seconds,
      host_end_seconds - current_end, current_end - first_start, max_gap,
      Math.max(0.0, sum - union), sum)
  end
end
