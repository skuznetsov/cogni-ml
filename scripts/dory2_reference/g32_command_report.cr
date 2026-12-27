require "./g32_command_capture"
require "./g32_command_spans"

module Dory2Reference::G32::CommandReport
  def self.clock_ns(clock : Int32) : Int64
    raise "Clock unavailable" unless LibC.clock_gettime(clock, out stamp) == 0
    stamp.tv_sec.to_i64 * 1_000_000_000 + stamp.tv_nsec
  end

  def self.report(records : Array(ML::Metal::CommandTimeline), start_ns : Int64, stop_ns : Int64,
                  steps : Int32, gpu_seconds : Float64)
    spans = records.map do |t|
      raise "Incomplete command timeline" unless t.completion_status == 0 && t.gpu_timing_valid
      unless start_ns / 1e9 <= t.host_before_commit_s <= t.host_after_commit_s <= t.host_before_wait_s <= t.host_after_wait_s <= stop_ns / 1e9
        raise "Invalid command host boundaries"
      end
      {start_seconds: t.gpu_start_s, end_seconds: t.gpu_end_s}
    end
    stats = G32CommandSpans.summarize(spans, start_ns / 1e9, stop_ns / 1e9, steps)
    raise "Session GPU counter mismatch" unless (gpu_seconds - stats.sum_seconds).abs < 1e-6
    # Keep per-command bounds for checking submission lead time offline.
    commands = records.map do |t|
      {commit: t.host_before_commit_s, committed: t.host_after_commit_s,
       start: t.gpu_start_s, end: t.gpu_end_s,
       wait: t.host_before_wait_s, waited: t.host_after_wait_s,
       # Driver scheduling has its own bounds. Do not align it to GPU execution.
       schedule_seconds: t.kernel_timing_valid ? t.kernel_end_s - t.kernel_start_s : nil}
    end
    {union: stats.union_seconds, gap: stats.internal_gap_seconds, max_gap: stats.max_gap_seconds,
     leading: stats.leading_seconds, trailing: stats.trailing_seconds, overlap: stats.overlap_seconds,
     commands: commands}
  end
end
