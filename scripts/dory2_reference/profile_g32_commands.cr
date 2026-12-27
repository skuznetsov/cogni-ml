# Standalone two-pass decode profiler. Keep the production queue and waits.
# "plain" is the same Stripe session with timeline collection disabled.
require "./g32_trial"
require "./g32_command_capture"
require "./g32_command_spans"

private alias DoryMetal = ML::Dory2::Metal

private def clock_ns(clock : Int32) : Int64
  raise "Clock unavailable" unless LibC.clock_gettime(clock, out stamp) == 0
  stamp.tv_sec.to_i64 * 1_000_000_000 + stamp.tv_nsec
end

private def report(records : Array(ML::Metal::CommandTimeline), start_ns : Int64, stop_ns : Int64,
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

abort "Usage: profile_g32_commands TRIAL_DIR PROMPT.ids STEPS REPS REST_MS MODES forward|reverse" unless ARGV.size == 7
dir, path, step_arg, rep_arg, rest_arg, arms, order = ARGV
steps, reps, rest = step_arg.to_i, rep_arg.to_i, rest_arg.to_i
prompt = File.read(path).strip.split(/[\s,]+/).map(&.to_i)
modes = arms.split(',')
abort "Invalid modes or order" unless modes.uniq == modes && modes.all?(&.in?("stripe", "dense", "mantissa", "base", "plain")) &&
                                      order.in?("forward", "reverse")
abort "Invalid decode inputs" unless steps.in?(1..511) && reps > 0 && rest >= 0 &&
                                     !prompt.empty? && prompt.size + steps <= 512 && prompt.all?(&.in?(0...131072))

lease = ML::Metal::ProcessLease.acquire
owners = {} of String => DoryMetal::Weights
sessions = {} of String => DoryMetal::QueuedSession
begin
  modes.map { |arm| arm == "plain" ? "stripe" : arm }.uniq.each do |mode|
    owner = DoryMetal::Weights.new(ENV["DORY2_Q4_GGUF"])
    owners[mode] = owner
    owner.install_trial(dir, mode) unless mode == "base"
    sessions[mode] = DoryMetal::QueuedSession.new(owner, 2, 512)
  end
  references = {} of String => Tuple(Array(Int32), Bytes)
  (0..reps).each do |rep|
    rotation = modes.rotate(rep % modes.size)
    rotation = rotation.reverse if order == "reverse"
    rotation.each do |arm|
      mode = arm == "plain" ? "stripe" : arm
      session = sessions[mode]
      if rep > 0
        sleep rest.milliseconds
        if guard = ENV["DORY2_G32_GUARD"]?
          STDOUT.flush
          raise "GPU preflight failed" unless Process.run("python3", ["-B", guard], output: STDOUT, error: STDERR).success?
        end
      end
      session.reset
      first = session.append(prompt)
      capture = (rep > 0 && arm != "plain") ? Dory2Reference::G32::CommandCapture.new(steps) : nil
      before = session.gpu_seconds
      # powermetrics uses raw monotonic time. GPU stamps use raw uptime.
      # Bracket greedy in both domains and never subtract their epochs.
      start = clock_ns(LibC::CLOCK_MONOTONIC_RAW)
      host_start = clock_ns(LibC::CLOCK_UPTIME_RAW)
      ids = capture ? capture.run { session.greedy(steps + 1) } : session.greedy(steps + 1)
      host_end = clock_ns(LibC::CLOCK_UPTIME_RAW)
      stop = clock_ns(LibC::CLOCK_MONOTONIC_RAW)
      gpu = session.gpu_seconds - before
      raise "Inconsistent clocks" unless ((stop - start) - (host_end - host_start)).in?(0..100_000)
      raise "Unexpected stop or position" unless ids.size == steps + 1 && ids.first == first &&
                                                 session.position == prompt.size + steps && ids.none?(&.in?(2, 11))
      owners[mode].check_visits!(session.position, prompt.size)
      logits = session.logits
      raise "Invalid logits" unless logits.size == 131072 && logits.all?(&.finite?) && logits[ids.last] == logits.max
      bytes = Slice.new(logits.to_unsafe, logits.size).to_unsafe_bytes
      # All G32 layouts must match each other and the uninstrumented warmup.
      key = mode == "base" ? "base" : "g32"
      if ref = references[key]?
        raise "Decode parity failed for #{arm}" unless ref[0] == ids && ref[1] == bytes
      else
        raise "Missing warmup" unless rep == 0
        references[key] = {ids, bytes.dup}
      end
      profile = capture.try { |active| report(active.timelines, host_start, host_end, steps, gpu) }
      puts({rep: rep, arm: arm, steps: steps, start_ns: start, end_ns: stop, uptime_start_ns: host_start,
            uptime_end_ns: host_end, gpu_seconds: gpu, ids: ids, logits_sha256: Digest::SHA256.hexdigest(bytes),
            profile: profile}.to_json)
      STDOUT.flush
    end
  end
ensure
  sessions.each_value(&.close)
  owners.each_value(&.close)
  lease.close
end
