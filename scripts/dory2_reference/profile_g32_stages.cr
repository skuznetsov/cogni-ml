# One model and one sampling granularity per process. The uninstrumented
# warmup is a parity oracle. Rank throughput only with profile_g32_commands.
require "./g32_trial"
require "./g32_command_report"
require "./g32_stage_capture"
require "./g32_stage_clock"

private alias DoryMetal = ML::Dory2::Metal
private alias G32 = Dory2Reference::G32
private alias Timing = Dory2Reference::G32::CommandReport
private alias StageClock = Dory2Reference::G32::StageClock

lib DoryStageClock
  fun sample = dory_profile_clock(device : Void*, cpu : UInt64*, gpu : UInt64*) : Void
end

private def anchor
  before = Timing.clock_ns(LibC::CLOCK_UPTIME_RAW)
  DoryStageClock.sample(MetalDeviceFFI.get_device, out cpu, out gpu)
  StageClock::Anchor.new(cpu, gpu, before, Timing.clock_ns(LibC::CLOCK_UPTIME_RAW))
end

private def stage_report(rows, commands, layout, grouped, selected, decoder, left, right)
  scale = StageClock.ns_per_tick(left, right)
  raise "Stage/command count mismatch" unless rows.size == commands.size
  plans = [] of Array(Tuple(String, Int32, String, Int32))
  totals = Hash(String, UInt64).new(0_u64)
  calls = Hash(String, Int64).new(0_i64)
  samples = rows.map_with_index do |passes, i|
    G32::StageLabels.validate!(passes, layout, grouped, selected, decoder: decoder)
    t = commands[i]
    if i > 0 && t.host_after_commit_s > commands[i - 1].host_before_wait_s
      raise "Lost queued decode lookahead"
    end
    ticks = passes.map(&.[:ticks])
    StageClock.check_duration!(ticks.sum, scale, t.gpu_end_s - t.gpu_start_s)
    signature = passes.map do |p|
      totals[p[:stage]] += p[:ticks]
      calls[p[:stage]] += p[:calls]
      {p[:stage], p[:layer], p[:pipeline], p[:calls]}
    end
    # Different decode positions can choose different attention kernels.
    index = plans.index(signature) || begin
      plans << signature
      plans.size - 1
    end
    {plan: index, ticks: ticks}
  end
  summary = totals.to_h do |name, ticks|
    {name, {calls: calls[name], ms_per_step: ticks * scale / 1e6 / rows.size}}
  end
  {anchors: [left, right].map { |a| {cpu: a.cpu, gpu: a.gpu, before_ns: a.before_ns, after_ns: a.after_ns} },
   ns_per_tick: scale, stage_ticks: totals, summary: summary, plans: plans, samples: samples}
end

abort "Usage: profile_g32_stages TRIAL_DIR PROMPT.ids STEPS REPS REST_MS base|stripe|six|transition grouped|fine" unless ARGV.size == 7
dir, path, step_arg, rep_arg, rest_arg, mode, granularity = ARGV
steps, reps, rest = step_arg.to_i, rep_arg.to_i, rest_arg.to_i
prompt = File.read(path).strip.split(/[\s,]+/).map(&.to_i)
abort "Invalid profile variant" unless mode.in?("base", "stripe", "six", "transition") && granularity.in?("grouped", "fine")
abort "Invalid decode inputs" unless steps.in?(1..511) && reps > 0 && rest >= 0 &&
                                     !prompt.empty? && prompt.size + steps <= 512 && prompt.all?(&.in?(0...131072))
grouped = granularity == "grouped"
selected = G32::Manifest.new(dir).selected unless mode == "base"
lease = ML::Metal::ProcessLease.acquire
begin
  owner = DoryMetal::Weights.new(ENV["DORY2_Q4_GGUF"])
  owner.install_trial(dir, mode) if selected
  session = DoryMetal::QueuedSession.new(owner, 2, 512)
  reference = nil
  (0..reps).each do |rep|
    capture = G32::StageCapture.new(steps, grouped) if rep > 0
    begin
      commands = G32::CommandCapture.new(steps)
      if rep > 0
        sleep rest.milliseconds
        if guard = ENV["DORY2_G32_GUARD"]?
          STDOUT.flush
          raise "GPU preflight failed" unless Process.run("python3", ["-B", guard], output: STDOUT, error: STDERR).success?
        end
      end
      session.reset
      first = session.append(prompt)
      before = session.gpu_seconds
      left = anchor if capture
      start = Timing.clock_ns(LibC::CLOCK_MONOTONIC_RAW)
      host_start = Timing.clock_ns(LibC::CLOCK_UPTIME_RAW)
      ids = if capture
              commands.run { capture.run { session.greedy(steps + 1) } }
            else
              session.greedy(steps + 1)
            end
      host_end = Timing.clock_ns(LibC::CLOCK_UPTIME_RAW)
      stop = Timing.clock_ns(LibC::CLOCK_MONOTONIC_RAW)
      right = anchor if capture
      gpu = session.gpu_seconds - before
      raise "Inconsistent clocks" unless ((stop - start) - (host_end - host_start)).in?(0..100_000)
      raise "Unexpected stop or position" unless ids.size == steps + 1 && ids.first == first &&
                                                 session.position == prompt.size + steps && ids.none?(&.in?(2, 11))
      owner.check_visits!(session.position, prompt.size)
      logits = session.logits
      raise "Invalid logits" unless logits.size == 131072 && logits.all?(&.finite?) && logits[ids.last] == logits.max
      bytes = Slice.new(logits.to_unsafe, logits.size).to_unsafe_bytes
      if ref = reference
        raise "Sampled decode diverged from warmup" unless ref[0] == ids && ref[1] == bytes
      else
        raise "Missing warmup" unless rep == 0
        reference = {ids, bytes.dup}
      end
      if capture
        profile = Timing.report(commands.timelines, host_start, host_end, steps, gpu)
        stages = stage_report(capture.resolve, commands.timelines, session.layout, grouped, selected, selected ? mode : "stripe", left.not_nil!, right.not_nil!)
      end
      puts({rep: rep, g32_read_ahead: mode.in?("six", "transition") && Dory2Reference::G32::Sources::READ_AHEAD,
            g32_six_lag: mode == "six" && {{ flag?(:dory2_six_lag) }},
            g32_six_direct: mode == "six" && {{ flag?(:dory2_six_direct) }},
            g32_packed_dot: mode == "six" && {{ flag?(:dory2_packed_g32) }},
            unpack: DoryMetal::DecodeUnpack::MODES, gdp_decode_threads: DoryMetal::Ops::GDP_DECODE_THREADS,
            gdp_mixed_threads: DoryMetal::Ops::GDP_MIXED_THREADS,
            g32_six_trio: mode == "six" && {{ flag?(:dory2_six_trio) }},
            up_decode_threads: DoryMetal::Ops::UP_DECODE_THREADS,
            decode_payload: owner.decode_payload(session.layout),
            arm: mode, granularity: granularity, steps: steps, start_ns: start, end_ns: stop,
            uptime_start_ns: host_start, uptime_end_ns: host_end, gpu_seconds: gpu, ids: ids,
            logits_sha256: Digest::SHA256.hexdigest(bytes), profile: profile, stages: stages}.to_json)
      STDOUT.flush
    ensure
      capture.try(&.close)
    end
  end
ensure
  session.try(&.close)
  owner.try(&.close)
  lease.close
end
