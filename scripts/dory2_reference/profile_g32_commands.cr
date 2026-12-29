# Standalone two-pass decode profiler. Keep the production queue and waits.
# "plain" is the same Stripe session with timeline collection disabled.
require "./g32_trial"
require "./gdp_v_trial"
require "./g32_command_report"

private alias Timing = Dory2Reference::G32::CommandReport
private alias DoryMetal = ML::Dory2::Metal

abort "Usage: profile_g32_commands TRIAL_DIR PROMPT.ids STEPS REPS REST_MS MODES forward|reverse [GDP_V_DIR]" unless ARGV.size.in?(7..8)
dir, path, step_arg, rep_arg, rest_arg, arms, order = ARGV
steps, reps, rest = step_arg.to_i, rep_arg.to_i, rest_arg.to_i
prompt = File.read(path).strip.split(/[\s,]+/).map(&.to_i)
modes = arms.split(',')
abort "GDP V requires an isolated six session" if ARGV[7]? && modes != ["six"]
abort "Invalid modes or order" unless modes.uniq == modes && modes.all?(&.in?("stripe", "six", "transition", "palette", "dense", "mantissa", "base", "plain")) &&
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
    owner.install_gdp_v_trial(ARGV[7]) if ARGV[7]?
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
      start = Timing.clock_ns(LibC::CLOCK_MONOTONIC_RAW)
      host_start = Timing.clock_ns(LibC::CLOCK_UPTIME_RAW)
      ids = capture ? capture.run { session.greedy(steps + 1) } : session.greedy(steps + 1)
      host_end = Timing.clock_ns(LibC::CLOCK_UPTIME_RAW)
      stop = Timing.clock_ns(LibC::CLOCK_MONOTONIC_RAW)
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
      profile = capture.try { |active| Timing.report(active.timelines, host_start, host_end, steps, gpu) }
      puts({rep: rep, g32_read_ahead: mode.in?("six", "transition") && Dory2Reference::G32::Sources::READ_AHEAD,
            g32_six_lag: mode == "six" && {{ flag?(:dory2_six_lag) }},
            g32_six_direct: mode == "six" && {{ flag?(:dory2_six_direct) }},
            g32_packed_dot: mode == "six" && {{ flag?(:dory2_packed_g32) }},
            unpack: DoryMetal::DecodeUnpack::MODES, gdp_decode_threads: DoryMetal::Ops::GDP_DECODE_THREADS,
            gdp_mixed_threads: DoryMetal::Ops::GDP_MIXED_THREADS,
            g32_six_trio: mode == "six" && {{ flag?(:dory2_six_trio) }},
            up_decode_threads: DoryMetal::Ops::UP_DECODE_THREADS,
            decode_payload: owners[mode].decode_payload(session.layout),
            arm: arm, steps: steps, start_ns: start, end_ns: stop, uptime_start_ns: host_start,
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
