# Time free greedy Dory2 decode after one real prefill.
# Usage: profile_p8_decode MODEL.gguf CODE.ids dense|p8 [STEPS=128] [REPS=3] [HOT=1024] [PROTECT=2] [IDLE_HOOK [WIDE_FROM_COLD_ROWS]]
# CODE.ids contains comma-separated token IDs. The optional executable hook
# runs before every timed window and must exit successfully. P8 uses refined
# GPU packing and retains the last HOT prompt rows in FP16.
require "../../src/ml/models/dory2/metal/p8_session"
require "../../src/ml/metal/process_lease"

private alias Dory = ML::Dory2::Metal
private VOCAB = 131072

private def argument(index : Int32, default : Int32) : Int32
  return default if index >= ARGV.size
  ARGV[index].to_i? || raise ArgumentError.new("Invalid integer argument #{index + 1}")
end

private def raw_ms : Float64
  raise "clock_gettime failed" unless LibC.clock_gettime(LibC::CLOCK_MONOTONIC_RAW, out stamp) == 0
  stamp.tv_sec.to_f64 * 1000.0 + stamp.tv_nsec.to_f64 / 1_000_000.0
end

# Check the entire saved output row independently of the GPU argmax.
private def check_head(session : Dory::P8Session, expected : Int32) : Nil
  logits = session.logits
  raise "Unexpected logit width" unless logits.size == VOCAB
  best = 0
  logits.each_with_index do |value, index|
    raise "Nonfinite logit #{index}" unless value.finite?
    best = index if value > logits[best]
  end
  raise "Prompt argmax mismatch: #{expected} != #{best}" unless expected == best
end

private def profile(session : Dory::P8Session, phase : String, seed : Int32,
                    steps : Int32, reps : Int32, hook : String?) : Nil
  prefix = session.position
  reference = nil.as(Array(Int32)?)
  reps.times do |rep|
    raise "Restored prefix position changed" unless session.position == prefix
    check_head(session, seed)
    # Checkpoint preserves all recurrent GDP state, history and logits.
    # Decode only writes KV after the saved frontier.
    session.save_checkpoint
    if hook
      raise "Idle hook failed" unless Process.run(hook, output: STDOUT, error: STDERR).success?
    end
    outputs = Array(Int32).new(steps, 0)
    token = seed
    start = raw_ms
    steps.times do |index|
      token = session.append([token])
      outputs[index] = token
    end
    finish = raw_ms
    raise "Decode position changed" unless session.position == prefix + steps
    checksum = 0_u64
    outputs.each { |id| checksum = (checksum &* 1000003_u64) ^ id.to_u64 }
    if previous = reference
      raise "Free-greedy output differs across repetitions" unless outputs == previous
    else
      reference = outputs
    end
    puts "sample phase=#{phase} size=#{prefix} rows=1 rep=#{rep + 1} calls=#{steps} start_ms=#{start} end_ms=#{finish} wall_ms=#{finish - start} checksum=#{checksum}"
    # The seed is the prompt's greedy successor. Each listed ID is the
    # result of consuming the preceding ID in one full decode call.
    puts "output rep=#{rep + 1} seed=#{seed} ids=#{outputs.join(',')} checksum=#{checksum}"
    session.restore_checkpoint
  end
end

abort "Usage: profile_p8_decode MODEL.gguf CODE.ids dense|p8 [STEPS=128] [REPS=3] [HOT=1024] [PROTECT=2] [IDLE_HOOK [WIDE_FROM_COLD_ROWS]]" unless ARGV.size.in?(3..9)

begin
  phase = ARGV[2]
  raise ArgumentError.new("Expected dense or p8") unless phase.in?("dense", "p8")
  steps = argument(3, 128)
  reps = argument(4, 3)
  hot = argument(5, 1024)
  protect = argument(6, 2)
  hook = ARGV[7]?
  cutoff = argument(8, 0) if ARGV[8]?
  if cutoff && (phase != "p8" || !cutoff.in?(1...Dory::Session::MAX_CONTEXT))
    raise ArgumentError.new("Invalid P8 wide prefix cutoff")
  end
  if path = hook
    raise ArgumentError.new("Hook must be an absolute executable file") unless path.starts_with?("/") && File.file?(path) && File::Info.executable?(path)
  end
  raise ArgumentError.new("STEPS and REPS must be positive") unless steps > 0 && reps > 0
  ids = File.read(ARGV[1]).strip.split(',').map do |part|
    part.strip.to_i? || raise ArgumentError.new("Invalid token ID")
  end
  unless !ids.empty? && ids.all? { |id| id.in?(0...VOCAB) }
    raise ArgumentError.new("Expected token IDs in 0...#{VOCAB}")
  end
  unless ids.size.to_i64 + steps <= Dory::Session::MAX_CONTEXT
    raise ArgumentError.new("Prompt plus decode exceeds native context bounds")
  end
  if phase == "p8" && (hot < 0 || hot >= ids.size || ids.size < Dory::Ops::ATTENTION_SPLIT_MIN_POS)
    raise ArgumentError.new("P8 requires a split-decode prompt and a nonempty cold prefix")
  end
  STDOUT.sync = true
  lease = ML::Metal::ProcessLease.acquire
  begin
    weights = Dory::Weights.new(ARGV[0])
    begin
      raise "Expected Dory2 Q4_K_M weights" unless weights.inspector.quantized?
      session = Dory::P8Session.new(weights, 2, ids.size + steps)
      begin
        raise ArgumentError.new("Invalid FP16 slot budget") unless protect.in?(0...session.layout.kv_slots)
        seed = session.append(ids)
        check_head(session, seed)
        if phase == "p8"
          dense_bytes = session.kv_bytes
          started = raw_ms
          slots = session.freeze_p8!(hot, protect: protect, refine: true, gpu: true, wide_from_cold_rows: cutoff)
          freeze_ms = raw_ms - started
          policy = cutoff ? " wide_from_cold_rows=#{cutoff}" : ""
          puts "p8_metal=true#{policy} refined=true gpu_pack=true cold_rows=#{ids.size - hot} freeze_ms=#{freeze_ms} allocated_kv_bytes=#{session.kv_bytes} dense_kv_bytes=#{dense_bytes} fp16_slots=#{slots.join(',')} compact_slots=#{session.compact_slots.join(',')}"
        end
        puts "prefill_tokens=#{ids.size} phase=#{phase} seed=#{seed} hot=#{hot} protect=#{protect}"
        profile(session, phase, seed, steps, reps, hook)
      ensure
        session.close
      end
    ensure
      weights.close
    end
  ensure
    lease.close
  end
rescue ex
  STDERR.puts "profile_p8_decode: #{ex.message}"
  exit 1
end
