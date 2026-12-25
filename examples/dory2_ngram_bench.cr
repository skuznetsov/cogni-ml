require "option_parser"
require "../src/ml/metal/process_lease"
require "../src/ml/models/dory2/metal/ngram"
require "../src/ml/models/dory2/metal/first_pass"
require "../src/ml/models/dory2/metal/queued"

private alias Session = ML::Dory2::Metal::Session
private alias QueuedSession = ML::Dory2::Metal::QueuedSession
private alias Decoder = ML::Dory2::Metal::NgramDecoder | ML::Dory2::Metal::FirstPassDecoder | QueuedSession
private alias Weights = ML::Dory2::Metal::Weights

private record Run, ids : Array(Int32), logits : Array(Float32), position : Int32,
  start_ns : Int64, end_ns : Int64, blocks : Int32, proposed : Int32, accepted : Int32, rollbacks : Int32

private def clock_ns : Int64
  unless LibC.clock_gettime(LibC::CLOCK_MONOTONIC_RAW, out stamp) == 0
    raise RuntimeError.from_errno("clock_gettime")
  end
  stamp.tv_sec.to_i64 * 1_000_000_000 + stamp.tv_nsec
end

private def identical_logits?(a : Array(Float32), b : Array(Float32)) : Bool
  return false unless a.size == b.size
  ap = a.to_unsafe.as(UInt32*)
  bp = b.to_unsafe.as(UInt32*)
  a.size.times.all? { |i| ap[i] == bp[i] }
end

private def serial_run(session : Session, prompt : Array(Int32), limit : Int32, rest_ms : Int32) : Run
  sleep rest_ms.milliseconds if rest_ms > 0
  session.reset
  token = session.append(prompt)
  ids = [] of Int32
  start_ns = clock_ns
  limit.times do |i|
    token = session.append([token]) if i > 0
    ids << token
    break if token.in?(2, 11)
  end
  end_ns = clock_ns
  Run.new(ids, session.logits, session.position, start_ns, end_ns, 0, 0, 0, 0)
end

private def drafter_run(decoder : Decoder, prompt : Array(Int32), limit : Int32, rest_ms : Int32) : Run
  sleep rest_ms.milliseconds if rest_ms > 0
  if decoder.is_a?(QueuedSession)
    decoder.reset
    decoder.append(prompt)
    start_ns = clock_ns
    ids = decoder.greedy(limit)
    end_ns = clock_ns
    return Run.new(ids, decoder.logits, decoder.position, start_ns, end_ns, 0, 0, 0, 0)
  end
  decoder.prime(prompt)
  start_ns = clock_ns
  result = decoder.generate(limit)
  end_ns = clock_ns
  Run.new(result.ids, decoder.logits, decoder.position, start_ns, end_ns,
    result.blocks, result.proposed, result.accepted, result.rollbacks)
end

private def report(mode : String, index : Int32, run : Run) : Nil
  steps = run.ids.size - 1
  raise "No decode steps before EOS" unless steps > 0
  ms = (run.end_ns - run.start_ns) / 1e6
  raise "Invalid decode interval" unless ms > 0
  puts "#{index < 0 ? "warmup" : "sample"} mode=#{mode} index=#{index} " \
       "generated_tokens=#{run.ids.size} decode_steps=#{steps} decode_ms=#{ms} " \
       "start_ns=#{run.start_ns} end_ns=#{run.end_ns} position=#{run.position} " \
       "blocks=#{run.blocks} proposed=#{run.proposed} accepted=#{run.accepted} rollbacks=#{run.rollbacks}"
  STDOUT.flush
end

begin
  model = ""
  raw_ids = ids_file = nil
  loops, tokens, warmup, repeat, max_rows = 2, 256, 1, 3, 8
  drafter = "ngram"
  fixed_window = false
  rest_ms = 0
  context = nil.as(Int32?)
  parser = OptionParser.new do |p|
    p.banner = "Usage: dory2_ngram_bench --model FILE (--ids LIST | --ids-file FILE) [options]"
    p.on("--model FILE", "Dory 2.0 GGUF") { |v| model = v }
    p.on("--ids LIST", "Comma-separated prompt token IDs") { |v| raw_ids = v }
    p.on("--ids-file FILE", "Read comma-separated prompt token IDs") { |v| ids_file = v }
    p.on("--loops N", "Loop count 1..4 (default 2)") { |v| loops = v.to_i }
    p.on("--drafter NAME", "ngram, first-pass, or queued (default ngram)") { |v| drafter = v }
    p.on("--fixed-window", "Disable adaptive first-pass window sizing") { fixed_window = true }
    p.on("--tokens N", "Maximum generated tokens including EOS (default 256)") { |v| tokens = v.to_i }
    p.on("--ctx N", "KV capacity (default prompt length plus tokens minus one)") { |v| context = v.to_i }
    p.on("--max-rows N", "Maximum verification rows 1..8 (default 8)") { |v| max_rows = v.to_i }
    p.on("--warmup N", "Warmup repetitions per mode (default 1)") { |v| warmup = v.to_i }
    p.on("--repeat N", "Measured repetitions per mode (default 3)") { |v| repeat = v.to_i }
    p.on("--rest-ms N", "Untimed pause before each mode including warmup (default 0)") { |v| rest_ms = v.to_i }
    p.on("-h", "--help", "Show help") { puts p; exit }
    p.invalid_option { |v| raise ArgumentError.new("Invalid option #{v}") }
    p.unknown_args { |before, after| raise ArgumentError.new("Unexpected arguments") unless before.empty? && after.empty? }
  end
  parser.parse
  raise ArgumentError.new(parser.to_s) if model.empty? || raw_ids.nil? == ids_file.nil?
  prompt = (ids_file ? File.read(ids_file.not_nil!) : raw_ids.not_nil!).split(',').map(&.strip.to_i)
  raise ArgumentError.new("Empty prompt") if prompt.empty?
  raise ArgumentError.new("Invalid prompt token") unless prompt.all? { |id| 0 <= id < 131072 }
  raise ArgumentError.new("Invalid loop count") unless loops.in?(1..4)
  raise ArgumentError.new("Invalid drafter") unless drafter.in?("ngram", "first-pass", "queued")
  raise ArgumentError.new("First-pass requires at least two loops") if drafter == "first-pass" && loops < 2
  raise ArgumentError.new("Fixed window requires first-pass") if fixed_window && drafter != "first-pass"
  raise ArgumentError.new("Invalid benchmark counts") unless tokens >= 2 && warmup >= 0 && repeat > 0
  raise ArgumentError.new("Invalid rest interval") if rest_ms < 0
  raise ArgumentError.new("Invalid max rows") unless max_rows.in?(1..8)
  raise ArgumentError.new("Prompt and generation exceed context") if prompt.size > Session::MAX_CONTEXT - tokens + 1
  capacity = (context || (prompt.size + tokens - 1)).not_nil!
  raise ArgumentError.new("Invalid context capacity") unless capacity.in?(1..Session::MAX_CONTEXT) && capacity >= prompt.size + tokens - 1

  lease = ML::Metal::ProcessLease.acquire
  begin
    weights = Weights.new(model)
    begin
      session = Session.new(weights, loops, capacity)
      begin
        decoder = if drafter == "queued"
                    QueuedSession.new(weights, loops, capacity)
                  elsif drafter == "first-pass"
                    ML::Dory2::Metal::FirstPassDecoder.new(weights, loops, capacity, max_rows: max_rows, adaptive: !fixed_window)
                  else
                    ML::Dory2::Metal::NgramDecoder.new(weights, loops, capacity, max_rows: max_rows)
                  end
        begin
          reference = nil.as(Run?)
          (-warmup...repeat).each do |i|
            # Alternate order even during warmup. Prime and logit readback
            # are outside the timed decode intervals for both modes.
            serial, drafted = if i.even?
                                {serial_run(session, prompt, tokens, rest_ms), drafter_run(decoder, prompt, tokens, rest_ms)}
                              else
                                dr = drafter_run(decoder, prompt, tokens, rest_ms)
                                {serial_run(session, prompt, tokens, rest_ms), dr}
                              end
            if previous = reference
              raise "Serial token sequence changed" unless serial.ids == previous.ids
              raise "Serial final logits changed" unless identical_logits?(serial.logits, previous.logits)
            else
              reference = serial
            end
            raise "#{drafter} token sequence differs from serial greedy" unless drafted.ids == serial.ids
            raise "#{drafter} final logits differ from serial greedy" unless identical_logits?(drafted.logits, serial.logits)
            expected_position = prompt.size + serial.ids.size - 1
            raise "Unexpected final position" unless serial.position == expected_position && drafted.position == expected_position
            if i.even?
              report("serial", i, serial)
              report(drafter, i, drafted)
            else
              report(drafter, i, drafted)
              report("serial", i, serial)
            end
          end
        ensure
          decoder.close
        end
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
  STDERR.puts "dory2_ngram_bench: #{ex.message}"
  exit 1
end
