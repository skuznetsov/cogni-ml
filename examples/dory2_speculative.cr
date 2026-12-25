require "option_parser"
require "../src/ml/metal/process_lease"
require "../src/ml/models/dory2/metal/speculative"

private alias Session = ML::Dory2::Metal::Session
private alias Decoder = ML::Dory2::Metal::SpeculativeDecoder
private alias Weights = ML::Dory2::Metal::Weights
private alias PredictionSession = ML::Dory2::Metal::PredictionSession

private def identical_logits?(a : Array(Float32), b : Array(Float32)) : Bool
  return false unless a.size == b.size
  ap = a.to_unsafe.as(UInt32*)
  bp = b.to_unsafe.as(UInt32*)
  a.size.times.all? { |i| ap[i] == bp[i] }
end

private def serial_run(session : Session, prompt : Array(Int32), limit : Int32)
  start = Time.instant
  session.reset
  token = session.append(prompt, Session::REFERENCE_CHUNK)
  prefilled = Time.instant
  tokens = [] of Int32
  limit.times do
    tokens << token
    token = session.append([token])
    break if tokens.last.in?(Decoder::EOS)
  end
  finished = Time.instant
  {tokens, session.logits, (prefilled - start).total_milliseconds, (finished - prefilled).total_milliseconds}
end

private def speculative_run(decoder : Decoder, prompt : Array(Int32), limit : Int32)
  start = Time.instant
  decoder.prime(prompt, Session::REFERENCE_CHUNK)
  prefilled = Time.instant
  tokens = [] of Int32
  proposed = accepted = rounds = 0
  while tokens.size < limit
    result = decoder.step(Math.min(decoder.window, limit - tokens.size))
    tokens.concat(result.tokens)
    proposed += result.proposed
    accepted += result.accepted
    rounds += 1
    break if tokens.last.in?(Decoder::EOS)
  end
  finished = Time.instant
  {tokens, decoder.logits, (prefilled - start).total_milliseconds, (finished - prefilled).total_milliseconds,
   proposed, accepted, rounds}
end

private def median(values : Array(Float64)) : Float64
  sorted = values.sort
  n = sorted.size
  n.odd? ? sorted[n // 2] : (sorted[n // 2 - 1] + sorted[n // 2]) / 2.0
end

begin
  model = ""
  raw_ids = ids_file = nil
  loops, draft_loops, tokens, window, warmup, repeat = 4, 1, 32, 4, 1, 3
  parser = OptionParser.new do |p|
    p.banner = "Usage: dory2_speculative --model FILE (--ids LIST | --ids-file FILE) [options]"
    p.on("--model FILE", "Dory 2.0 GGUF") { |v| model = v }
    p.on("--ids LIST", "Comma-separated prompt IDs") { |v| raw_ids = v }
    p.on("--ids-file FILE", "Read comma-separated prompt token IDs") { |v| ids_file = v }
    p.on("--loops N", "Target depth, 2 or 4 (default 4)") { |v| loops = v.to_i }
    p.on("--draft-loops N", "Draft depth, 1 or 2 (default 1)") { |v| draft_loops = v.to_i }
    p.on("--tokens N", "Maximum generated tokens including EOS (default 32)") { |v| tokens = v.to_i }
    p.on("--window N", "Maximum proposed tokens per round (default 4)") { |v| window = v.to_i }
    p.on("--warmup N", "Warmup runs per mode (default 1)") { |v| warmup = v.to_i }
    p.on("--repeat N", "Measured runs per mode (default 3)") { |v| repeat = v.to_i }
    p.on("-h", "--help", "Show help") { puts p; exit }
    p.invalid_option { |v| raise ArgumentError.new("Invalid option #{v}") }
    p.unknown_args { |before, after| raise ArgumentError.new("Unexpected arguments") unless before.empty? && after.empty? }
  end
  parser.parse
  raise ArgumentError.new(parser.to_s) if model.empty? || raw_ids.nil? == ids_file.nil?
  ids = (ids_file ? File.read(ids_file.not_nil!) : raw_ids.not_nil!).split(',').map(&.strip.to_i)
  raise ArgumentError.new("Empty prompt") if ids.empty?
  raise ArgumentError.new("Invalid prompt token") unless ids.all? { |id| 0 <= id < 131072 }
  raise ArgumentError.new("Invalid target or draft depth") unless loops.in?({2, 4}) && draft_loops.in?(1..2) && draft_loops < loops
  raise ArgumentError.new("Invalid speculative window") unless window.in?(1..PredictionSession::MAX_PREDICTIONS)
  raise ArgumentError.new("Invalid benchmark counts") unless warmup >= 0 && repeat > 0
  raise ArgumentError.new("Prompt and generation exceed context") unless tokens > 0 && ids.size <= Session::MAX_CONTEXT - tokens
  context = ids.size + tokens

  lease = ML::Metal::ProcessLease.acquire
  begin
    weights = Weights.new(model)
    begin
      serial_prompt = [] of Float64
      serial_decode = [] of Float64
      spec_prompt = [] of Float64
      spec_decode = [] of Float64
      reference_tokens = [] of Int32
      reference_logits = [] of Float32
      session = Session.new(weights, loops, context, strict_prefill: true)
      begin
        (-warmup...repeat).each do |i|
          generated, logits, prompt_ms, decode_ms = serial_run(session, ids, tokens)
          if reference_tokens.empty?
            reference_tokens = generated
            reference_logits = logits
          else
            raise "Serial token sequence changed" unless generated == reference_tokens
            raise "Serial final logits changed" unless identical_logits?(logits, reference_logits)
          end
          if i >= 0
            serial_prompt << prompt_ms
            serial_decode << decode_ms
          end
        end
      ensure
        session.close
      end

      counts = nil
      decoder = Decoder.new(weights, context, window, loops, draft_loops)
      begin
        (-warmup...repeat).each do |i|
          generated, logits, prompt_ms, decode_ms, proposed, accepted, rounds = speculative_run(decoder, ids, tokens)
          raise "Speculative token sequence differs from serial greedy" unless generated == reference_tokens
          raise "Speculative final logits differ from serial greedy" unless identical_logits?(logits, reference_logits)
          current = {proposed, accepted, rounds}
          raise "Speculative acceptance changed" if counts && counts != current
          counts = current
          if i >= 0
            spec_prompt << prompt_ms
            spec_decode << decode_ms
          end
        end
      ensure
        decoder.close
      end
      proposed, accepted, rounds = counts.not_nil!
      serial_ms, spec_ms = median(serial_decode), median(spec_decode)
      puts "target_loops=#{loops} draft_loops=#{draft_loops} window=#{window} prompt_tokens=#{ids.size} generated_tokens=#{reference_tokens.size}"
      puts "warmup=#{warmup} repeat=#{repeat} times=median prompt_includes_reset=true"
      puts "serial_prompt_ms=#{median(serial_prompt)} speculative_prompt_ms=#{median(spec_prompt)}"
      puts "serial_decode_ms=#{serial_ms} speculative_decode_ms=#{spec_ms} speedup=#{serial_ms / spec_ms}"
      puts "rounds=#{rounds} proposed=#{proposed} accepted=#{accepted} acceptance=#{accepted.to_f64 / proposed}"
    ensure
      weights.close
    end
  ensure
    lease.close
  end
rescue ex
  STDERR.puts "dory2_speculative: #{ex.message}"
  exit 1
end
