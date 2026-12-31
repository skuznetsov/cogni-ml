require "option_parser"
require "json"
require "../src/ml/metal/process_lease"
require "../src/ml/models/dory2/tokenizer"
require "../src/ml/models/dory2/metal/ngram"
require "../src/ml/models/dory2/metal/first_pass"
require "../src/ml/models/dory2/metal/queued"
require "../src/ml/models/dory2/metal/queued_p8_pages"
require "../src/ml/models/dory2/metal/queued_k6"

private alias Tokenizer = ML::Dory2::Tokenizer
private alias Session = ML::Dory2::Metal::Session
private alias QueuedSession = ML::Dory2::Metal::QueuedSession
private alias QueuedPagedP8Session = ML::Dory2::Metal::QueuedPagedP8Session
private alias QueuedK6Session = ML::Dory2::Metal::QueuedK6Session
private FROZEN_HOT_ROWS = 1008
private alias NgramDecoder = ML::Dory2::Metal::NgramDecoder
private alias FirstPassDecoder = ML::Dory2::Metal::FirstPassDecoder

private def parse_ids(text : String) : Array(Int32)
  text.split(',').map(&.strip.to_i)
end

# Use the same clock as the external GPU sampler and the reference runner.
private def benchmark_ns : Int64
  unless LibC.clock_gettime(LibC::CLOCK_MONOTONIC_RAW, out stamp) == 0
    raise RuntimeError.from_errno("clock_gettime")
  end
  stamp.tv_sec.to_i64 * 1_000_000_000 + stamp.tv_nsec
end

private def benchmark(session : Session, prompt : Array(Int32), continuation : Array(Int32),
                      chunk : Int32, warmup : Int32, repeat : Int32)
  raise ArgumentError.new("Invalid benchmark counts") unless warmup >= 0 && repeat > 0
  raise ArgumentError.new("Benchmark exceeds context") if prompt.size + continuation.size > session.context
  (-warmup...repeat).each do |r|
    session.reset
    start = benchmark_ns
    session.append(prompt, chunk)
    first = benchmark_ns
    gpu_prefill = session.gpu_seconds
    continuation.each { |id| session.append([id]) }
    finish = benchmark_ns
    puts "#{r < 0 ? "warmup" : "sample"} index=#{r} prefill_tokens=#{prompt.size} decode_tokens=#{continuation.size} " \
         "prefill_ms=#{(first - start) / 1e6} decode_ms=#{(finish - first) / 1e6} " \
         "start_ns=#{start} split_ns=#{first} end_ns=#{finish} " \
         "gpu_prefill_ms=#{gpu_prefill * 1000} gpu_decode_ms=#{(session.gpu_seconds - gpu_prefill) * 1000}"
  end
end

private def generate(session : Session | NgramDecoder | FirstPassDecoder, tokenizer : Tokenizer, ids : Array(Int32), chunk : Int32,
                     limit : Int32, print_ids : Bool, cold_start : Time::Instant)
  raise ArgumentError.new("Generation requires --tokens >= 1") unless limit > 0
  raise ArgumentError.new("Prompt and generation exceed context") if limit > session.context - ids.size + 1
  start = Time.instant
  k6_rows = 0
  k6_ms = 0.0
  unless session.is_a?(Session)
    session.prime(ids, chunk)
    first = Time.instant
    result = session.generate(limit)
    generated = result.ids
  else
    token = if session.is_a?(QueuedPagedP8Session) && ids.size >= FROZEN_HOT_ROWS + 32 && ids.size < session.context
              session.append_and_freeze_p8_pages!(ids, FROZEN_HOT_ROWS, wide_percent: 10, chunk: chunk)
            else
              session.append(ids, chunk)
            end
    if session.is_a?(QueuedK6Session) && ids.size >= FROZEN_HOT_ROWS + 64 && limit > 1 && !token.in?(2, 11)
      freeze = Time.instant
      session.freeze_k6!(FROZEN_HOT_ROWS)
      k6_ms = (Time.instant - freeze).total_milliseconds
      k6_rows = ids.size - FROZEN_HOT_ROWS
    end
    first = Time.instant
    if session.is_a?(ML::Dory2::Metal::QueuedDecode)
      generated = session.greedy(limit)
    else
      generated = [] of Int32
      limit.times do |i|
        token = session.append([token]) if i > 0
        generated << token
        break if token.in?(2, 11)
      end
    end
  end
  elapsed = Time.instant - first
  if session.is_a?(QueuedK6Session)
    STDERR.puts "kv_cold_rows=#{k6_rows} kv_bytes=#{session.kv_bytes} freeze_ms=#{k6_ms}"
  elsif session.is_a?(QueuedPagedP8Session)
    STDERR.puts "kv_cold_rows=#{session.cold_rows} kv_wide_pages=#{session.wide_pages.sum(&.size)} " \
                "kv_bytes=#{session.kv_bytes} freeze_ms=#{session.freeze_seconds * 1000}"
  end
  if result
    label = session.is_a?(FirstPassDecoder) ? "first_pass" : "ngram"
    STDERR.puts "#{label}_blocks=#{result.blocks} proposed=#{result.proposed} accepted=#{result.accepted} rollbacks=#{result.rollbacks}"
  end
  STDERR.puts "prompt_ids=#{ids.join(',')} generated_ids=#{generated.join(',')}" if print_ids
  STDERR.puts "prompt_tokens=#{ids.size} generated_tokens=#{generated.size} " \
              "first_token_ms=#{(first - cold_start).total_milliseconds} prefill_ms=#{(first - start).total_milliseconds} " \
              "decode_ms=#{elapsed.total_milliseconds} decode_steps=#{generated.size - 1}"
  generated.pop if generated.last.in?(2, 11)
  puts tokenizer.decode(generated).scrub
end

begin
  started = Time.instant
  model = ""
  lut8 = nil
  loops, context, requested_chunk, limit = 2, 4096, nil, 32
  warmup, repeat = 1, 3
  bench = chat = show_ids = strict_prefill = ngram = first_pass = queued = paged_p8 = k6_kv = false
  prepare_sparse = true
  thinking = true
  prompt = ids = continuation = messages = prompt_file = ids_file = nil
  parser = OptionParser.new do |p|
    p.banner = "Usage: dory2 --model FILE (--prompt TEXT | --prompt-file FILE | --messages FILE | --ids ID,ID,... | --ids-file FILE) [options]"
    p.on("--model FILE", "Dory 2.0 4B BF16 or Q4_K_M GGUF") { |v| model = v }
    p.on("--lut8 FILE", "Experimental per-FFN LUT8 sidecar for this Q4_K_M GGUF (L=2)") { |v| lut8 = v }
    p.on("--prompt TEXT", "Raw text, or a user turn with --chat") { |v| prompt = v }
    p.on("--prompt-file FILE", "Read prompt text from a file") { |v| prompt_file = v }
    p.on("--chat", "Wrap --prompt in the checkpoint chat template") { chat = true }
    p.on("--messages FILE", "JSON array of text chat messages with role and content") { |v| messages = v }
    p.on("--no-thinking", "Close the thinking tag in the chat prompt") { thinking = false }
    p.on("--ids LIST", "Exact comma-separated input IDs") { |v| ids = parse_ids(v) }
    p.on("--ids-file FILE", "Read comma-separated input IDs from a file") { |v| ids_file = v }
    p.on("--loops L", "Loop count 1..4 (default 2)") { |v| loops = v.to_i }
    p.on("--ctx N", "KV capacity 1..#{Session::MAX_CONTEXT} (default 4096)") { |v| context = v.to_i }
    p.on("--strict-prefill", "Keep single-token FP32 reductions and serial attention") { strict_prefill = true }
    p.on("--chunk N", "Prefill limit 1..#{Session::MAX_CHUNK} (Q4_K_M defaults to #{Session::MAX_CHUNK}, BF16/strict to #{Session::REFERENCE_CHUNK} with a 1024 cap)") { |v| requested_chunk = v.to_i }
    p.on("--tokens N", "Maximum generated tokens including EOS (default 32)") { |v| limit = v.to_i }
    p.on("--greedy", "Greedy decoding (the only supported mode)") { }
    p.on("--queued", "Queue one greedy successor on Metal (Q4_K_M only)") { queued = true }
    p.on("--no-sparse-down", "Skip the additional sparse FFN weight cache with --queued") { prepare_sparse = false }
    p.on("--paged-p8", "Experimental --queued KV compression (10% Wide, keep at least #{FROZEN_HOT_ROWS} recent rows in FP16)") { paged_p8 = true }
    p.on("--k6-kv", "Experimental --queued asymmetric K6/V6 (keep #{FROZEN_HOT_ROWS} recent rows in FP16)") { k6_kv = true }
    p.on("--ngram", "Draft repeated text and verify up to eight rows with the greedy target") { ngram = true }
    p.on("--first-pass", "Draft from the target's first loop and verify with the remaining loops (L=2..4)") { first_pass = true }
    p.on("--print-ids", "Print prompt and completion IDs to stderr") { show_ids = true }
    p.on("--bench", "Time a fixed, teacher-forced ID sequence") { bench = true }
    p.on("--decode-ids LIST", "Comma-separated IDs to append individually in --bench") { |v| continuation = parse_ids(v) }
    p.on("--warmup N", "Untimed repetitions before measurements (default 1)") { |v| warmup = v.to_i }
    p.on("--repeat N", "Measured repetitions (default 3)") { |v| repeat = v.to_i }
    p.on("-h", "--help", "Show help") { puts p; exit }
    p.invalid_option { |v| raise ArgumentError.new("Invalid option #{v}") }
    p.unknown_args { |before, after| raise ArgumentError.new("Unexpected arguments") unless before.empty? && after.empty? }
  end
  parser.parse
  raise ArgumentError.new(parser.to_s) if model.empty? || {prompt, prompt_file, ids, ids_file, messages}.count { |v| !v.nil? } != 1
  raise ArgumentError.new("Dory2 context must be in 1..#{Session::MAX_CONTEXT}") unless context.in?(1..Session::MAX_CONTEXT)
  if file = prompt_file
    prompt = File.read(file)
  end
  if file = ids_file
    ids = parse_ids(File.read(file))
  end
  raise ArgumentError.new("--chat requires --prompt or --prompt-file") if chat && !prompt
  raise ArgumentError.new("--no-thinking requires chat") unless thinking || chat || messages
  raise ArgumentError.new("Use --bench with --ids and --decode-ids") if bench != !continuation.nil? || (bench && !ids)
  raise ArgumentError.new("--ngram requires free-running generation") if bench && ngram
  raise ArgumentError.new("--first-pass requires free-running generation") if bench && first_pass
  raise ArgumentError.new("Choose either --ngram or --first-pass") if ngram && first_pass
  raise ArgumentError.new("--paged-p8 requires --queued") if paged_p8 && !queued
  raise ArgumentError.new("--k6-kv requires --queued") if k6_kv && !queued
  raise ArgumentError.new("Choose either --k6-kv or --paged-p8") if k6_kv && paged_p8
  raise ArgumentError.new("--no-sparse-down requires --queued") unless prepare_sparse || queued
  if queued && (bench || strict_prefill || ngram || first_pass)
    raise ArgumentError.new("--queued requires free-running Q4_K_M greedy without --strict-prefill or drafting")
  end
  raise ArgumentError.new("--first-pass requires --loops 2..4") if first_pass && !loops.in?(2..4)
  raise ArgumentError.new("--lut8 requires --loops 2") if lut8 && loops != 2
  lease = ML::Metal::ProcessLease.acquire
  begin
    weights = ML::Dory2::Metal::Weights.new(model, lut8_path: lut8)
    begin
      session = if first_pass
                  FirstPassDecoder.new(weights, loops, context, strict_prefill: strict_prefill)
                elsif ngram
                  NgramDecoder.new(weights, loops, context, strict_prefill: strict_prefill)
                elsif k6_kv
                  QueuedK6Session.new(weights, loops, context, prepare_sparse: prepare_sparse)
                elsif paged_p8
                  QueuedPagedP8Session.new(weights, loops, context, prepare_sparse: prepare_sparse)
                elsif queued
                  QueuedSession.new(weights, loops, context, prepare_sparse: prepare_sparse)
                else
                  Session.new(weights, loops, context, strict_prefill: strict_prefill)
                end
      begin
        chunk = requested_chunk.nil? ? session.default_chunk : requested_chunk.not_nil!
        format = weights.inspector.quantized? ? "Q4_K_M" : "BF16"
        format += "+LUT8" if lut8
        kv = if k6_kv
               "per_loop/k6_v6_if_eligible"
             elsif paged_p8
               "per_loop/paged_p8_if_eligible"
             else
               "per_loop/f16"
             end
        STDERR.puts "weights=#{format} loops=#{loops} context=#{context} chunk=#{chunk} strict_prefill=#{strict_prefill} kv=#{kv} load_ms=#{(Time.instant - started).total_milliseconds} " \
                    "metal_allocated_bytes=#{ML::Metal::Device.instance.current_allocated_size}"
        if bench
          benchmark(session.as(Session), ids.not_nil!, continuation.not_nil!, chunk, warmup, repeat)
        else
          tokenizer = Tokenizer.new(weights.inspector.gguf)
          if file = messages
            turns = JSON.parse(File.read(file)).as_a.map { |m| {m["role"].as_s, m["content"].as_s} }
            prompt = Tokenizer.chat(turns, thinking)
          elsif chat
            prompt = Tokenizer.chat([{"user", prompt.not_nil!}], thinking)
          end
          generate(session, tokenizer, (ids || tokenizer.encode(prompt.not_nil!)).not_nil!, chunk, limit, show_ids, started)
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
  STDERR.puts "dory2: #{ex.message}"
  exit 1
end
