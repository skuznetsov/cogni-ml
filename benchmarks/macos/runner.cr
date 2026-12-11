require "json"
require "digest/sha256"
require "../../src/ml/models/qwen4/metal/decoder"
require "../../src/ml/models/qwen35/tokenizer"
require "../../src/ml/models/inkling2/engine"
require "../../src/ml/models/inkling2/tokenizer"
require "../../src/ml/metal/process_lease"
require "./warmup_profile"
require "./kernel_profile"

alias QwenCheckpoint = ML::GGUF::Qwen4::Checkpoint
alias QwenDecoder = ML::GGUF::Qwen4::Metal::Decoder
alias InklingEngine = ML::GGUF::Inkling2Engine

record BenchmarkCase, name : String, fixture : String, inputs : Int32, mode : String, outputs : Int32,
  prefix : Int32 = 0

private def fixtures : Hash(String, String)
  code = String.build do |io|
    256.times do |i|
      io << "def adjust_window_" << i << "(samples : Array(Int32), cap : Int32) : Int64\n"
      io << "  total = " << (i * 17 + 3) % 101 << "_i64\n"
      io << "  samples.each_with_index do |value, index|\n"
      io << "    next if index % " << (i % 7 + 2) << " == 0\n"
      io << "    total += Math.min(value, cap).to_i64\n"
      io << "  end\n  total\nend\n\n"
    end
  end
  prose = <<-TEXT
    The last train left the station just before sunrise. Mara waited beside
    the ticket office with a notebook, a paper map, and a letter she had
    promised to deliver before the river rose. The stationmaster had drawn
    two routes in pencil. She crossed out the road along the river and
    circled the old bridge instead. A baker came out to sweep the steps
    and asked why she had turned back. Mara folded the map and told him
    about the light she had seen in the upstairs window the night before.
    He listened until she mentioned the name on the envelope, then set
    down his broom and walked with her as far as the bridge.
    TEXT
  {"code" => code, "prose" => prose}
end

private def emit_sample(bench : BenchmarkCase, prompt : Array(Int32), warmup : Bool, &run : (Proc(Int32, Bool) -> Nil))
  profile = BenchmarkWarmupProfile.new if warmup
  ids = Array(Int32).new(bench.outputs)
  start = Time.instant
  first = second = last = start
  BenchmarkWarmupProfile.current = profile
  begin
    run.call(->(id : Int32) do
      last = Time.instant
      if ids.empty?
        first = last
        profile.try &.decoding!
      end
      second = last if ids.size == 1
      ids << id
      ids.size < bench.outputs
    end)
  ensure
    BenchmarkWarmupProfile.current = nil
  end
  finished = Time.instant
  raise "#{bench.name}: expected #{bench.outputs} output IDs, got #{ids.size}" unless ids.size == bench.outputs

  metrics = if ids.empty?
              {pp_tps:     bench.inputs / (finished - start).total_seconds,
               prefill_ms: (finished - start).total_milliseconds}
            else
              {ttft_ms:       (first - start).total_milliseconds,
               first_gap_ms:  (second - first).total_milliseconds,
               tg_tps:        (ids.size - 1) / (last - first).total_seconds,
               steady_tg_tps: (ids.size - 2) / (last - second).total_seconds,
               e2e_ms:        (last - start).total_milliseconds}
            end
  sample = {case: bench.name, inputs: bench.inputs, prefix: bench.prefix, outputs: ids.size,
            prompt_sha256: Digest::SHA256.hexdigest(prompt.to_json),
            output_sha256: ids.empty? ? nil : Digest::SHA256.hexdigest(ids.to_json),
            metrics: metrics}
  if profile
    prefill_ms = ((ids.empty? ? finished : first) - start).total_milliseconds
    # The final token can be followed by cache resolution before run returns.
    # Use that same completion boundary for the wall and GPU intervals.
    decode_ms = (finished - first).total_milliseconds unless ids.empty?
    puts(sample.merge({warmup_profile: profile.summary(prefill_ms, decode_ms)}).to_json)
  else
    puts(sample.to_json)
  end
  STDOUT.flush
  ids
end

private def run_matrix(suite, repeats, tokenizer, &)
  texts = fixtures
  cases = [
    BenchmarkCase.new("pp-2048", "code", 2048, "prefill", 0),
    BenchmarkCase.new("pp-8192", "code", 8192, "prefill", 0),
    BenchmarkCase.new("pp-2048-after-2048", "code", 2048, "prefill", 0, prefix: 2048),
    BenchmarkCase.new("code-greedy", "code", 1536, "greedy", 128),
    BenchmarkCase.new("prose-greedy", "prose", 96, "greedy", 128),
  ]
  if suite == "qwen4"
    cases << BenchmarkCase.new("code-mtp", "code", 1536, "mtp", 128)
    cases << BenchmarkCase.new("prose-mtp", "prose", 96, "mtp", 128)
  end
  source = texts.transform_values { |text| tokenizer.encode(text) }
  prompts = cases.to_h do |bench|
    ids = source[bench.fixture]
    total = bench.prefix + bench.inputs
    raise "Fixture too short for #{bench.name}" if ids.size < total
    {bench.name, ids.first(total)}
  end
  (repeats + 1).times do |pass|
    order = pass.odd? ? cases.reverse_each : cases.each
    order.each { |bench| yield bench, prompts[bench.name], pass.zero? }
  end
end

private def run_qwen(backbone, ple, repeats)
  QwenCheckpoint.open(backbone, ple) do |checkpoint|
    tokenizer = ML::GGUF::Qwen35Tokenizer.from_gguf(checkpoint.backbone, backbone)
    prose = [] of Int32
    prose_ids = [] of Int32
    wide = [] of Int32
    wide_id : Int32? = nil
    run_matrix("qwen4", repeats, tokenizer) do |bench, prompt, warmup|
      mtp = bench.mode == "mtp"
      batch = bench.outputs.zero? ? 2048 : 1536
      decoder = QwenDecoder.new(checkpoint, prompt.size + bench.outputs, resident_weights: true,
        metal_graph: true, prefill_batch: batch, fast_prefill: true, kv_f16: true, mtp: mtp)
      begin
        decoder.prefill(prompt.first(bench.prefix)) if bench.prefix > 0
        input = prompt[bench.prefix, bench.inputs]
        prefill_logits : Array(Float32)? = nil
        ids = emit_sample(bench, prompt, warmup) do |emit|
          if mtp
            decoder.generate_mtp(input, bench.outputs, auto: false) { |id| emit.call(id) }
          else
            logits = decoder.prefill(input)
            prefill_logits = logits if warmup && bench.name == "pp-2048"
            unless bench.outputs.zero?
              id = QwenDecoder.greedy(logits)
              while emit.call(id)
                id = decoder.advance_greedy(id)
              end
            end
          end
        end
        if warmup && bench.name == "prose-greedy"
          prose = prompt
          prose_ids = ids.first(2)
        elsif prefill_logits
          wide = prompt
          wide_id = QwenDecoder.greedy(prefill_logits.not_nil!)
        end
      ensure
        decoder.close
      end
    end
    # The counter replay can serialize dispatches and perturb clocks. Run it
    # after all scored samples, on fresh sequences with the same configurations.
    run_qwen_kernel_profiles(checkpoint, prose, prose_ids, wide, wide_id.not_nil!)
  end
end

private def emit_kernel_profile(name : String, width : Int32, position : Int32, prompt : Array(Int32),
                                expected_id : Int32, &run : BenchmarkKernelProfile -> Int32) : Nil
  profile = BenchmarkKernelProfile.new
  begin
    id = run.call(profile)
    raise "#{name}: profiled output ID #{id} differs from reference #{expected_id}" unless id == expected_id
    report = profile.report.merge({
      "case" => JSON::Any.new(name), "width" => JSON::Any.new(width.to_i64),
      "position" => JSON::Any.new(position.to_i64), "output_id" => JSON::Any.new(id.to_i64),
      "prompt_sha256" => JSON::Any.new(Digest::SHA256.hexdigest(prompt.to_json)),
    })
    puts({kernel_profile: report}.to_json)
    STDOUT.flush
  ensure
    profile.close
  end
end

private def run_qwen_kernel_profiles(checkpoint, prose, prose_ids, wide, wide_id) : Nil
  emit_kernel_profile("prose-w1", 1, prose.size, prose, prose_ids[1]) do |profile|
    decoder = QwenDecoder.new(checkpoint, prose.size + 128, resident_weights: true,
      metal_graph: true, prefill_batch: 1536, fast_prefill: true, kv_f16: true)
    begin
      input = QwenDecoder.greedy(decoder.prefill(prose))
      raise "prose-w1: prefill output differs from reference" unless input == prose_ids[0]
      profile.capture { decoder.advance_greedy(input) }
    ensure
      decoder.close
    end
  end

  emit_kernel_profile("prose-w2", 2, prose.size, prose, prose_ids[1]) do |profile|
    decoder = QwenDecoder.new(checkpoint, prose.size + 128, resident_weights: true,
      metal_graph: true, prefill_batch: 1536, fast_prefill: true, kv_f16: true, mtp: true)
    begin
      ids = [] of Int32
      BenchmarkKernelProfile.prose_verify = profile
      decoder.generate_mtp(prose, 4, auto: false) do |id|
        ids << id
        ids.size < 2
      end
      raise "prose-w2: prefill output differs from reference" unless ids[0] == prose_ids[0]
      ids[1]
    ensure
      BenchmarkKernelProfile.prose_verify = nil
      decoder.close
    end
  end

  emit_kernel_profile("pp-w2048", 2048, 0, wide, wide_id) do |profile|
    decoder = QwenDecoder.new(checkpoint, wide.size, resident_weights: true,
      metal_graph: true, prefill_batch: 2048, fast_prefill: true, kv_f16: true)
    begin
      QwenDecoder.greedy(profile.capture { decoder.prefill(wide) })
    ensure
      decoder.close
    end
  end
end

# Paired, uninstrumented narrow-decode experiment.
private def run_narrow_grid(backbone, ple, repeats)
  fixtures_to_run = ENV.fetch("NARROW_GRID_FIXTURES", "prose").split(',')
  variants = {
    "base" => {256, 256, 256},
    "aa" => {256, 256, 256},
    "mhc" => {32, 128, 256},
    "moe" => {256, 256, 64},
    "both" => {32, 128, 64},
    "both64" => {64, 64, 64},
    "route" => {256, 256, 256},
  }
  tests = ENV.fetch("NARROW_GRID_VARIANTS", "aa,mhc,moe,both,both64").split(',')
  outputs = ENV.fetch("NARROW_GRID_OUTPUTS", "128").to_i
  started = Time.instant
  progress = ->(message : String) do
    elapsed = (Time.instant - started).total_seconds.round(2)
    STDERR.puts "narrow-grid pid=#{Process.pid} +#{elapsed}s #{message}"
    STDERR.flush
  end
  progress.call("opening checkpoint shards")
  QwenCheckpoint.open(backbone, ple) do |checkpoint|
    progress.call("loading tokenizer")
    tokenizer = ML::GGUF::Qwen35Tokenizer.from_gguf(checkpoint.backbone, backbone)
    output_rows = checkpoint.backbone.tensor("output.weight").not_nil!.dims[1].to_i32
    progress.call("mapping backbone weights")
    weights = ML::GGUF::Qwen4::Metal::MappedWeights.new(checkpoint.backbone, 8192, output_rows,
      resident: true, fast_prefill: true)
    begin
      fixtures_to_run.each do |fixture|
        progress.call("tokenizing #{fixture}")
        prompt = tokenizer.encode(fixtures[fixture]).first(fixture == "prose" ? 96 : 1536)
        reference : Array(Int32)? = nil
        run = ->(variant : String, mode : String, pair : Int32) do
          sample = "#{fixture} #{mode} #{variant} pair=#{pair}"
          mix, scatter, combine = variants[variant]
          ML::GGUF::Qwen4::Metal::Mhc.narrow_mix_threads = mix
          ML::GGUF::Qwen4::Metal::Mhc.narrow_combine_threads = scatter
          ML::GGUF::Qwen4::Metal::Moe.narrow_combine_threads = combine
          ML::GGUF::Qwen4::Metal::Moe.narrow_fixed_route = variant == "route"
          mtp = mode == "mtp"
          progress.call("#{sample}: allocating decoder")
          decoder = QwenDecoder.new(checkpoint, prompt.size + outputs, resident_weights: true,
            metal_graph: true, prefill_batch: 1536, fast_prefill: true, kv_f16: true, mtp: mtp, benchmark_weights: weights)
          begin
            ids = Array(Int32).new(outputs)
            progress.call("#{sample}: prefill (#{prompt.size} input tokens)")
            first = Time.instant
            last = first
            emit = ->(id : Int32) do
              progress.call("#{sample}: first token received") if pair < 0 && ids.empty?
              last = Time.instant
              first = last if ids.empty?
              ids << id
              ids.size < outputs
            end
            if mtp
              decoder.generate_mtp(prompt, outputs, auto: false) { |id| emit.call(id) }
            else
              id = QwenDecoder.greedy(decoder.prefill(prompt))
              while emit.call(id)
                id = decoder.advance_greedy(id)
              end
            end
            finished = Time.instant
            raise "Expected #{outputs} IDs, got #{ids.size}" unless ids.size == outputs
            reference ||= ids
            raise "#{fixture} #{mode} #{variant} differs from greedy" unless ids == reference
            puts({fixture: fixture, mode: mode, variant: variant, pair: pair, outputs: ids.size,
                  decode_ms: (finished - first).total_milliseconds,
                  tg_tps: (ids.size - 1) / (last - first).total_seconds,
                  ids_sha256: Digest::SHA256.hexdigest(ids.to_json)}.to_json)
            STDOUT.flush
          ensure
            decoder.close
          end
          progress.call("#{sample}: completed #{outputs} tokens")
        end
        run.call("base", "greedy", -1)
        run.call("base", "mtp", -1)
        run.call("route", "greedy", -1) if tests.includes?("route")
        repeats.times do |pair|
          ordered = tests.rotate(pair % tests.size)
          ordered.each_with_index do |test, test_index|
            modes = (pair + test_index).even? ? {"greedy", "mtp"} : {"mtp", "greedy"}
            arms = pair.even? ? {"base", test} : {test, "base"}
            modes.each { |mode| arms.each { |arm| run.call(arm, mode, pair) } }
          end
        end
      end
    ensure
      weights.close
    end
  end
  progress.call("finished")
end

private def run_inkling(model, repeats)
  engine = InklingEngine.new(model, 8192, metal: true, resident: true, passes: 3,
    fast_prefill: true, greedy_verifier: false, kv_cache: ML::GGUF::Inkling2KVCache::F32)
  begin
    tokenizer = ML::GGUF::Inkling2Tokenizer.from_gguf(engine.weights.gguf)
    run_matrix("inkling2", repeats, tokenizer) do |bench, prompt, warmup|
      engine.reset
      engine.prefill(prompt.first(bench.prefix)) if bench.prefix > 0
      input = prompt[bench.prefix, bench.inputs]
      emit_sample(bench, prompt, warmup) do |emit|
        logits = engine.prefill(input)
        unless bench.outputs.zero?
          id = InklingEngine.greedy_token_id(logits)
          while emit.call(id)
            id = engine.forward_greedy(id)
          end
        end
      end
    end
  ensure
    engine.close
  end
end

suite, repeats_text, model, ple = ARGV
repeats = repeats_text.to_i
lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal device unavailable" unless ML::Metal::Device.init!
  case suite
  when "qwen4"    then run_qwen(model, ple, repeats)
  when "inkling2" then run_inkling(model, repeats)
  when "qwen4-narrow-grid" then run_narrow_grid(model, ple, repeats)
  else                 raise "Unknown benchmark suite: #{suite}"
  end
ensure
  lease.close
end
