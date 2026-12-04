require "option_parser"
require "json"
require "../src/ml/gguf/inkling2_greedy_decode"
require "../src/ml/gguf/inkling2_tokenizer"

private def parse_cli_integer(text : String, option : String) : Int32
  text.to_i32? || raise ArgumentError.new("#{option} expects a 32-bit integer, got #{text.inspect}")
end

private def parse_token_id_csv(text : String) : Array(Int32)
  parts = text.split(',')
  raise ArgumentError.new("--token-ids must contain at least one token id") if parts.empty?

  parts.map_with_index do |part, index|
    value = part.strip
    raise ArgumentError.new("--token-ids contains an empty field at position #{index + 1}") if value.empty?
    id = parse_cli_integer(value, "--token-ids")
    raise ArgumentError.new("--token-ids cannot contain negative ids") if id < 0
    id
  end
end

model_path = nil.as(String?)
prompt_text = nil.as(String?)
forced_ids = nil.as(Array(Int32)?)
token_ids_file = nil.as(String?)
save_prefix_snapshot = nil.as(String?)
max_new_tokens = 32
context = 2048
force_cpu = false
staged_metal = false
raw_prompt = false
print_ids = false
ngram = nil.as(Bool?)
dspark_path = nil.as(String?)
profile = "fast"
kv_cache = nil.as(ML::GGUF::Inkling2KVCache?)
progressive_p4 = false
depth_speculation = false
loopcd_mode = nil.as(ML::GGUF::Inkling2LoopCD::Mode?)
loopcd_strength = nil.as(Float32?)
trace_loops = false
passes = nil.as(Int32?)
prefill_tile = nil.as(Int32?)
auto_prefill_tile = false
stop_delta = nil.as(Float32?)
help = false

parser = OptionParser.new
parser.banner = "Usage: ./build/inkling2_generate --model PATH --prompt TEXT [options]"
parser.on("--model PATH", "Inkling 2 Mini or TML-d24-varloop-research GGUF path (required)") { |value| model_path = value }
parser.on("--prompt TEXT", "One user text message") { |value| prompt_text = value }
parser.on("--token-ids CSV", "Force prompt token IDs instead of tokenizing --prompt") { |value| forced_ids = parse_token_id_csv(value) }
parser.on("--token-ids-file PATH", "Read exact prompt token IDs from a JSON array") { |value| token_ids_file = value }
parser.on("--save-prefix-snapshot DIR", "Save a QBit P4 prefix to a new directory and exit") { |value| save_prefix_snapshot = value }
parser.on("--tokens N", "Maximum new tokens (default: 32)") { |value| max_new_tokens = parse_cli_integer(value, "--tokens") }
parser.on("--context N", "Model context size (default: 2048)") { |value| context = parse_cli_integer(value, "--context") }
parser.on("--cpu", "Force CPU inference; Metal is the default on Darwin unless built with -Dcpu_only") { force_cpu = true }
parser.on("--staged-metal", "Use the staged Metal backend with token-by-token prefill") { staged_metal = true }
parser.on("--raw", "Use --prompt as a raw completion, without the chat template") { raw_prompt = true }
parser.on("--passes N", "Pass override for variable-loop checkpoints; defaults to checkpoint depth") { |value| passes = parse_cli_integer(value, "--passes") }
parser.on("--profile PROFILE", "Prefill profile: fast or ordered (default: fast)") { |value| profile = value }
parser.on("--kv-cache FORMAT", "KV layout: fp32, fp16-global, fp16-all, or qbit-p4 (scalar fast profile)") do |value|
  kv_cache = ML::GGUF::Inkling2KVCache.parse_name(value)
end
parser.on("--progressive-p4", "Opt in to sparse QBit P4 decode on long cold prefixes") { progressive_p4 = true }
parser.on("--prefill-tile SIZE", "Override the prefill profile and tile size: auto, 1–#{ML::GGUF::Inkling2Engine::MAX_AUTO_PREFILL_TILE}, 256, 512, or #{ML::GGUF::Inkling2Engine::MAX_PREFILL_TILE}") do |value|
  auto_prefill_tile = value == "auto"
  prefill_tile = auto_prefill_tile ? nil : parse_cli_integer(value, "--prefill-tile")
end
parser.on("--stop-delta DELTA", "Research only: stop after two successive loop deltas at or below DELTA") do |value|
  stop_delta = value.to_f32? || raise ArgumentError.new("--stop-delta expects a number, got #{value.inspect}")
end
parser.on("--trace-loops", "Write position, completed_pass, and relative_delta records to stderr") { trace_loops = true }
parser.on("--print-ids", "Write generated token IDs as CSV to stderr") { print_ids = true }
parser.on("--ngram", "Verify repeated continuations in four-token blocks on fixed-depth resident Metal") { ngram = true }
parser.on("--dspark PATH", "Use native DSpark greedy drafting (mtp.safetensors)") { |value| dspark_path = value }
parser.on("--no-ngram", "Disable n-gram-assisted greedy verification") { ngram = false }
parser.on("--depth-speculation", "Draft at 3 passes and verify at 10 on resident Metal with research weights") { depth_speculation = true }
parser.on("--loopcd MODE", "LoopCD on three-pass resident Metal (logits, hidden, hidden-blocks)") do |value|
  loopcd_mode = case value
                when "logits"        then ML::GGUF::Inkling2LoopCD::Mode::Logits
                when "hidden"        then ML::GGUF::Inkling2LoopCD::Mode::Hidden
                when "hidden-blocks" then ML::GGUF::Inkling2LoopCD::Mode::HiddenBlocks
                else
                  raise ArgumentError.new("--loopcd must be logits, hidden, or hidden-blocks")
                end
end
parser.on("--loopcd-strength FLOAT", "LoopCD guidance weight (default: 0.25, zero disables it)") do |value|
  loopcd_strength = value.to_f32? || raise ArgumentError.new("--loopcd-strength expects a number, got #{value.inspect}")
end
parser.on("--help", "Show this help") { help = true }

begin
  parser.parse
rescue ex : Exception
  STDERR.puts("inkling2_generate: #{ex.message}")
  STDERR.puts(parser)
  exit 2
end

if help
  puts parser
  exit 0
end

begin
  raise ArgumentError.new("--model is required") unless model_path
  model = model_path.not_nil!
  raise ArgumentError.new("model not found: #{model}") unless File.exists?(model)
  unless {prompt_text, forced_ids, token_ids_file}.count { |input| !input.nil? } == 1
    raise ArgumentError.new("Specify exactly one of --prompt, --token-ids, or --token-ids-file")
  end
  if ids_path = token_ids_file
    forced_ids = File.open(ids_path, "r") { |file| Array(Int32).from_json(file) }
  end
  raise ArgumentError.new("--raw requires --prompt") if raw_prompt && forced_ids
  raise ArgumentError.new("--tokens must be zero or greater") if max_new_tokens < 0
  raise ArgumentError.new("--context must be greater than zero") if context <= 0
  raise ArgumentError.new("--profile must be fast or ordered") unless profile.in?({"fast", "ordered"})
  if pass_count = passes
    raise ArgumentError.new("--passes must be greater than zero") if pass_count <= 0
  end

  strength = loopcd_strength
  if strength && !loopcd_mode
    raise ArgumentError.new("--loopcd-strength requires --loopcd")
  end
  loopcd = if mode = loopcd_mode
             ML::GGUF::Inkling2LoopCD.new(mode, strength || ML::GGUF::Inkling2LoopCD::DEFAULT_STRENGTH)
           end

  engine = nil.as(ML::GGUF::Inkling2Engine?)
  begin
    use_metal = false
    {% if flag?(:darwin) && !flag?(:cpu_only) %}
      use_metal = !force_cpu
    {% end %}

    trace = if trace_loops
              ->(position : Int32, completed_pass : Int32, relative_delta : Float32) do
                STDERR.puts("loop_trace position=#{position} completed_pass=#{completed_pass} relative_delta=#{relative_delta}")
              end
            else
              nil
            end

    parsed_cache = kv_cache
    cache_layout = parsed_cache || ML::GGUF::Inkling2KVCache.from_env? ||
                   (progressive_p4 ? ML::GGUF::Inkling2KVCache::QbitP4 : ML::GGUF::Inkling2KVCache::F32)
    if save_prefix_snapshot && !cache_layout.qbit_p4?
      raise ArgumentError.new("--save-prefix-snapshot requires --kv-cache qbit-p4")
    end
    fast_prefill = profile == "fast" && (cache_layout.qbit_p4? || (!prefill_tile && !auto_prefill_tile))
    verify_ngram = depth_speculation ? (ngram || false) : ngram
    ENV["INKLING2_PREFILL_ATTENTION"] = "ordered" if profile == "ordered"
    engine = ML::GGUF::Inkling2Engine.new(model, context, metal: use_metal, resident: !staged_metal,
      passes: passes, trace: trace, stop_delta: stop_delta, prefill_tile: prefill_tile,
      auto_prefill_tile: auto_prefill_tile, fast_prefill: fast_prefill, greedy_verifier: verify_ngram,
      depth_speculation: depth_speculation, loopcd: loopcd, dspark_path: dspark_path, kv_cache: cache_layout,
      progressive_p4: progressive_p4)
    tokenizer = ML::GGUF::Inkling2Tokenizer.from_gguf(engine.weights.gguf)
    prompt_ids = if ids = forced_ids
                   ids
                 else
                   text = prompt_text.not_nil!
                   raw_prompt ? tokenizer.encode(text) : tokenizer.encode_chat([{"user", text}])
                 end

    raise ArgumentError.new("prompt token sequence is empty") if prompt_ids.empty?
    prompt_ids.each do |id|
      raise ArgumentError.new("prompt token id #{id} is outside 0...#{tokenizer.vocab.size}") if id < 0 || id >= tokenizer.vocab.size
    end
    if snapshot_path = save_prefix_snapshot
      engine.save_prefix_snapshot(snapshot_path, prompt_ids)
      STDERR.puts("Saved Inkling 2 snapshot for #{prompt_ids.size} tokens")
    else
      if prompt_ids.size.to_i64 + max_new_tokens > context
        raise ArgumentError.new("prompt (#{prompt_ids.size}) plus requested output (#{max_new_tokens}) exceeds context (#{context})")
      end

      generated_ids = [] of Int32
      if max_new_tokens > 0
        dspark = engine.dspark? && max_new_tokens >= ML::GGUF::Inkling2GreedyDecode::MIN_DSPARK_COMPLETION
        logits = if cache_layout.qbit_p4?
                   engine.prefill_request(prompt_ids, completion_tokens: max_new_tokens)[0]
                 else
                   engine.disable_dspark unless dspark
                   engine.prefill(prompt_ids)
                 end
        first_id = ML::GGUF::Inkling2Engine.greedy_token_id(logits)
        generated_ids = ML::GGUF::Inkling2GreedyDecode.generate(engine, prompt_ids, first_id,
          max_new_tokens, tokenizer.eos_id, ngram: engine.greedy_verifier?,
          depth_speculation: depth_speculation, dspark: dspark).ids
      end

      STDERR.puts("backfilled_core_passes=#{engine.backfilled_passes}") if trace_loops && stop_delta
      STDERR.puts("generated_token_ids=#{generated_ids.join(',')}") if print_ids
      puts tokenizer.decode(generated_ids)
    end
  ensure
    engine.try(&.close)
  end
rescue ex : Exception
  STDERR.puts("inkling2_generate: #{ex.message}")
  exit 1
end
