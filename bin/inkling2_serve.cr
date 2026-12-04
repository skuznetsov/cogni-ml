require "option_parser"
require "../src/ml/serve/inkling2"

DEFAULT_CONTEXT                  = 32_768
DEFAULT_PREFIX_SNAPSHOT_LOOKBACK =     64

model_path = nil.as(String?)
model_id = "inkling-2-mini"
host = "127.0.0.1"
port = 8080
context = DEFAULT_CONTEXT
profile = "fast"
kv_cache = nil.as(ML::GGUF::Inkling2KVCache?)
progressive_p4 = false
prefix_cache_step = nil.as(Int32?)
prefix_snapshot = nil.as(String?)
retain_prefix_snapshot = nil.as(Bool?)
prefix_snapshot_lookback = nil.as(Int32?)
batch_prefix_suffix = nil.as(Bool?)
prefill_tile = nil.as(Int32?)
ngram = nil.as(Bool?)
dspark_path = nil.as(String?)
use_metal = false
{% if flag?(:darwin) && !flag?(:cpu_only) %}
  use_metal = true
{% end %}

parser = OptionParser.new do |options|
  options.banner = "Usage: ./build/inkling2_serve --model PATH [options]"
  options.on("--model PATH", "Inkling 2 Mini IQ4_NL GGUF path (required)") { |value| model_path = value }
  options.on("--model-id ID", "Model ID exposed over HTTP (default: inkling-2-mini)") { |value| model_id = value }
  options.on("--host HOST", "Listen address (default: 127.0.0.1)") { |value| host = value }
  options.on("--port PORT", "Listen port (default: 8080)") { |value| port = value.to_i }
  options.on("--context N", "Allocated model context (default: #{DEFAULT_CONTEXT})") { |value| context = value.to_i }
  options.on("--profile PROFILE", "Prefill profile: fast or ordered (default: fast)") { |value| profile = value }
  options.on("--kv-cache FORMAT", "KV layout: fp32, fp16-global, fp16-all, or qbit-p4 (default: automatic)") do |value|
    kv_cache = ML::GGUF::Inkling2KVCache.parse_name(value)
  end
  options.on("--progressive-p4", "Opt in to sparse QBit P4 decode on long cold prefixes") { progressive_p4 = true }
  options.on("--prefix-cache-step N", "Opt in to prefix snapshots every 512, 1024, or 2048 tokens") { |value| prefix_cache_step = value.to_i }
  options.on("--prefix-snapshot DIR", "Restore matching requests from a local QBit P4 prefix archive") { |value| prefix_snapshot = value }
  options.on("--retain-prefix-snapshot", "Keep the verified archive in memory (default with --prefix-snapshot)") { retain_prefix_snapshot = true }
  options.on("--no-retain-prefix-snapshot", "Reload the prefix archive from disk on each hit") { retain_prefix_snapshot = false }
  options.on("--prefix-snapshot-lookback N", "Retained suffix checkpoint distance (default: #{DEFAULT_PREFIX_SNAPSHOT_LOOKBACK}, 0 disables)") { |value| prefix_snapshot_lookback = value.to_i }
  options.on("--prefix-snapshot-batch-suffix", "Batch prefill for a retained archive (default with retention)") { batch_prefix_suffix = true }
  options.on("--no-prefix-snapshot-batch-suffix", "Replay the archive suffix one token at a time") { batch_prefix_suffix = false }
  options.on("--prefill-tile N", "Set an explicit prefill tile (for cache-off comparisons)") { |value| prefill_tile = value.to_i }
  options.on("--dspark PATH", "Use native DSpark greedy drafting (mtp.safetensors)") { |value| dspark_path = value }
  options.on("--no-ngram", "Disable n-gram-assisted greedy verification") { ngram = false }
  options.on("--cpu", "Run inference on the CPU") { use_metal = false }
  options.on("--help", "Show this help") do
    puts options
    exit 0
  end
end

engine = nil.as(ML::GGUF::Inkling2Engine?)
begin
  parser.parse
  path = model_path
  raise ArgumentError.new("--model is required") unless path
  raise ArgumentError.new("model file does not exist: #{path}") unless File.file?(path)
  raise ArgumentError.new("--model-id and --host must be nonempty") if model_id.empty? || host.empty?
  raise ArgumentError.new("--port must be between 1 and 65535") unless port.in?(1..65_535)
  raise ArgumentError.new("--profile must be fast or ordered") unless profile.in?({"fast", "ordered"})
  raise ArgumentError.new("--context must be positive") unless context > 0
  if step = prefix_cache_step
    raise ArgumentError.new("--prefix-cache-step must be 512, 1024, or 2048") unless step.in?({512, 1024, 2048})
  end

  ENV["INKLING2_PREFILL_ATTENTION"] = "ordered" if profile == "ordered"
  cache_layout = kv_cache || ML::GGUF::Inkling2KVCache.from_env?
  cache_layout ||= ML::GGUF::Inkling2KVCache::QbitP4 if progressive_p4 || prefix_snapshot
  if prefix_snapshot
    raise ArgumentError.new("--prefix-snapshot requires the qbit-p4 KV cache layout") unless cache_layout.try(&.qbit_p4?)
  end
  retain_override = retain_prefix_snapshot
  retain = retain_override.nil? ? !prefix_snapshot.nil? : retain_override
  if retain && !prefix_snapshot
    raise ArgumentError.new("--retain-prefix-snapshot requires --prefix-snapshot")
  end
  lookback_override = prefix_snapshot_lookback
  lookback = lookback_override || (retain ? DEFAULT_PREFIX_SNAPSHOT_LOOKBACK : 0)
  raise ArgumentError.new("--prefix-snapshot-lookback must be a nonnegative token count") if lookback < 0
  if lookback > 0 && !retain
    raise ArgumentError.new("--prefix-snapshot-lookback requires a retained prefix snapshot")
  end
  batch_override = batch_prefix_suffix
  batch_suffix = batch_override.nil? ? retain : batch_override
  if batch_suffix && !retain
    raise ArgumentError.new("--prefix-snapshot-batch-suffix requires a retained prefix snapshot")
  end
  engine = ML::GGUF::Inkling2Engine.new(path, context, metal: use_metal,
    fast_prefill: profile == "fast", greedy_verifier: ngram, dspark_path: dspark_path,
    prefix_cache_step: prefix_cache_step, prefill_tile: prefill_tile,
    kv_cache: cache_layout, progressive_p4: progressive_p4)
  if snapshot_path = prefix_snapshot
    engine.load_prefix_snapshot(snapshot_path, retain: retain,
      suffix_lookback: lookback > 0 ? lookback : nil, batch_suffix: batch_suffix)
  end
  backend = ML::Serve::Inkling2Backend.new(engine)
  api_key = ENV["COGNI_INKLING2_API_KEY"]?.presence
  handler = ML::Serve::OpenAI::Handler.new(backend, model_id, api_key)
  server = HTTP::Server.new(handler)
  address = server.bind_tcp(host, port)
  active_profile = engine.fast_prefill? ? "fast" : (engine.resident? ? "ordered" : "scalar")
  STDERR.puts("inkling2_serve listening on http://#{address}/v1 model=#{model_id} " +
              "context=#{engine.max_seq} passes=#{engine.passes} prefill=#{active_profile} kv=#{engine.kv_cache} " +
              "ngram=#{engine.greedy_verifier?} dspark=#{engine.dspark?} progressive_p4=#{progressive_p4}")
  if prefix_snapshot
    STDERR.puts("inkling2_serve offline prefix retain=#{retain} lookback=#{lookback} batch_suffix=#{batch_suffix}")
  end
  server.listen
rescue ex : Exception
  STDERR.puts("inkling2_serve: #{ex.message}")
  exit 1
ensure
  engine.try(&.close)
end
