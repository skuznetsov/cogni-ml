require "option_parser"
require "../src/ml/serve/inkling2"

DEFAULT_CONTEXT = 32_768

model_path = nil.as(String?)
model_id = "inkling-2-mini"
host = "127.0.0.1"
port = 8080
context = DEFAULT_CONTEXT
profile = "fast"
kv_cache = nil.as(ML::GGUF::Inkling2KVCache?)
prefix_cache_step = nil.as(Int32?)
prefix_snapshot = nil.as(String?)
retain_prefix_snapshot = false
prefix_snapshot_lookback = nil.as(Int32?)
batch_prefix_suffix = false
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
  options.on("--kv-cache FORMAT", "KV layout: fp32, fp16-global, fp16-all, or qbit-p4 (scalar fast profile)") do |value|
    kv_cache = ML::GGUF::Inkling2KVCache.parse_name(value)
  end
  options.on("--prefix-cache-step N", "Opt in to prefix snapshots every 512, 1024, or 2048 tokens") { |value| prefix_cache_step = value.to_i }
  options.on("--prefix-snapshot DIR", "Restore matching requests from a local QBit P4 prefix archive") { |value| prefix_snapshot = value }
  options.on("--retain-prefix-snapshot", "Keep the verified prefix archive in memory across matching requests") { retain_prefix_snapshot = true }
  options.on("--prefix-snapshot-lookback N", "Checkpoint a retained QBit suffix N tokens before the prompt end") { |value| prefix_snapshot_lookback = value.to_i }
  options.on("--prefix-snapshot-batch-suffix", "Batch prefill for a retained QBit prefix archive") { batch_prefix_suffix = true }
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
  parsed_cache = kv_cache
  cache_layout = parsed_cache || ML::GGUF::Inkling2KVCache.from_env
  if prefix_snapshot && !cache_layout.qbit_p4?
    raise ArgumentError.new("--prefix-snapshot requires --kv-cache qbit-p4")
  end
  if retain_prefix_snapshot && !prefix_snapshot
    raise ArgumentError.new("--retain-prefix-snapshot requires --prefix-snapshot")
  end
  if lookback = prefix_snapshot_lookback
    unless retain_prefix_snapshot && lookback > 0
      raise ArgumentError.new("--prefix-snapshot-lookback requires --retain-prefix-snapshot and a positive token count")
    end
  end
  if batch_prefix_suffix
    unless retain_prefix_snapshot
      raise ArgumentError.new("--prefix-snapshot-batch-suffix requires --retain-prefix-snapshot")
    end
    if prefix_snapshot_lookback
      raise ArgumentError.new("--prefix-snapshot-batch-suffix cannot be combined with --prefix-snapshot-lookback")
    end
  end
  engine = ML::GGUF::Inkling2Engine.new(path, context, metal: use_metal,
    fast_prefill: profile == "fast", greedy_verifier: ngram, dspark_path: dspark_path,
    prefix_cache_step: prefix_cache_step, prefill_tile: prefill_tile,
    kv_cache: cache_layout)
  if snapshot_path = prefix_snapshot
    engine.load_prefix_snapshot(snapshot_path, retain: retain_prefix_snapshot,
      suffix_lookback: prefix_snapshot_lookback, batch_suffix: batch_prefix_suffix)
  end
  backend = ML::Serve::Inkling2Backend.new(engine)
  api_key = ENV["COGNI_INKLING2_API_KEY"]?.presence
  handler = ML::Serve::OpenAI::Handler.new(backend, model_id, api_key)
  server = HTTP::Server.new(handler)
  address = server.bind_tcp(host, port)
  active_profile = engine.fast_prefill? ? "fast" : (engine.resident? ? "ordered" : "scalar")
  STDERR.puts("inkling2_serve listening on http://#{address}/v1 model=#{model_id} " +
              "context=#{engine.max_seq} passes=#{engine.passes} prefill=#{active_profile} ngram=#{engine.greedy_verifier?} dspark=#{engine.dspark?}")
  server.listen
rescue ex : Exception
  STDERR.puts("inkling2_serve: #{ex.message}")
  exit 1
ensure
  engine.try(&.close)
end
