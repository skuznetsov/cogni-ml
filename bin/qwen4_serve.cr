require "option_parser"
require "../src/ml/serve/qwen4"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  alias Qwen4 = ML::GGUF::Qwen4
  alias Decoder = Qwen4::Metal::Decoder

  model_path = nil.as(String?)
  ple_path = nil.as(String?)
  model_id = "qwen4-35b-a3b"
  host = "127.0.0.1"
  port = 8081
  context = 8192
  windowed = false
  mtp = false

  parser = OptionParser.new do |options|
    options.banner = "Usage: ./build/qwen4_serve --model PATH --ple PATH [options]"
    options.on("--model PATH", "Qwen4 UD-IQ4_XS backbone GGUF (required)") { |value| model_path = value }
    options.on("--ple PATH", "Matching PLE GGUF shard (required)") { |value| ple_path = value }
    options.on("--model-id ID", "Model ID exposed over HTTP (default: qwen4-35b-a3b)") { |value| model_id = value }
    options.on("--host HOST", "Listen address (default: 127.0.0.1)") { |value| host = value }
    options.on("--port PORT", "Listen port (default: 8081)") { |value| port = value.to_i }
    options.on("--context N", "Token budget for prompt and completion (default: 8192)") { |value| context = value.to_i }
    options.on("--windowed-weights", "Stage expert weights in windows on memory-constrained Macs") { windowed = true }
    options.on("--mtp", "Enable native greedy MTP with resident weights") { mtp = true }
    options.on("--help", "Show this help") do
      puts options
      exit 0
    end
  end

  begin
    parser.parse
    path = model_path
    ple = ple_path
    raise ArgumentError.new("--model is required") unless path
    raise ArgumentError.new("--ple is required") unless ple
    raise ArgumentError.new("--model-id and --host must be nonempty") if model_id.empty? || host.empty?
    raise ArgumentError.new("--port must be between 1 and 65535") unless port.in?(1..65_535)
    raise ArgumentError.new("--mtp requires resident weights") if mtp && windowed
    lease = ML::Metal::ProcessLease.acquire
    begin
      raise IO::Error.new("No Metal device available") unless ML::Metal::Device.init!
      Qwen4::Checkpoint.open(path, ple) do |checkpoint|
        prefill_batch = windowed ? Decoder::MAX_WINDOWED_PREFILL_BATCH : Decoder::MAX_PREFILL_BATCH
        decoder = Decoder.new(checkpoint, context, metal_graph: true, resident_weights: !windowed,
          prefill_batch: prefill_batch, fast_prefill: !windowed, kv_f16: context > Decoder::SHORT_CONTEXT_LIMIT, mtp: mtp)
        begin
          backend = ML::Serve::Qwen4Backend.new(decoder, checkpoint, context, mtp)
          api_key = ENV["COGNI_QWEN4_API_KEY"]?.presence
          server = HTTP::Server.new(ML::Serve::OpenAI::Handler.new(backend, model_id, api_key))
          address = server.bind_tcp(host, port)
          STDERR.puts("qwen4_serve listening on http://#{address}/v1 model=#{model_id} context=#{context} mtp=#{mtp} windowed=#{windowed}")
          server.listen
        ensure
          decoder.close
        end
      end
    ensure
      lease.close
    end
  rescue ex : Exception
    STDERR.puts("qwen4_serve: #{ex.message}")
    exit 1
  end
{% else %}
  STDERR.puts("qwen4_serve requires Apple Silicon Metal")
  exit 1
{% end %}
