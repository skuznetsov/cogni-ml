require "../src/ml/serve/qwen4"
require "../src/ml/metal/process_lease"
require "../src/ml/models/qwen_image21/scene_prompt"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  alias Qwen4 = ML::GGUF::Qwen4
  alias Decoder = Qwen4::Metal::Decoder
  alias Chat = ML::Serve::OpenAI
  CONTEXT = 8192

  # The Studio passes only local checkpoint paths in argv. Keep user text on stdin.
  begin
    raise ArgumentError.new("Expected the Qwen4 backbone and PLE shard") unless ARGV.size == 2
    input = JSON.parse(STDIN)
    lease = ML::Metal::ProcessLease.acquire
    begin
      raise IO::Error.new("No Metal device available") unless ML::Metal::Device.init!
      Qwen4::Checkpoint.open(ARGV[0], ARGV[1]) do |checkpoint|
        decoder = Decoder.new(checkpoint, CONTEXT, metal_graph: true, resident_weights: true,
          prefill_batch: Decoder::MAX_PREFILL_BATCH, fast_prefill: true, kv_f16: true, mtp: false)
        begin
          backend = ML::Serve::Qwen4Backend.new(decoder, checkpoint, CONTEXT, false)
          prompt = ML::QwenImage21::ScenePrompt.expand(input["model"].as_s, input["prompt"].as_s,
            input["width"].as_i, input["height"].as_i) do |system, user, max_tokens|
            messages = [Chat::Message.new("system", system), Chat::Message.new("user", user)]
            completion = backend.prepare(messages, Chat::Options.new(max_tokens: max_tokens))
            output = String::Builder.new
            result = completion.run { |piece| output << piece }
            raise ArgumentError.new("Incomplete scene prompt") unless result.finish_reason == "stop"
            output.to_s
          end
          puts({prompt: prompt}.to_json)
        ensure
          decoder.close
        end
      end
    ensure
      lease.close
    end
  rescue ex : Chat::RequestError
    exit(ex.code == "context_length_exceeded" ? 3 : 1)
  rescue ex : ML::Metal::ProcessLease::Unavailable
    exit 4
  rescue ex : ArgumentError
    STDERR.puts "Qwen 4 scene preparation failed: #{ex.message}"
    exit 2
  rescue ex
    STDERR.puts "Qwen 4 scene preparation failed (#{ex.class})"
    exit 1
  end
{% else %}
  abort "Qwen 4 scene preparation requires Apple Silicon Metal"
{% end %}
