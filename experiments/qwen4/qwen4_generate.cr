require "option_parser"
require "../../src/ml/models/qwen4/metal/decoder"
require "../../src/ml/models/qwen35/tokenizer"
require "../../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private def qwen4_generate : Nil
    backbone_path = nil
    ple_path = nil
    prompt = nil
    tokens = 8
    context = ML::GGUF::Qwen4::Metal::Decoder::DEFAULT_CONTEXT
    trace = false
    resident_weights = false
    metal_graph = false
    staging_pread = false
    prefill_batch = 1
    OptionParser.parse do |options|
      options.banner = "Usage: qwen4-generate --backbone FILE --ple FILE --prompt TEXT [--tokens N] [--context N] [--resident-weights] [--metal-graph] [--staging-pread] [--prefill-batch N] [--trace]"
      options.on("--backbone FILE", "First UD-IQ4_XS shard") { |path| backbone_path = path }
      options.on("--ple FILE", "Second UD-IQ4_XS shard") { |path| ple_path = path }
      options.on("--prompt TEXT", "Raw text prompt") { |text| prompt = text }
      options.on("--tokens N", "Maximum number of tokens to generate (default 8)") { |value| tokens = value.to_i }
      options.on("--context N", "Context limit (default #{context}, maximum #{ML::GGUF::Qwen4::Metal::Decoder::MAX_CONTEXT})") do |value|
        context = value.to_i
      end
      options.on("--trace", "Report input and generated token IDs to stderr") { trace = true }
      options.on("--resident-weights", "Keep the backbone Metal view for this session if it fits the device budget") do
        resident_weights = true
      end
      options.on("--metal-graph", "Keep layer state and activations on Metal") { metal_graph = true }
      options.on("--staging-pread", "Read selected experts with pread in the windowed Metal graph") { staging_pread = true }
      options.on("--prefill-batch N", "Metal prefill tokens per layer command (1..#{ML::GGUF::Qwen4::Metal::Decoder::MAX_PREFILL_BATCH})") do |value|
        prefill_batch = value.to_i
      end
      options.on("-h", "--help", "Show this help") { puts options; exit 0 }
      options.unknown_args do |args|
        raise ArgumentError.new("Unexpected arguments: #{args.join(' ')}") unless args.empty?
      end
    end
    raise ArgumentError.new("--backbone is required") unless backbone_path
    backbone = backbone_path.not_nil!
    raise ArgumentError.new("--ple is required") unless ple_path
    ple = ple_path.not_nil!
    raise ArgumentError.new("--prompt is required") unless prompt
    text = prompt.not_nil!
    unless context.in?(1..ML::GGUF::Qwen4::Metal::Decoder::MAX_CONTEXT) && tokens.in?(1..context)
      raise ArgumentError.new("Expected 1 <= tokens <= context <= #{ML::GGUF::Qwen4::Metal::Decoder::MAX_CONTEXT}")
    end

    ML::GGUF::Qwen4::Checkpoint.open(backbone, ple) do |checkpoint|
      unless checkpoint.backbone.get_string("tokenizer.ggml.pre") == "qwen4"
        raise ArgumentError.new("Expected a Qwen4 GGUF tokenizer")
      end
      # The existing Qwen35 pretokenizer and whole-piece-first BPE also match Qwen4.
      tokenizer = ML::GGUF::Qwen35Tokenizer.from_gguf(checkpoint.backbone, backbone)
      input = tokenizer.encode(text)
      if input.empty? || input.size + tokens - 1 > context
        raise ArgumentError.new("Prompt and requested decode steps do not fit the Qwen4 context")
      end
      STDERR.puts "prompt_ids=#{input}" if trace

      lease = ML::Metal::ProcessLease.acquire
      begin
        raise IO::Error.new("No Metal device available") unless ML::Metal::Device.init!
        decoder = ML::GGUF::Qwen4::Metal::Decoder.new(checkpoint, context, resident_weights: resident_weights,
          metal_graph: metal_graph, staging_pread: staging_pread, prefill_batch: prefill_batch)
        begin
          unless decoder.vocab_size == tokenizer.vocab.size
            raise ArgumentError.new("Qwen4 output head and tokenizer vocabulary disagree")
          end
          logits = decoder.prefill(input)
          generated = [] of Int32
          tokens.times do |step|
            best = qwen4_greedy(logits)
            generated << best
            break if best == tokenizer.eos_id || best == tokenizer.pad_id ||
                     best == checkpoint.ple_index.eos_token_id
            STDOUT.write(tokenizer.decode_single(best).to_slice)
            STDOUT.flush
            break if step + 1 == tokens
            logits = decoder.advance(best).not_nil!
          end
          STDOUT.puts
          STDERR.puts "generated_ids=#{generated}" if trace
        ensure
          decoder.close
        end
      ensure
        lease.close
      end
    end
  end

  private def qwen4_greedy(logits : Array(Float32)) : Int32
    best_score = -Float32::INFINITY
    best = 0
    logits.each_with_index do |score, index|
      raise IO::Error.new("Qwen4 produced a non-finite logit") unless score.finite?
      if score > best_score
        best, best_score = index, score
      end
    end
    best
  end

  begin
    qwen4_generate
  rescue ex
    STDERR.puts "qwen4-generate: #{ex.message}"
    exit 1
  end
{% else %}
  STDERR.puts "qwen4-generate requires Apple Silicon Metal"
  exit 1
{% end %}
