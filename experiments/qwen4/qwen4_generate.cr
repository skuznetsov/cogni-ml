require "option_parser"
require "digest/sha256"
require "../../src/ml/models/qwen4/metal/decoder"
require "../../src/ml/models/qwen35/tokenizer"
require "../../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias Qwen4Decoder = ML::GGUF::Qwen4::Metal::Decoder
  private alias Qwen4MtpAutoPolicy = ML::GGUF::Qwen4::Mtp::AutoPolicy

  private def qwen4_generate : Nil
    backbone_path = nil
    ple_path = nil
    prompt = nil
    prompt_path = nil
    save_session = nil
    load_session = nil
    session_journal = nil
    tokens = 8
    context = ML::GGUF::Qwen4::Metal::Decoder::DEFAULT_CONTEXT
    trace = false
    resident_weights = false
    cache_dense_weights = false
    metal_graph = false
    staging_pread = false
    prefill_batch = 1
    mtp = false
    mtp_auto = false
    fast_prefill = false
    kv_f16 = false
    fast_batches = Qwen4Decoder::FAST_PREFILL_BATCHES
    OptionParser.parse(gnu_optional_args: true) do |options|
      options.banner = "Usage: qwen4-generate --backbone FILE --ple FILE [--prompt TEXT | --prompt-file FILE] [--load-session FILE] [--save-session FILE] [--session-journal DIR] [--tokens N] [--context N] [--resident-weights] [--metal-graph] [--cache-dense-weights] [--staging-pread] [--prefill-batch N] [--mtp[=auto]] [--fast-prefill] [--kv-f16] [--trace]"
      options.on("--backbone FILE", "First UD-IQ4_XS shard") { |path| backbone_path = path }
      options.on("--ple FILE", "Second UD-IQ4_XS shard") { |path| ple_path = path }
      options.on("--prompt TEXT", "Raw text prompt") { |text| prompt = text }
      options.on("--prompt-file FILE", "Read the raw text prompt from a file") { |path| prompt_path = path }
      options.on("--load-session FILE", "Restore a greedy Metal session, optionally appending prompt tokens") { |path| load_session = path }
      options.on("--save-session FILE", "Save greedy Metal state after prefill in a new file") { |path| save_session = path }
      options.on("--session-journal DIR", "Create or resume an incremental greedy Metal session") { |path| session_journal = path }
      options.on("--tokens N", "Maximum number of tokens to generate (default 8)") { |value| tokens = value.to_i }
      options.on("--context N", "Context limit (default #{context}, Metal graph up to #{Qwen4Decoder::MAX_CONTEXT}, other paths up to #{Qwen4Decoder::SHORT_CONTEXT_LIMIT})") do |value|
        context = value.to_i
      end
      options.on("--trace", "Report input and generated token IDs to stderr") { trace = true }
      options.on("--resident-weights", "Keep the backbone Metal view for this session if it fits the device budget") do
        resident_weights = true
      end
      options.on("--metal-graph", "Keep layer state and activations on Metal") { metal_graph = true }
      options.on("--cache-dense-weights", "Hold up to 2.25 GiB of non-expert weights in the windowed Metal graph") do
        cache_dense_weights = true
      end
      options.on("--staging-pread", "Read selected experts and PLE rows with pread in the windowed Metal graph") { staging_pread = true }
      options.on("--prefill-batch N", "Metal prefill chunk width (greedy resident up to #{Qwen4Decoder::MAX_PREFILL_BATCH}, windowed up to #{Qwen4Decoder::MAX_WINDOWED_PREFILL_BATCH}, fast prefill #{fast_batches.join(" or ")})") do |value|
        prefill_batch = value.to_i
      end
      fast_min = ML::GGUF::Qwen4::Metal::BatchProjection::FAST_PREFILL_MIN_TOKENS
      options.on("--fast-prefill", "Use faster matrix kernels on resident prefill chunks of #{fast_min} tokens or more") { fast_prefill = true }
      options.on("--kv-f16", "Store target QSA keys and values in FP16 (requires --metal-graph)") { kv_f16 = true }
      options.on("--mtp [MODE]", "Use native MTP with resident Metal. Use --mtp=auto to select by decode speed") do |mode|
        case mode
        when ""     then mtp, mtp_auto = true, false
        when "auto" then mtp, mtp_auto = false, true
        else             raise ArgumentError.new("Expected --mtp or --mtp=auto")
        end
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
    journal_exists = session_journal.try { |path| File.info?(path, false) != nil } || false
    if prompt && prompt_path || (!prompt && !prompt_path && !load_session && !journal_exists)
      raise ArgumentError.new("Specify one prompt source or an existing session")
    end
    if (load_session || save_session || session_journal) && (!metal_graph || mtp)
      raise ArgumentError.new("Qwen4 session files require the non-MTP Metal graph")
    end
    if load_session && journal_exists
      raise ArgumentError.new("Choose one existing Qwen4 session to restore")
    end
    # Journal checkpoints consume the last emitted token so it becomes part of the saved session.
    decode_steps = session_journal ? tokens : tokens - 1
    unless context.in?(1..ML::GGUF::Qwen4::Metal::Decoder::MAX_CONTEXT) && tokens.in?(1..context)
      raise ArgumentError.new("Expected 1 <= tokens <= context <= #{ML::GGUF::Qwen4::Metal::Decoder::MAX_CONTEXT}")
    end

    if context > Qwen4Decoder::SHORT_CONTEXT_LIMIT && !metal_graph
      raise ArgumentError.new("Qwen4 context beyond #{Qwen4Decoder::SHORT_CONTEXT_LIMIT} requires the Metal graph")
    end

    raise ArgumentError.new("--kv-f16 requires --metal-graph") if kv_f16 && !metal_graph
    if context > Qwen4Decoder::FP32_KV_CONTEXT_LIMIT && !kv_f16
      raise ArgumentError.new("Qwen4 context beyond #{Qwen4Decoder::FP32_KV_CONTEXT_LIMIT} requires --kv-f16")
    end
    if cache_dense_weights && (!metal_graph || resident_weights)
      raise ArgumentError.new("--cache-dense-weights requires --metal-graph with windowed weights")
    end
    if fast_prefill && !(metal_graph && resident_weights && prefill_batch.in?(fast_batches) && !staging_pread)
      raise ArgumentError.new("--fast-prefill requires --metal-graph --resident-weights and --prefill-batch #{fast_batches.join(" or ")}")
    end

    mtp_batch = 2..Qwen4Decoder::MAX_MTP_PREFILL_BATCH
    mtp_eligible = metal_graph && resident_weights && (fast_prefill || prefill_batch.in?(mtp_batch)) && !staging_pread
    if mtp && !mtp_eligible
      raise ArgumentError.new("--mtp requires --metal-graph --resident-weights and --prefill-batch #{mtp_batch}, or --fast-prefill")
    end

    ML::GGUF::Qwen4::Checkpoint.open(backbone, ple, ple_mmap: !staging_pread) do |checkpoint|
      unless checkpoint.backbone.get_string("tokenizer.ggml.pre") == "qwen4"
        raise ArgumentError.new("Expected a Qwen4 GGUF tokenizer")
      end
      # The existing Qwen35 pretokenizer and whole-piece-first BPE also match Qwen4.
      tokenizer = ML::GGUF::Qwen35Tokenizer.from_gguf(checkpoint.backbone, backbone)
      text = prompt
      if path = prompt_path
        text = File.read(path)
      end
      input = text ? tokenizer.encode(text) : [] of Int32
      if (text && input.empty?) || input.size + decode_steps > context
        raise ArgumentError.new("Prompt and requested decode steps do not fit the Qwen4 context")
      end
      STDERR.puts "prompt_ids=#{input}" if trace

      draft_projection = checkpoint.backbone.tensor("blk.40.nextn.eh_proj.weight") if mtp_auto
      use_auto = mtp_auto && mtp_eligible && !(load_session || save_session || session_journal) &&
                 Qwen4MtpAutoPolicy.probe?(tokens) && !draft_projection.nil? &&
                 checkpoint.backbone.get_int("qwen4exp.nextn_predict_layers") == 1_i64
      if trace && mtp_auto
        STDERR.puts "mtp_auto_initial=#{use_auto ? "probe" : "greedy"}"
        if draft_projection
          sample = Bytes.new(4096)
          checkpoint.backbone.read_tensor_range(draft_projection, 0_i64, sample)
          STDERR.puts "mtp_eh_sample_sha256=#{Digest::SHA256.hexdigest(sample)}"
        end
      end

      lease = ML::Metal::ProcessLease.acquire
      begin
        raise IO::Error.new("No Metal device available") unless ML::Metal::Device.init!
        decoder = ML::GGUF::Qwen4::Metal::Decoder.new(checkpoint, context, resident_weights: resident_weights,
          metal_graph: metal_graph, staging_pread: staging_pread, prefill_batch: prefill_batch, mtp: mtp || use_auto,
          fast_prefill: fast_prefill, kv_f16: kv_f16, cache_dense_weights: cache_dense_weights)
        begin
          unless decoder.vocab_size == tokenizer.vocab.size
            raise ArgumentError.new("Qwen4 output head and tokenizer vocabulary disagree")
          end
          generated = [] of Int32
          emit = ->(best : Int32) do
            generated << best
            stop = best == tokenizer.eos_id || best == tokenizer.pad_id || best == checkpoint.ple_index.eos_token_id
            unless stop
              STDOUT.write(tokenizer.decode_single(best).to_slice)
              STDOUT.flush
            end
            !stop
          end
          if mtp || use_auto
            decoder.generate_mtp(input, tokens, auto: use_auto) { |best| emit.call(best) }
            if trace && (position = decoder.mtp_auto_fallback_position)
              STDERR.puts "mtp_auto_fallback_position=#{position}"
            end
          else
            logits = begin
              if path = load_session
                decoder.restore_session(path)
              elsif journal_exists
                decoder.restore_session_journal(session_journal.not_nil!)
              end
            rescue ex : ArgumentError | IO::Error
              raise IO::Error.new("Could not restore Qwen4 cache: #{ex.message}. Rebuild it from the original session.")
            end
            if decoder.position + input.size + decode_steps > context
              raise ArgumentError.new("Session, prompt and requested decode steps do not fit the Qwen4 context")
            end
            logits = decoder.prefill(input) unless input.empty?
            if path = save_session
              decoder.save_session(path)
            end
            if path = session_journal
              decoder.save_session_journal(path)
            end
            best = Qwen4Decoder.greedy(logits.not_nil!)
            tokens.times do |step|
              break unless emit.call(best)
              break if step + 1 == tokens && !session_journal
              best = decoder.advance_greedy(best)
            end
            if path = session_journal
              decoder.save_session_journal(path)
            end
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
