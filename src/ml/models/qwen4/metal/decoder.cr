require "../checkpoint"
require "../cpu/attention"
require "../mixing"
require "../cpu/recurrent"
require "./graph"
require "./mtp/draft"
require "./mtp/auto_policy"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # One raw-text sequence with ordered prefill and autoregressive steps.
    class Decoder
      DEFAULT_CONTEXT            =     128
      SHORT_CONTEXT_LIMIT        =   2_056
      FP32_KV_CONTEXT_LIMIT      =  32_768
      MAX_CONTEXT                = 262_144
      MAX_PREFILL_BATCH          = Graph::MAX_PREFILL_BATCH
      FAST_PREFILL_BATCHES       = {MAX_PREFILL_BATCH, 1024, 1536, Graph::MAX_FAST_PREFILL_BATCH}
      MAX_WINDOWED_PREFILL_BATCH = Graph::MAX_WINDOWED_PREFILL_BATCH
      MAX_MTP_PREFILL_BATCH      = Graph::MAX_MTP_PREFILL_BATCH

      private struct LayerWeights
        def initialize(@weights : MappedWeights, layer : Int32)
          @prefix = "blk.#{layer}."
        end

        def project(name : String, input : Array(Float32)) : Array(Float32)
          @weights.project(@prefix + name, input)
        end

        def vector(name : String) : Array(Float32)
          @weights.vector(tensor_name(name))
        end

        def tensor_name(name : String) : String
          @prefix + name
        end
      end

      private record AttentionLayer, config : AttentionConfig, state : AttentionState

      getter position = 0
      getter vocab_size : Int32
      getter mtp_auto_fallback_position : Int32? = nil

      @failed = false
      @previous : Int32? = nil
      @previous_previous : Int32? = nil
      @journal_path : String? = nil
      @journal_position = 0
      @hidden : Int32
      @streams : Int32
      @rank : Int32
      @eps : Float32
      @ple_layer : Int32
      @ple_elements : Int32
      @ple_bytes : Bytes
      @ple_token_bytes : Int32
      @weights : MappedWeights
      @layers : Array(Recurrent::Block | AttentionLayer)
      @ple : Mixing::PleTransform? = nil
      @graph : Graph? = nil
      @draft : Mtp::DraftGraph? = nil
      @metal_configs : Array(Graph::Config)? = nil
      @closed = false
      @norms = {} of String => Mixing::Streams

      def initialize(@checkpoint : Checkpoint, @context : Int32, *, @resident_weights : Bool = false,
                     metal_graph : Bool = false, @staging_pread : Bool = false, @prefill_batch : Int32 = 1,
                     @mtp : Bool = false, @fast_prefill : Bool = false, @kv_f16 : Bool = false,
                     cache_dense_weights : Bool = false)
        raise ArgumentError.new("Qwen4 context must be 1..#{MAX_CONTEXT}") unless @context.in?(1..MAX_CONTEXT)

        if @context > SHORT_CONTEXT_LIMIT && !metal_graph
          raise ArgumentError.new("Qwen4 context beyond #{SHORT_CONTEXT_LIMIT} requires the Metal graph")
        end

        if staging_pread && (!metal_graph || resident_weights)
          raise ArgumentError.new("Qwen4 pread staging requires the windowed Metal graph")
        end
        if cache_dense_weights && (!metal_graph || resident_weights)
          raise ArgumentError.new("Qwen4 dense weight caching requires the windowed Metal graph")
        end

        raise ArgumentError.new("Qwen4 FP16 KV requires the Metal graph") if kv_f16 && !metal_graph
        if @context > FP32_KV_CONTEXT_LIMIT && !kv_f16
          raise ArgumentError.new("Qwen4 context beyond #{FP32_KV_CONTEXT_LIMIT} requires FP16 KV")
        end
        if @fast_prefill && !(metal_graph && resident_weights && @prefill_batch.in?(FAST_PREFILL_BATCHES))
          raise ArgumentError.new("Qwen4 fast prefill requires the resident Metal graph with batch #{FAST_PREFILL_BATCHES.join(" or ")}")
        end

        max_prefill_batch = metal_graph ? Graph.max_prefill_batch(resident_weights, mtp, fast_prefill: @fast_prefill) : 1
        unless @prefill_batch.in?(1..max_prefill_batch)
          raise ArgumentError.new("Qwen4 prefill batch must be 1..#{max_prefill_batch} for this mode")
        end

        if mtp && !(metal_graph && resident_weights && @prefill_batch >= 2)
          raise ArgumentError.new("Qwen4 MTP requires the resident Metal graph and a prefill batch of at least two")
        end

        gguf = @checkpoint.backbone
        if @context > positive(gguf, "context_length")
          raise ArgumentError.new("Qwen4 context exceeds the GGUF context length")
        end
        @hidden = positive(gguf, "embedding_length")
        @streams = positive(gguf, "hyper_connection.count")
        @rank = positive(gguf, "hyper_connection.low_rank")
        @eps = (gguf.get_float("qwen4exp.attention.layer_norm_rms_epsilon") || 0.0).to_f32
        unless @hidden == 2048 && @streams == 4 && @rank == 256 && @eps.finite? && @eps > 0_f32
          raise ArgumentError.new("Unsupported Qwen4 text dimensions")
        end

        blocks = positive(gguf, "block_count")
        layer_count = blocks - positive(gguf, "nextn_predict_layers")
        recurrent = gguf.get_bool_array("qwen4exp.attention.recurrent_layers")
        ratios = gguf.get_int_array("qwen4exp.attention.compress_ratios")
        ple_layers = gguf.get_int_array("qwen4exp.ple.layers")
        unless layer_count == 40 && recurrent && recurrent.size == blocks &&
               ratios && ratios.size == blocks &&
               ple_layers && ple_layers.size == 1 && ple_layers.first.in?(0...layer_count)
          raise ArgumentError.new("Unsupported Qwen4 layer layout")
        end
        @ple_layer = ple_layers.first.to_i32
        @ple_elements = @checkpoint.ple_index.head_dim * @checkpoint.ple_index.heads
        @ple_token_bytes = @checkpoint.ple_row_bytes * @checkpoint.ple_index.heads
        @ple_bytes = Bytes.new(@ple_token_bytes * @prefill_batch)

        output = gguf.tensor("output.weight")
        unless output && output.dims.size == 2 && output.dims[0] == @hidden && output.dims[1].in?(1..Int32::MAX)
          raise ArgumentError.new("Invalid Qwen4 output head")
        end
        @vocab_size = output.dims[1].to_i32

        recurrent_config = Recurrent::Config.new(
          state_size: positive(gguf, "ssm.state_size"),
          group_count: positive(gguf, "ssm.group_count"),
          time_step_rank: positive(gguf, "ssm.time_step_rank"),
          inner_size: positive(gguf, "ssm.inner_size"),
          conv_kernel: positive(gguf, "ssm.conv_kernel"),
          rms_eps: @eps,
        )
        configs = Array(Graph::Config).new(layer_count) do |index|
          recurrent[index] ? recurrent_config : attention_config(gguf, ratios[index].to_i32)
        end
        @layers = [] of Recurrent::Block | AttentionLayer
        weights = MappedWeights.new(gguf, @hidden * @streams, @vocab_size,
          resident: resident_weights, staged: metal_graph && !resident_weights, fast_prefill: @fast_prefill,
          cache_dense_weights: cache_dense_weights)
        begin
          if metal_graph
            @metal_configs = configs
            build_metal_graph(weights, configs)
          else
            configs.each do |config|
              @layers << case config
              when Recurrent::Config then Recurrent::Block.new(config)
              when AttentionConfig   then AttentionLayer.new(config, AttentionState.new(config, @context))
              else                        raise ArgumentError.new("Invalid Qwen4 CPU layer")
              end
            end
            @ple = build_ple(weights, gguf)
          end
        rescue ex
          @graph.try &.close
          weights.close
          raise ex
        end
        @weights = weights
      end

      def close : Nil
        return if @closed
        @closed = true
        @draft.try &.close
        @graph.try &.close
        @weights.close
      end

      # Discard all request-local state while keeping the immutable GGUF mapping
      # and its Metal views. The caller must serialize requests on this decoder.
      def restart_metal_session : Nil
        raise IO::Error.new("Qwen4 decoder is closed") if @closed
        configs = @metal_configs || raise ArgumentError.new("Qwen4 session restart requires the Metal graph")

        @failed = true
        @draft.try &.close
        @draft = nil
        @graph.try &.close
        @graph = nil
        build_metal_graph(@weights, configs)
        @position = 0
        @previous = nil
        @previous_previous = nil
        @journal_path = nil
        @journal_position = 0
        @mtp_auto_fallback_position = nil
        @failed = false
      end

      private def build_metal_graph(weights : MappedWeights, configs : Array(Graph::Config)) : Nil
        gguf = @checkpoint.backbone
        long_context = @context > SHORT_CONTEXT_LIMIT
        @graph = Graph.new(weights, configs, @context, @hidden, @streams, @rank, @eps, @vocab_size,
          @ple_layer, @ple_elements, positive(gguf, "ple.conv_kernel"), positive(gguf, "ple.ngram_size"),
          resident: @resident_weights, staging_pread: @staging_pread, prefill_batch: @prefill_batch, mtp: @mtp,
          fast_prefill: @fast_prefill, kv_f16: @kv_f16, batched_sparse: long_context)
        if @mtp
          @draft = Mtp::DraftGraph.new(weights, @context,
            prefill_batch: Math.min(@prefill_batch, MAX_MTP_PREFILL_BATCH),
            kv_f16: @kv_f16 && long_context, batched_sparse: long_context)
        end
      end

      def save_session(path : String) : Nil
        graph = snapshot_graph
        raise ArgumentError.new("Qwen4 session snapshot requires prefill or a decoded step") if @position == 0
        SessionSnapshot.write(path) do |snapshot|
          write_session_header(snapshot)
          graph.transfer_session(snapshot, @position)
        end
      end

      def restore_session(path : String) : Array(Float32)
        graph = snapshot_graph
        raise ArgumentError.new("Qwen4 session restore requires a fresh decoder") unless @position == 0
        position, previous, previous_previous = SessionSnapshot.read(path) do |snapshot|
          header = read_session_header(snapshot)
          # A failed or incomplete transfer can leave private buffers partially restored.
          @failed = true
          graph.transfer_session(snapshot, header[0])
          header
        end
        finish_session_restore(graph, position, previous, previous_previous)
      end

      def save_session_journal(path : String) : Nil
        graph = snapshot_graph
        raise ArgumentError.new("Qwen4 session journal requires prefill or a decoded step") if @position == 0
        directory = File.expand_path(path)
        if bound = @journal_path
          raise ArgumentError.new("Decoder is bound to another Qwen4 session journal") unless bound == directory
        else
          FileUtils.mkdir_p(File.dirname(directory))
          Dir.mkdir(directory)
          @journal_path = directory
        end
        start = @journal_position
        return if start == @position
        SessionSnapshot.write(journal_segment(directory, start), journal: true) do |snapshot|
          snapshot.write_int(start)
          write_session_header(snapshot)
          graph.transfer_session(snapshot, @position, start: start)
        end
        @journal_position = @position
      end

      def restore_session_journal(path : String) : Array(Float32)
        graph = snapshot_graph
        raise ArgumentError.new("Qwen4 session restore requires a fresh decoder") unless @position == 0
        directory = File.expand_path(path)
        unless File.info?(directory, false).try(&.directory?)
          raise ArgumentError.new("Qwen4 session journal must be a non-symlink directory")
        end
        segments = Dir.children(directory).select { |name| name.ends_with?(".q4sj") }.sort!
        raise ArgumentError.new("Qwen4 session journal has no committed segments") if segments.empty?

        position = 0
        previous = previous_previous = -1
        segments.each_with_index do |name, index|
          segment = journal_segment(directory, position)
          unless File.basename(segment) == name
            raise ArgumentError.new("Qwen4 session journal contains a gap or invalid segment name")
          end
          start = position
          position, previous, previous_previous = SessionSnapshot.read(segment, journal: true) do |snapshot|
            unless snapshot.read_int == start
              raise ArgumentError.new("Qwen4 session journal segment starts at the wrong position")
            end
            header = read_session_header(snapshot)
            unless header[0] > start
              raise ArgumentError.new("Qwen4 session journal segment does not advance the position")
            end
            @failed = true
            graph.transfer_session(snapshot, header[0], start: start, restore_state: index == segments.size - 1)
            header
          end
        end
        logits = finish_session_restore(graph, position, previous, previous_previous)
        @journal_path = directory
        @journal_position = position
        logits
      end

      private def journal_segment(directory : String, start : Int32) : String
        File.join(directory, start.to_s.rjust(10, '0') + ".q4sj")
      end

      private def write_session_header(snapshot : SessionSnapshot) : Nil
        transfer_shard_info(snapshot)
        snapshot.write_int(@context)
        snapshot.write_int(@prefill_batch)
        snapshot.write_int(snapshot_mode)
        snapshot.write_int(@position)
        snapshot.write_int(@previous.not_nil!)
        snapshot.write_int(@previous_previous || -1)
      end

      private def read_session_header(snapshot : SessionSnapshot) : Tuple(Int32, Int32, Int32)
        transfer_shard_info(snapshot)
        unless snapshot.read_int == @context &&
               snapshot.read_int == @prefill_batch && snapshot.read_int == snapshot_mode
          raise ArgumentError.new("Qwen4 snapshot graph configuration differs")
        end
        count = snapshot.read_int
        last = snapshot.read_int
        earlier = snapshot.read_int
        valid_earlier = count == 1 ? earlier == -1 : earlier.in?(0...@vocab_size)
        unless count.in?(1..@context) && last.in?(0...@vocab_size) && valid_earlier
          raise IO::Error.new("Invalid Qwen4 snapshot position or token history")
        end
        {count, last, earlier}
      end

      private def finish_session_restore(graph : Graph, position : Int32, previous : Int32, previous_previous : Int32) : Array(Float32)
        logits = graph.session_logits
        @position = position
        @previous = previous
        @previous_previous = previous_previous < 0 ? nil : previous_previous
        @failed = false
        logits
      end

      private def snapshot_graph : Graph
        raise IO::Error.new("Qwen4 session failed during an earlier token") if @failed
        raise ArgumentError.new("Qwen4 snapshots require a non-MTP Metal graph") if @draft
        @graph || raise ArgumentError.new("Qwen4 snapshots require the Metal graph")
      end

      private def snapshot_mode : Int32
        (@resident_weights ? 1 : 0) | (@fast_prefill ? 2 : 0) | (@kv_f16 ? 4 : 0)
      end

      private def transfer_shard_info(snapshot : SessionSnapshot) : Nil
        @checkpoint.shard_file_info.each do |info|
          modified = info.modification_time
          if snapshot.restoring?
            unless snapshot.read_long == info.size &&
                   snapshot.read_long == modified.to_unix &&
                   snapshot.read_int == modified.nanosecond
              raise ArgumentError.new("Qwen4 snapshot checkpoint shard size or mtime differs")
            end
          else
            snapshot.write_long(info.size)
            snapshot.write_long(modified.to_unix)
            snapshot.write_int(modified.nanosecond)
          end
        end
      end

      def advance(token : Int32, *, logits : Bool = true) : Array(Float32)?
        advance_token(token) do
          if graph = @graph
            advance_graph(graph, [token], logits)
          else
            evaluate(token, logits)
          end
        end
      end

      def advance_greedy(token : Int32) : Int32
        advance_token(token) do
          if graph = @graph
            embeddings, ple_embeddings = graph_inputs([token], nil)
            graph.advance_greedy(embeddings, ple_embeddings, @position)
          else
            self.class.greedy(evaluate(token, true).not_nil!)
          end
        end
      end

      private def advance_token(token : Int32, & : -> T) : T forall T
        raise IO::Error.new("Qwen4 session failed during an earlier token") if @failed
        raise ArgumentError.new("Qwen4 context is full") if @position >= @context
        raise ArgumentError.new("Qwen4 token ID is outside the vocabulary") unless token.in?(0...@vocab_size)

        begin
          result = yield
          @position += 1
          result
        rescue ex
          @failed = true
          raise ex
        end
      end

      def prefill(tokens : Indexable(Int32)) : Array(Float32)
        raise IO::Error.new("Qwen4 session failed during an earlier token") if @failed
        unless tokens.size.in?(1..(@context - @position)) && tokens.all? { |id| id.in?(0...@vocab_size) }
          raise ArgumentError.new("Qwen4 prompt is empty, exceeds context, or contains an invalid token")
        end
        unless graph = @graph
          (tokens.size - 1).times { |index| advance(tokens[index], logits: false) }
          return advance(tokens.last).not_nil!
        end

        end_position = @position + tokens.size
        result = nil
        begin
          each_prefill_chunk(tokens) do |chunk, packed_ple|
            logits = @position + chunk.size == end_position
            result = advance_graph(graph, chunk, logits, packed_ple: packed_ple)
            @position += chunk.size
          end
          result.not_nil!
        rescue ex
          @failed = true
          raise ex
        end
      end

      # Streams one greedy sequence. Returning false from the callback ends
      # generation, including when a proposal verifies to a stop token.
      def generate_mtp(prompt : Indexable(Int32), max_tokens : Int32, *, auto : Bool = false, &emit : Int32 -> Bool) : Nil
        raise IO::Error.new("Qwen4 session failed during an earlier token") if @failed
        draft = @draft || raise ArgumentError.new("Qwen4 MTP is disabled")
        graph = @graph.not_nil!
        unless @position == 0 && prompt.size.in?(1..@context) &&
               max_tokens.in?(1..(@context - prompt.size + 1)) &&
               prompt.all? { |id| id.in?(0...@vocab_size) }
          raise ArgumentError.new("Qwen4 MTP requires a fresh session and a valid prompt and generation length")
        end

        begin
          if auto && !Mtp::AutoPolicy.probe?(max_tokens)
            best = self.class.greedy(prefill(prompt))
            max_tokens.times do |step|
              return unless yield best
              best = advance_greedy(best) if step + 1 < max_tokens
            end
            return
          end
          if max_tokens <= 2
            token = self.class.greedy(prefill(prompt))
            if yield(token) && max_tokens == 2
              yield self.class.greedy(advance(token).not_nil!)
            end
            return
          end
          seeded = seed_mtp(graph, draft, prompt) { |first| yield first }
          return unless seeded
          input, prior = seeded

          remaining = max_tokens - 1
          policy = if auto
                     samples = StaticArray(Time::Span, 3).new(Time::Span.zero)
                     samples.size.times do |i|
                       # Consume the old capture before W1 overwrites it.
                       draft.advance([input], prior)
                       started = Time.instant
                       input = advance_mtp_greedy(graph, input, capture: true)
                       samples[i] = Time.instant - started
                       return unless yield input
                       prior = graph.captured_streams(0)
                       remaining -= 1
                     end
                     Mtp::AutoPolicy.new({samples[0], samples[1], samples[2]})
                   end
          pending : Int32? = nil
          while remaining > 0
            started = policy && remaining > 1 ? Time.instant : nil
            before_verify = @position
            previous = @previous
            candidate = if remaining > 1
                          verify_mtp_candidate(graph, draft, input, pending, prior, capture: remaining > 2)
                        else
                          advance_graph(graph, [input], false, greedy: true)
                          nil
                        end
            best = graph.greedy_id(0)
            verification_time = started.try { |time| Time.instant - time }
            continues = yield best
            resolve_started = verification_time ? Time.instant : nil
            accepted = continues && candidate == best
            if candidate
              graph.resolve_verification(before_verify, accepted)
              unless accepted
                @previous = input
                @previous_previous = previous
              end
            end
            @position += accepted ? 2 : 1

            return unless continues
            remaining -= 1
            best = graph.greedy_id(1) if accepted
            switch_to_greedy = if policy && verification_time && resolve_started
                                 policy.observe(verification_time + (Time.instant - resolve_started), accepted ? 2 : 1)
                               end
            if accepted
              return unless yield best
              remaining -= 1
            end
            break if remaining == 0

            if switch_to_greedy
              # Verification has committed every row before the last emitted ID.
              @mtp_auto_fallback_position = @position
              remaining.times do
                best = advance_mtp_greedy(graph, best)
                return unless yield best
              end
              return
            end

            input = best
            if remaining > 1
              prior = graph.captured_streams(0, accepted ? 2 : 1)
              pending = accepted ? candidate : nil
            end
          end
        rescue ex
          @failed = true
          raise ex
        end
      end

      private def advance_mtp_greedy(graph : Graph, input : Int32, *, capture : Bool = false) : Int32
        advance_graph(graph, [input], false, capture: capture, greedy: true)
        @position += 1
        graph.greedy_id(0)
      end

      private def verify_mtp_candidate(graph : Graph, draft : Mtp::DraftGraph, input : Int32,
                                       pending : Int32?, prior : ExpertProjection::View, *, capture : Bool) : Int32
        # The draft cache is one row behind after acceptance.
        draft_tokens = pending ? [pending, input] : [input]
        verify = ->(candidate : Proc(Int32)) do
          graph.verify_draft(@position, capture: capture) do
            graph_inputs([input, candidate.call], nil)
          end
        end
        draft.advance(draft_tokens, prior, score_last: true, while_scoring: verify).not_nil!
      end

      def self.greedy(logits : Indexable(Float32)) : Int32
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

      private def seed_mtp(graph : Graph, draft : Mtp::DraftGraph, prompt : Indexable(Int32),
                           & : Int32 -> Bool) : {Int32, ExpertProjection::View}?
        prior = draft.seed_residual
        input = nil
        each_prefill_chunk(prompt) do |chunk, packed_ple|
          final_chunk = @position + chunk.size == prompt.size
          logits = advance_graph(graph, chunk, final_chunk, capture: true, packed_ple: packed_ple)
          @position += chunk.size
          if final_chunk
            input = self.class.greedy(logits.not_nil!)
            # The target already has the first answer. Its captured residuals
            # stay live while the draft consumes the final prompt chunk.
            return nil unless yield(input)
          end

          offset = 0
          chunk.each_slice(draft.prefill_batch) do |draft_chunk|
            rows = graph.captured_streams(offset, draft_chunk.size)
            offset += draft_chunk.size
            tail = graph.captured_streams(offset - 1)
            carry = offset == chunk.size && !final_chunk
            draft.advance(draft_chunk, rows, leading_row: prior, save_tail: carry ? tail : nil)
            prior = carry ? draft.seed_residual(saved: true) : tail
          end
        end
        {input.not_nil!, prior}
      end

      private def each_prefill_chunk(tokens : Indexable(Int32), &) : Nil
        unless @fast_prefill && tokens.size > @prefill_batch
          tokens.each_slice(@prefill_batch) { |chunk| yield chunk, nil }
          return
        end

        chunks = tokens.each_slice(@prefill_batch)
        chunk = chunks.next.as(Array(Int32))
        data = @ple_bytes
        spare = Bytes.new(data.size)
        @previous, @previous_previous = @checkpoint.gather_ple(chunk, data, @previous, @previous_previous)
        jobs = Channel({Array(Int32), Bytes, Int32?, Int32?}).new
        results = Channel({Int32?, Int32?} | Exception).new(1)
        worker = Fiber::ExecutionContext::Isolated.new("qwen4-ple-read-ahead") do
          while job = jobs.receive?
            result = begin
              @checkpoint.gather_ple(*job)
            rescue ex
              ex
            end
            results.send(result)
          end
        end
        begin
          loop do
            following = chunks.next
            if following.is_a?(Array(Int32))
              jobs.send({following, spare[0, following.size * @ple_token_bytes], @previous, @previous_previous})
            end
            yield chunk, data
            break unless following.is_a?(Array(Int32))

            result = results.receive
            raise result if result.is_a?(Exception)
            @previous, @previous_previous = result
            chunk = following
            data, spare = spare, data
          end
        ensure
          # One buffered result lets the worker finish even if GPU execution raises.
          jobs.close
          worker.join
        end
      end

      private def advance_graph(graph : Graph, tokens : Indexable(Int32), logits : Bool, *,
                                capture : Bool = false, greedy : Bool = false, verify : Bool = false,
                                packed_ple : Bytes? = nil) : Array(Float32)?
        if @fast_prefill && !greedy && !verify && tokens.size == Graph::MAX_FAST_PREFILL_BATCH &&
           @weights.tensor("token_embd.weight").type.q5_k?
          if packed_ple.nil? && (mapped_ple = @checkpoint.mapped_ple)
            result = graph.advance_wide_prefill(tokens, mapped_ple, @position, logits, capture: capture,
              previous: @previous, previous_previous: @previous_previous)
            @previous, @previous_previous = tokens[-1], tokens[-2]
            return result
          end
          return graph.advance_wide_prefill(tokens, packed_ple_inputs(tokens, packed_ple), @position, logits, capture: capture)
        end
        embeddings, ple_embeddings = graph_inputs(tokens, packed_ple)
        graph.advance(embeddings, ple_embeddings, @position, logits, capture: capture, greedy: greedy,
          verify: verify)
      end

      private def packed_ple_inputs(tokens : Indexable(Int32), packed_ple : Bytes?) : Bytes
        return packed_ple[0, tokens.size * @ple_token_bytes] if packed_ple

        data = @ple_bytes[0, tokens.size * @ple_token_bytes]
        @previous, @previous_previous = @checkpoint.gather_ple(tokens, data, @previous, @previous_previous)
        data
      end

      private def graph_inputs(tokens : Indexable(Int32), packed_ple : Bytes?)
        data = packed_ple_inputs(tokens, packed_ple)
        mapped_embeddings = @fast_prefill && tokens.size == Graph::MAX_FAST_PREFILL_BATCH
        embeddings = tokens.map { |token| @weights.row("token_embd.weight", token, mapped: mapped_embeddings) }
        ple_embeddings = Array(Array(Float32)).new(tokens.size) do |index|
          packed = data[index * @ple_token_bytes, @ple_token_bytes]
          Dequant.dequantize(packed, TensorType::IQ4_NL, @ple_elements)
        end
        {embeddings, ple_embeddings}
      end

      private def evaluate(token : Int32, logits : Bool) : Array(Float32)?
        embedding = @weights.row("token_embd.weight", token)
        @previous, @previous_previous = @checkpoint.gather_ple([token], @ple_bytes, @previous, @previous_previous)
        ple_embedding = Dequant.dequantize(@ple_bytes, TensorType::IQ4_NL, @ple_elements)
        streams = Array.new(@streams) { embedding.dup }
        @layers.each_with_index do |layer, index|
          weights = LayerWeights.new(@weights, index)
          streams = @ple.not_nil!.apply(ple_embedding, streams) if index == @ple_layer
          attn = mix(weights, streams, "hc_attn")
          attended = case layer
                     when Recurrent::Block
                       layer.forward(attn.mixed, weights)
                     when AttentionLayer
                       Attention.forward(weights, layer.config, layer.state, attn.mixed, @position)
                     else
                       raise "Invalid Qwen4 layer"
                     end
          streams = Mixing.mhc_combine(streams, attended, attn.inject)

          ffn = mix(weights, streams, "hc_ffn")
          streams = Mixing.mhc_combine(streams, @weights.moe(index, ffn.mixed), ffn.inject)
        end
        return unless logits

        head = Mixing.mhc_pre(streams, rms_streams(@weights, "output_hc_norm.weight"),
          projection(@weights, "output_hc_down.weight"), projection(@weights, "output_hc_up.weight"), nil, @eps)
        @weights.project("output.weight", head.mixed)
      end

      private def mix(weights : LayerWeights, streams : Array(Array(Float32)), name : String) : Mixing::MixResult
        Mixing.mhc_pre_merged(streams, rms_streams(weights, name + "_norm.weight"),
          projection(weights, name + "_down_inject.weight"), projection(weights, name + "_up.weight"), @rank, @eps)
      end

      private def rms_streams(weights : MappedWeights | LayerWeights, name : String) : Mixing::Streams
        key = weights.is_a?(LayerWeights) ? weights.tensor_name(name) : name
        @norms[key] ||= weights.vector(name).each_slice(@hidden).to_a
      end

      private def projection(weights : MappedWeights | LayerWeights, name : String) : Mixing::DenseOp
        ->(input : Array(Float32)) { weights.project(name, input) }
      end

      private def build_ple(weights : MappedWeights, gguf : GGUFFile) : Mixing::PleTransform
        layer = LayerWeights.new(weights, @ple_layer)
        kernel = positive(gguf, "ple.conv_kernel")
        packed = layer.vector("ple_conv1d.weight")
        unless packed.size == kernel * @streams * @hidden
          raise ArgumentError.new("Invalid Qwen4 PLE convolution weights")
        end
        taps = Array.new(kernel) do |tap|
          Array.new(@streams * @hidden) { |channel| packed[channel * kernel + tap] }
        end
        Mixing::PleTransform.new(
          projection(layer, "ple_key.weight"), projection(layer, "ple_value.weight"),
          rms_streams(layer, "ple_norm_key.weight"), rms_streams(layer, "ple_norm_query.weight"),
          rms_streams(layer, "ple_norm_conv.weight"), taps, positive(gguf, "ple.ngram_size"), @eps,
        )
      end

      private def attention_config(gguf : GGUFFile, ratio : Int32) : AttentionConfig
        freq = (gguf.get_float("qwen4exp.rope.freq_base") || 0.0).to_f32
        head_dim = positive(gguf, "attention.key_length")
        top_k = positive(gguf, "attention.indexer.top_k")
        unless freq.finite? && freq > 0_f32 && head_dim == positive(gguf, "attention.value_length") && ratio == 4
          raise ArgumentError.new("Unsupported Qwen4 attention metadata")
        end
        AttentionConfig.new(n_embd: @hidden, n_head: positive(gguf, "attention.head_count"),
          n_head_kv: positive(gguf, "attention.head_count_kv"), head_dim: head_dim,
          index_n_head: positive(gguf, "attention.indexer.head_count"),
          index_head_dim: positive(gguf, "attention.indexer.key_length"),
          indexer_top_k: top_k, compress_ratio: ratio, rope_dim: positive(gguf, "rope.dimension_count"),
          rope_freq_base: freq, rms_eps: @eps)
      end

      private def positive(gguf : GGUFFile, suffix : String) : Int32
        key = "qwen4exp.#{suffix}"
        value = gguf.get_int(key)
        unless value && value.in?(1..Int32::MAX)
          raise ArgumentError.new("Invalid Qwen4 metadata #{key}")
        end
        value.to_i32
      end
    end
  end
{% end %}
