require "./weights"
require "./kv_cache"
require "./loopcd"
require "./matmul"
require "./cpu/attention"

{% if flag?(:darwin) && !flag?(:cpu_only) %}
  require "./metal/resident"
{% end %}
{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "./offline_prefix"
{% end %}

module ML::GGUF
  module Inkling2Math
    extend self

    DEPTH_EPS = 1e-6_f32

    def rms_norm(input : Array(Float32), eps : Float32, weight : Array(Float32)? = nil) : Array(Float32)
      mean_square = input.sum(0.0) { |value| value.to_f64 * value } / input.size
      scale = (1.0 / Math.sqrt(mean_square + eps)).to_f32
      if weight
        Array(Float32).new(input.size) { |i| input[i] * scale * weight[i] }
      else
        input.map { |value| value * scale }
      end
    end

    def normalize_bank(bank : Array(Array(Float32))) : Array(Array(Float32))
      bank.map { |state| rms_norm(state, DEPTH_EPS) }
    end

    # Depth attention uses normalized block states for both keys and values.
    def depth_mix(bank : Array(Array(Float32)), queries : Array(Float32)) : Array(Array(Float32))
      width = bank.first.size
      scale = (1.0 / Math.sqrt(width)).to_f32
      Array(Array(Float32)).new(queries.size // width) do |query|
        start = query * width
        scores = bank.map do |state|
          dot = 0_f32
          width.times { |i| dot += state[i] * queries[start + i] }
          dot * scale
        end
        max = scores.max
        scores.map! { |score| Math.exp(score - max) }
        sum = scores.sum
        result = Array(Float32).new(width, 0_f32)
        bank.each_with_index do |state, i|
          weight = scores[i] / sum
          width.times { |j| result[j] += weight * state[j] }
        end
        result
      end
    end

    def relative_delta(previous : Array(Array(Float32)), current : Array(Array(Float32))) : Float32
      change = 0.0
      energy = 0.0
      previous.each_with_index do |state, row|
        state.each_with_index do |value, i|
          difference = current[row][i].to_f64 - value
          change += difference * difference
          energy += value.to_f64 * value
        end
      end
      (Math.sqrt(change) / Math.max(Math.sqrt(energy), DEPTH_EPS)).to_f32
    end

    def below_loop_threshold?(previous : Float32?, current : Float32, threshold : Float32) : Bool
      return false unless previous

      previous <= threshold && current <= threshold
    end

    def sigmoid(value : Float32) : Float32
      1_f32 / (1_f32 + Math.exp(-value))
    end

    # Correction bias affects selection; combine with the original sigmoid scores.
    def route(logits : Array(Float32), bias : Array(Float32)?, picked : Int32, scale : Float32) : Array({Int32, Float32})
      probabilities = logits.map { |logit| sigmoid(logit) }
      order = probabilities.map_with_index do |probability, id|
        score = bias ? probability + bias[id] : probability
        {-score, id}
      end
      order.sort!
      sum = 0_f32
      picked.times { |i| sum += probabilities[order[i][1]] }
      normalization = sum + 1e-20_f32
      Array({Int32, Float32}).new(picked) do |i|
        id = order[i][1]
        {id, probabilities[id] / normalization * scale}
      end
    end

    def situ(gate : Float32, up : Float32, beta : Float32, linear_beta : Float32) : Float32
      bounded_gate = beta * Math.tanh(gate / beta)
      bounded_up = linear_beta * Math.tanh(up / linear_beta)
      bounded_gate * sigmoid(gate) * bounded_up
    end
  end

  # One causal sequence. An optional threshold selects each token's exit depth.
  # A later token can extend the core history of earlier tokens on demand.
  class Inkling2Engine
    DEFAULT_PREFILL_TILE  =   32
    MAX_AUTO_PREFILL_TILE =  128
    MAX_PREFILL_TILE      = 1024
    FAST_PREFILL_TILE     = 2048

    private MAX_AUTO_APPEND_PREFILL_TILE = 512
    private DEPTH_BLOCK_ROWS             =   4

    alias LoopTrace = Proc(Int32, Int32, Float32, Nil)

    private alias CoreBank = Array(Array(Float32))
    private record PendingCore, prelude : Array(Float32), blocks : CoreBank, bank : CoreBank

    getter weights : Inkling2Weights
    getter passes : Int32
    getter position : Int32 = 0
    getter max_seq : Int32
    getter kv_cache : Inkling2KVCache
    getter backfilled_passes : Int64 = 0_i64
    getter? depth_speculation : Bool
    getter? fast_prefill : Bool
    getter? greedy_verifier : Bool

    @closed = false
    @failed = false
    @fast_prefill = false
    @greedy_verifier = false
    @greedy_verifier_auto = false
    @cold_p4_limit : Int32? = nil
    @attention : Array(Inkling2AttentionState)
    @ffn_conv : Array(Inkling2Convolution)
    @matmul : Inkling2Matmul?
    {% if flag?(:darwin) && !flag?(:cpu_only) %}
      @resident : Inkling2Resident? = nil
    {% end %}
    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      private OFFLINE_PREFIX_MIN_RESERVE = 512

      private record OfflinePrefixContinuation, capacity : Int32, ids : Array(Int32)

      @offline_prefix : Inkling2OfflinePrefix? = nil
      @offline_prefix_continuation : OfflinePrefixContinuation? = nil
    {% end %}
    @core_prefix = [] of Int32
    @pending_core = {} of Int32 => PendingCore

    # Passing nil for kv_cache selects FP16-all when the fast resident profile is available.
    def initialize(path : String, @max_seq : Int32, *, metal : Bool, resident : Bool = true, passes : Int32? = nil,
                   @trace : LoopTrace? = nil, @stop_delta : Float32? = nil,
                   prefill_tile : Int32? = nil, auto_prefill_tile : Bool = false, greedy_verifier : Bool? = false,
                   @depth_speculation : Bool = false, fast_prefill : Bool = false, loopcd : Inkling2LoopCD? = nil,
                   dspark_path : String? = nil, kv_cache : Inkling2KVCache? = Inkling2KVCache.from_env,
                   @prefix_cache_step : Int32? = nil, @progressive_p4 : Bool = false)
      @kv_cache = kv_cache || Inkling2KVCache::F32
      if @progressive_p4
        raise ArgumentError.new("Inkling 2 Progressive P4 requires the qbit-p4 KV cache") unless @kv_cache.qbit_p4?
        {% unless flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
          raise ArgumentError.new("Inkling 2 Progressive P4 requires Apple Silicon Metal")
        {% end %}
      end
      @loopcd = loopcd if loopcd && loopcd.strength > 0_f32
      if @kv_cache.qbit_p4?
        unless metal && resident && fast_prefill && !@stop_delta && !@trace && !@loopcd && !@depth_speculation
          raise ArgumentError.new("Inkling 2 QBit P4 requires fixed three-pass resident Metal fast prefill")
        end
        if @prefix_cache_step || dspark_path || greedy_verifier == true
          raise ArgumentError.new("Inkling 2 QBit P4 requires scalar decode with the in-memory prefix cache and DSpark disabled")
        end
      end
      if step = @prefix_cache_step
        raise ArgumentError.new("Inkling 2 prefix cache step must be 512, 1024, or 2048 tokens") unless step.in?({512, 1024, 2048})
        unless metal && resident && fast_prefill && !prefill_tile && !auto_prefill_tile && !@loopcd && !@depth_speculation && !@trace && !@stop_delta
          raise ArgumentError.new("Inkling 2 prefix caching requires fixed-depth resident Metal fast prefill with its own tile step")
        end
      end
      if @loopcd
        raise ArgumentError.new("Inkling 2 LoopCD requires resident Metal") unless metal && resident
        if greedy_verifier == true || @depth_speculation || @stop_delta || @trace
          raise ArgumentError.new("Inkling 2 LoopCD requires fixed-depth scalar decode without loop tracing")
        end
      end
      if greedy_verifier == true && @depth_speculation
        raise ArgumentError.new("Inkling 2 cannot combine depth speculation and n-gram verification")
      end
      if dspark_path
        unless metal && resident && !@stop_delta && !@trace && !@loopcd && !@depth_speculation
          raise ArgumentError.new("Inkling 2 DSpark requires fixed three-pass resident Metal without LoopCD or loop tracing")
        end
        raise ArgumentError.new("Inkling 2 cannot combine DSpark and n-gram verification") if greedy_verifier == true
      end
      @greedy_verifier = greedy_verifier == true
      @greedy_verifier_auto = greedy_verifier.nil? && dspark_path.nil? && !@kv_cache.qbit_p4?
      if prefill_tile && auto_prefill_tile
        raise ArgumentError.new("Inkling 2 cannot combine automatic and explicit prefill tile sizes")
      end
      valid_tile = prefill_tile && (prefill_tile.in?(1..MAX_AUTO_PREFILL_TILE) || prefill_tile.in?({256, 512, MAX_PREFILL_TILE}) || (fast_prefill && prefill_tile == FAST_PREFILL_TILE))
      if prefill_tile && !valid_tile
        allowed = fast_prefill ? "1–#{MAX_AUTO_PREFILL_TILE}, 256, 512, #{MAX_PREFILL_TILE}, or #{FAST_PREFILL_TILE}" : "1–#{MAX_AUTO_PREFILL_TILE}, 256, 512, or #{MAX_PREFILL_TILE}"
        raise ArgumentError.new("Inkling 2 prefill tile must be #{allowed} tokens")
      end
      @weights = Inkling2Weights.new(path)
      @passes, @attention, @ffn_conv, @matmul = prepare(metal, resident, passes, prefill_tile,
        auto_prefill_tile, fast_prefill, auto_kv_cache: kv_cache.nil?, dspark: !dspark_path.nil?)
      @core_prefix = Array(Int32).new(@passes, 0) if @stop_delta
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        if dspark_path
          begin
            @resident.not_nil!.install_dspark(dspark_path)
          rescue ex
            close
            raise ex
          end
        end
      {% end %}
    end

    def self.resolve_passes(configured : Int32, varying : Bool, requested : Int32?) : Int32
      passes = requested || configured
      if varying
        raise ArgumentError.new("Research checkpoint supports 1 to 10 passes in this engine") unless passes.in?(1..10)
      elsif passes != configured
        raise ArgumentError.new("This checkpoint requires #{configured} passes. Use TML-d24-varloop-research to vary them.")
      end
      passes
    end

    def self.greedy_token_id(logits : Array(Float32)) : Int32
      best_id = -1
      best_score = -Float32::INFINITY
      logits.each_with_index do |score, index|
        if score.finite? && score > best_score
          best_score = score
          best_id = index
        end
      end
      raise "Inkling 2 returned no finite logits" if best_id < 0
      best_id
    end

    def forward(token : Int32, *, logits : Bool = true) : Array(Float32)?
      evaluate_token(token) do
        {% if flag?(:darwin) && !flag?(:cpu_only) %}
          if backend = @resident
            backend.forward(token, @position, logits)
          else
            run_token(token, logits)
          end
        {% else %}
          run_token(token, logits)
        {% end %}
      end
    end

    def forward_greedy(token : Int32) : Int32
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        if (backend = @resident) && resident_greedy_top1?
          id = evaluate_token(token) { backend.forward_greedy(token, @position) }
          return require_greedy_id(id)
        end
      {% end %}
      self.class.greedy_token_id(forward(token).not_nil!)
    end

    private def evaluate_token(token : Int32, & : -> T) : T forall T
      validate_active!
      validate_token!(token)
      raise ArgumentError.new("Inkling 2 context of #{@max_seq} tokens is full") if @position >= @max_seq
      if (limit = @cold_p4_limit) && @position >= limit
        raise ArgumentError.new("Inkling 2 QBit P4 completion reserve is full")
      end

      begin
        result = yield
        @position += 1
        {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
          @offline_prefix_continuation.try(&.ids.push(token))
        {% end %}
        result
      rescue ex
        @failed = true
        raise ex
      end
    end

    # Evaluate four known continuation tokens with the serial decode numerics.
    # Commits all four to the sequence and returns the next-token logits after each.
    def decode_block4(tokens : StaticArray(Int32, 4)) : StaticArray(Array(Float32), 4)
      evaluate_block(tokens) { |backend| {backend.decode_block4(tokens, @position), tokens.size} }
    end

    # The caller supplies the exact pending token in row zero. Commit it and
    # the remaining consecutive candidates that match the target's greedy IDs.
    # Return the committed row count and the exact next pending token ID.
    def verify_greedy_block4(tokens : StaticArray(Int32, 4)) : {Int32, Int32}
      raise ArgumentError.new("Inkling 2 greedy verification was not enabled") unless @greedy_verifier
      evaluate_block(tokens) do |backend|
        rows = resident_greedy_top1? ? backend.decode_block4_greedy(tokens, @position) : backend.decode_block4(tokens, @position)
        accepted = 0
        expected = tokens[0]
        while accepted < tokens.size && tokens[accepted] == expected
          row = rows[accepted]
          expected = row.is_a?(Int32) ? require_greedy_id(row) : self.class.greedy_token_id(row)
          accepted += 1
        end
        { {accepted, expected}, accepted }
      end
    end

    # Draft after the pending target token, then commit only the matching prefix.
    # The exact next token, including EOS, is returned pending.
    def verify_dspark(first_id : Int32, width : Int32, *, eos_id : Int32) : {Array(Int32), Int32, Int32}
      validate_active!
      raise ArgumentError.new("Inkling 2 DSpark was not enabled") unless dspark?
      raise ArgumentError.new("Inkling 2 DSpark verifier width must be 2–4") unless width.in?(2..4)
      raise ArgumentError.new("Inkling 2 DSpark requires a positive prompt length") unless @position > 0
      raise ArgumentError.new("Inkling 2 DSpark block cannot start at EOS") if first_id == eos_id
      raise ArgumentError.new("Inkling 2 DSpark block exceeds the context") if width > @max_seq - @position
      validate_token!(first_id)

      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        begin
          candidates = @resident.not_nil!.draft_dspark(first_id, @position, width - 1)
          tokens = [first_id]
          candidates.each do |candidate|
            break if candidate == eos_id || candidate < 0
            tokens << candidate
          end
          verify_dspark_tokens(tokens, eos_id)
        rescue ex
          @failed = true
          raise ex
        end
      {% else %}
        raise ArgumentError.new("Inkling 2 DSpark requires resident Metal")
      {% end %}
    end

    # Verify externally proposed rows with the same commit and draft-tap
    # handling as neural proposals. The next target capture absorbs prior taps.
    def verify_dspark_history(tokens : Array(Int32), *, eos_id : Int32) : {Array(Int32), Int32, Int32}
      raise ArgumentError.new("Inkling 2 DSpark was not enabled") unless dspark?
      raise ArgumentError.new("Inkling 2 history requires four non-EOS inputs") unless tokens.size == 4 && !tokens.includes?(eos_id)

      verify_dspark_tokens(tokens, eos_id)
    end

    private def verify_dspark_tokens(tokens : Array(Int32), eos_id : Int32) : {Array(Int32), Int32, Int32}
      if tokens.size == 1
        return {tokens, 1, forward_greedy(tokens[0])}
      end
      evaluate_block(tokens) do |backend|
        rows = backend.decode_greedy_block(tokens, @position)
        accepted = 1
        expected = require_greedy_id(rows[0])
        while accepted < tokens.size && expected != eos_id && tokens[accepted] == expected
          expected = require_greedy_id(rows[accepted])
          accepted += 1
        end
        { {tokens, accepted, expected}, accepted }
      end
    end

    # Override in a same-binary comparison with the full-logit CPU scan.
    private def resident_greedy_top1? : Bool
      true
    end

    private def require_greedy_id(id : Int32) : Int32
      raise "Inkling 2 returned no finite logits" if id < 0
      id
    end

    private def evaluate_block(tokens : Indexable(Int32), &)
      validate_active!
      raise ArgumentError.new("Inkling 2 verifier width must be 2–4") unless tokens.size.in?(2..4)
      raise ArgumentError.new("Inkling 2 LoopCD supports only scalar decode") if @loopcd
      raise ArgumentError.new("Inkling 2 QBit P4 supports only scalar decode") if @kv_cache.qbit_p4?
      raise ArgumentError.new("Inkling 2 decode block exceeds the context of #{@max_seq} tokens") if tokens.size > @max_seq - @position
      tokens.each { |token| validate_token!(token) }

      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        backend = @resident || raise ArgumentError.new("Inkling 2 block decode requires fixed-depth resident Metal")
        begin
          result, accepted = yield backend
          backend.rewind_block(@position + accepted) if accepted < tokens.size
          @position += accepted
          result
        rescue ex
          @failed = true
          raise ex
        end
      {% else %}
        raise ArgumentError.new("Inkling 2 block decode requires fixed-depth resident Metal")
      {% end %}
    end

    # Force all inputs for parity checks, retaining only the requested prefix.
    def decode_depth_block4(tokens : StaticArray(Int32, 4), *, commit : Int32 = 4) : StaticArray(Array(Float32), 4)
      unless commit.in?(1..tokens.size)
        raise ArgumentError.new("Inkling 2 depth block commit must be between 1 and #{tokens.size}")
      end
      evaluate_depth_block(tokens[0], candidates: tokens) { |_, rows| {rows, commit} }
    end

    # Draft after the exact pending input, then return its accepted block prefix
    # and the next ID from the ten-pass model. EOS stays pending for the caller.
    def verify_depth_block4(first_id : Int32, *, eos_id : Int32) : {StaticArray(Int32, 4), Int32, Int32}
      raise ArgumentError.new("Inkling 2 depth block cannot start at EOS") if first_id == eos_id
      evaluate_depth_block(first_id, eos_id: eos_id) do |tokens, rows|
        accepted = 1
        expected = self.class.greedy_token_id(rows[0])
        while accepted < tokens.size && expected != eos_id && tokens[accepted] == expected
          expected = self.class.greedy_token_id(rows[accepted])
          accepted += 1
        end
        { {tokens, accepted, expected}, accepted }
      end
    end

    private def evaluate_depth_block(first_id : Int32, *, candidates : StaticArray(Int32, 4)? = nil, eos_id : Int32? = nil,
                                     & : StaticArray(Int32, 4), StaticArray(Array(Float32), 4) -> Tuple(T, Int32)) : T forall T
      validate_active!
      raise ArgumentError.new("Inkling 2 depth speculation was not enabled") unless @depth_speculation
      if DEPTH_BLOCK_ROWS > @max_seq - @position
        raise ArgumentError.new("Inkling 2 depth block exceeds the context of #{@max_seq} tokens")
      end
      if candidates
        candidates.each { |token| validate_token!(token) }
      else
        validate_token!(first_id)
      end

      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        backend = @resident.not_nil!
        tokens = candidates || StaticArray(Int32, 4).new(first_id)
        begin
          backend.begin_depth_block(@position)
          tokens.size.times do |row|
            token = tokens[row]
            needs_candidate = candidates.nil? && row < tokens.size - 1
            logits = backend.draft_depth_row(token, @position + row, logits: needs_candidate && token != eos_id)
            # A speculative EOS fills the remaining slots. The target clips the
            # retained prefix before EOS or at the first unequal candidate.
            tokens[row + 1] = logits ? self.class.greedy_token_id(logits) : token if needs_candidate
          end
          result, accepted = yield tokens, backend.verify_depth_block(@position)
          backend.finish_depth_block(@position + accepted)
          @position += accepted
          result
        rescue ex
          @failed = true
          raise ex
        end
      {% else %}
        raise ArgumentError.new("Inkling 2 depth speculation requires resident Metal")
      {% end %}
    end

    # Extend this sequence and return only its last prompt row's logits.
    def prefill(tokens : Indexable(Int32)) : Array(Float32)
      validate_active!
      raise ArgumentError.new("Inkling 2 QBit P4 has sealed this prompt for scalar decode") if @cold_p4_limit
      validate_prefill!(tokens, @position)

      begin
        {% if flag?(:darwin) && !flag?(:cpu_only) %}
          if backend = @resident
            result = backend.prefill(tokens, @position)
            @position += tokens.size
            return result
          end
        {% end %}
        result = nil
        tokens.each_with_index do |token, index|
          result = run_token(token, index == tokens.size - 1)
          @position += 1
        end
        result.not_nil!
      rescue ex
        @failed = true
        raise ex
      end
    end

    # Export the committed state of an ordinary QBit P4 prefill.
    def save_prefix_snapshot(path : String, tokens : Array(Int32)) : Nil
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        backend = offline_prefix_backend!
        raise ArgumentError.new("Cannot export with an Inkling 2 snapshot loaded") if @offline_prefix
        if tokens.size <= Inkling2ColdP4Cache::HOT_ROWS || tokens.size > @max_seq - 2
          raise ArgumentError.new("An Inkling 2 snapshot needs more than 1024 prefix tokens and room for two more rows")
        end
        raise ArgumentError.new("Inkling 2 snapshot directory already exists") if File.exists?(path)

        logits, _ = prefill_request_impl(tokens, dspark: false, completion_tokens: 2, progressive_p4: false)
        Inkling2OfflinePrefix.save(path, @weights.gguf, @max_seq, backend, tokens, logits)
      {% else %}
        raise ArgumentError.new("Inkling 2 offline snapshots require Apple Silicon Metal and QBit P4")
      {% end %}
    end

    # Pin the operator-provided archive index before accepting requests.
    def load_prefix_snapshot(path : String, *, retain : Bool = false, suffix_lookback : Int32? = nil,
                             batch_suffix : Bool = false) : Nil
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        backend = offline_prefix_backend!
        @offline_prefix = Inkling2OfflinePrefix.new(path, @weights.gguf, @max_seq, backend.offline_prefix_tile,
          config.vocab_size, retain: retain, suffix_lookback: suffix_lookback, batch_suffix: batch_suffix)
        @offline_prefix_continuation = nil
      {% else %}
        raise ArgumentError.new("Inkling 2 offline snapshots require Apple Silicon Metal and QBit P4")
      {% end %}
    end

    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      private def offline_prefix_backend! : Inkling2Resident
        validate_active!
        if @kv_cache.qbit_p4? && (backend = @resident)
          return backend
        end
        raise ArgumentError.new("Inkling 2 offline snapshots require Apple Silicon Metal and QBit P4")
      end

      private def prefill_offline_prefix(snapshot : Inkling2OfflinePrefix, backend : Inkling2Resident,
                                         tokens : Array(Int32), limit : Int32, dspark : Bool,
                                         *, progressive_p4 : Bool) : {Array(Float32), Int32}
        end_position = tokens.size + limit
        start = snapshot.rows
        if !@failed && (continuation = @offline_prefix_continuation) &&
           @position == start + continuation.ids.size
          # Only successful forwards enter this tape. The most recently emitted
          # token may still be pending at a stop, at EOS, or at the limit.
          # Leave the last prompt row for the LM head when reusing a suffix.
          common = start
          through = Math.min(@position, tokens.size - 1)
          while common < through && continuation.ids[common - start] == tokens[common]
            common += 1
          end
          if tokens.size > @position && common == @position
            start = @position
          elsif reused = backend.restore_offline_suffix(common)
            continuation.ids.truncate(0, reused - start)
            start = reused
          else
            logits = backend.restore_retained_offline_prefix
            continuation.ids.clear
          end
          if end_position > continuation.capacity
            extra = Math.min(continuation.capacity - snapshot.rows, @max_seq - continuation.capacity)
            capacity = Math.max(end_position, continuation.capacity + extra)
            backend.grow_offline_prefix(start, capacity)
            @offline_prefix_continuation = OfflinePrefixContinuation.new(capacity, continuation.ids)
          end
        else
          reset(dspark)
          capacity = end_position
          if snapshot.retain?
            reserve = Math.min(OFFLINE_PREFIX_MIN_RESERVE, @max_seq - start)
            # Leave room for the next request to grow with the same completion budget.
            capacity += Math.min(reserve, @max_seq - capacity) if snapshot.suffix_lookback
            capacity = Math.max(capacity, start + reserve)
          end
          logits = snapshot.restore(backend, capacity, progressive_p4: progressive_p4)
          if snapshot.retain?
            backend.retain_offline_prefix(start, logits)
            @offline_prefix_continuation = OfflinePrefixContinuation.new(capacity, [] of Int32)
          end
        end

        @position = start
        @cold_p4_limit = end_position
        backend.begin_progressive_p4_decode_at(tokens.size) if progressive_p4
        return {logits.not_nil!, start} if tokens.size == start

        checkpoint = snapshot.suffix_lookback.try { |lookback| tokens.size - lookback }
        if checkpoint && checkpoint > snapshot.rows && @position <= checkpoint
          advance_offline_suffix(backend, tokens, checkpoint, batch: snapshot.batch_suffix?, with_logits: false)
          backend.checkpoint_offline_suffix(@position)
        end
        logits = advance_offline_suffix(backend, tokens, tokens.size, batch: snapshot.batch_suffix?, with_logits: true)
        {logits.not_nil!, start}
      end

      private def advance_offline_suffix(backend : Inkling2Resident, tokens : Array(Int32), target : Int32,
                                         *, batch : Bool, with_logits : Bool) : Array(Float32)?
        logits = nil
        if batch
          tile_rows = Math.min(Inkling2ResidentAttention::MAX_COLD_SUFFIX_ROWS, backend.offline_prefix_tile)
          while (rows = Math.min(tile_rows, target - @position)) >= Inkling2ResidentAttention::MIN_COLD_SUFFIX_ROWS
            tile = tokens[@position, rows]
            logits = backend.prefill_cold_suffix_tile(tile, @position, with_logits: with_logits && @position + rows == target)
            # Publish the cursor and tape only after the command completes.
            @position += rows
            @offline_prefix_continuation.try(&.ids.concat(tile))
          end
        end

        while @position < target
          logits = forward(tokens[@position], logits: with_logits && @position + 1 == target)
        end
        logits
      end
    {% end %}

    # Start an independent request and report the number of restored prompt tokens.
    def prefill_request(tokens : Array(Int32), dspark : Bool = true, *, completion_tokens : Int32? = nil) : {Array(Float32), Int32?}
      prefill_request_impl(tokens, dspark, completion_tokens: completion_tokens, progressive_p4: @progressive_p4)
    end

    private def prefill_request_impl(tokens : Array(Int32), dspark : Bool, *,
                                     completion_tokens : Int32?, progressive_p4 : Bool) : {Array(Float32), Int32?}
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        if @kv_cache.qbit_p4?
          limit = completion_tokens
          unless limit && limit > 0 && limit <= @max_seq - tokens.size
            raise ArgumentError.new("Inkling 2 QBit P4 requires a completion budget within the context")
          end
          validate_prefill!(tokens, 0)
          raise "Inkling 2 engine is closed" if @closed
          backend = @resident.not_nil!
          pack = tokens.size > Inkling2ColdP4Cache::HOT_ROWS && limit > 1
          begin
            {% if flag?(:aarch64) %}
              if (snapshot = @offline_prefix) && snapshot.matches?(tokens)
                return prefill_offline_prefix(snapshot, backend, tokens, limit, dspark, progressive_p4: progressive_p4)
              end
            {% end %}
            reset(dspark)
            backend.reserve_cold_global_kv(0, tokens.size) if pack
            logits = prefill(tokens)
            if pack
              backend.pack_cold_p4(tokens.size, limit, progressive_p4: progressive_p4)
              @cold_p4_limit = tokens.size + limit
            end
            return {logits, nil}
          rescue ex
            # Some visits may already have adopted packed buffers.
            @failed = true
            raise ex
          end
        end
        if step = @prefix_cache_step
          raise "Inkling 2 engine is closed" if @closed
          validate_prefill!(tokens, 0)
          begin
            # A failed command may interrupt growth of the shared global KV.
            reset(dspark) if @failed
            logits, reused = @resident.not_nil!.prefill_request(tokens, step, dspark)
            @position = tokens.size
            return {logits, reused}
          rescue ex
            @failed = true
            raise ex
          end
        end
      {% end %}
      reset(dspark)
      {prefill(tokens), nil}
    end

    # Bytes in the active bit-plane K allocation and the sparse dispatch count.
    def progressive_p4_stats : NamedTuple(bitplane_bytes: Int64, calibration_bytes: Int64, selected_visits: Int32, calls: Int64)
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        if backend = @resident
          return backend.progressive_p4_stats
        end
      {% end %}
      {bitplane_bytes: 0_i64, calibration_bytes: 0_i64, selected_visits: 0_i32, calls: 0_i64}
    end

    def dspark? : Bool
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        @resident.try(&.dspark?) || false
      {% else %}
        false
      {% end %}
    end

    def configure_dspark_shortlist(prompt : Array(Int32), eos_id : Int32) : Nil
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        @resident.try(&.configure_dspark_shortlist(prompt, eos_id))
      {% end %}
    end

    def disable_dspark : Nil
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        @resident.try(&.disable_dspark)
      {% end %}
    end

    def resident? : Bool
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        !@resident.nil?
      {% else %}
        false
      {% end %}
    end

    def layer_visits : Int32
      visit_for_pass(@passes) + config.n_layer - config.core_end
    end

    def kv_count(visit : Int32) : Int32
      validate_visit!(visit)
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        if backend = @resident
          return backend.kv_count(visit, @position)
        end
      {% end %}
      @attention[visit].count
    end

    # A snapshot in chronological order, scoped to one physical layer visit.
    def key_value_at(visit : Int32, index : Int32) : {Array(Float32), Array(Float32), Int32}
      count = kv_count(visit)
      raise IndexError.new("Inkling 2 attention cache index out of bounds") unless 0 <= index < count
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        if backend = @resident
          return backend.key_value_at(visit, index, @position)
        end
      {% end %}
      key, value, position = @attention[visit].key_value_at(index)
      {key.dup, value.dup, position}
    end

    def draft_layer_visits : Int32
      @depth_speculation ? config.n_layer - config.core_end : 0
    end

    def draft_kv_count(visit : Int32) : Int32
      validate_draft_visit!(visit)
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        @resident.not_nil!.draft_kv_count(visit, @position)
      {% else %}
        raise ArgumentError.new("Inkling 2 depth speculation requires resident Metal")
      {% end %}
    end

    def draft_key_value_at(visit : Int32, index : Int32) : {Array(Float32), Array(Float32), Int32}
      count = draft_kv_count(visit)
      raise IndexError.new("Inkling 2 draft cache index out of bounds") unless 0 <= index < count
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        @resident.not_nil!.draft_key_value_at(visit, index, @position)
      {% else %}
        raise ArgumentError.new("Inkling 2 depth speculation requires resident Metal")
      {% end %}
    end

    def reset(dspark : Bool = true) : Nil
      raise "Inkling 2 engine is closed" if @closed

      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        @resident.try(&.reset(dspark))
      {% end %}
      @attention.each(&.reset)
      @ffn_conv.each(&.reset)
      @core_prefix.fill(0)
      @pending_core.clear
      @backfilled_passes = 0_i64
      @position = 0
      @cold_p4_limit = nil
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        @offline_prefix_continuation = nil
      {% end %}
      @failed = false
    end

    def close : Nil
      return if @closed

      @closed = true
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        @resident.try(&.close)
      {% end %}
      @matmul.try(&.close)
      @weights.close
      @attention.clear
      @ffn_conv.clear
      @pending_core.clear
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        @offline_prefix_continuation = nil
      {% end %}
    end

    private def config : Inkling2Config
      @weights.config
    end

    private def validate_active! : Nil
      raise "Inkling 2 engine is closed" if @closed
      raise "Inkling 2 sequence must be reset after a failed forward pass" if @failed
    end

    private def validate_token!(token : Int32) : Nil
      raise ArgumentError.new("Token #{token} is outside the Inkling 2 vocabulary") unless token.in?(0...config.vocab_size)
    end

    private def validate_prefill!(tokens : Indexable(Int32), position : Int32) : Nil
      raise ArgumentError.new("Inkling 2 prompt is empty") if tokens.empty?
      if tokens.size > @max_seq - position
        raise ArgumentError.new("Inkling 2 prefill exceeds the context of #{@max_seq} tokens")
      end
      tokens.each { |token| validate_token!(token) }
    end

    private def validate_visit!(visit : Int32) : Nil
      validate_active!
      raise IndexError.new("Inkling 2 layer visit out of bounds") unless 0 <= visit < layer_visits
    end

    private def validate_draft_visit!(visit : Int32) : Nil
      validate_active!
      raise IndexError.new("Inkling 2 draft layer visit out of bounds") unless 0 <= visit < draft_layer_visits
    end

    private def prepare(metal : Bool, resident : Bool, passes : Int32?, prefill_tile : Int32?,
                        auto_prefill_tile : Bool, fast_prefill : Bool, *, auto_kv_cache : Bool, dspark : Bool)
      unless @max_seq.in?(1..config.context_length)
        raise ArgumentError.new("Context must be between 1 and #{config.context_length} tokens")
      end
      loops = self.class.resolve_passes(config.passes, config.varying?, passes)
      if dspark && loops != 3
        raise ArgumentError.new("Inkling 2 DSpark requires exactly three passes")
      end
      if @loopcd && loops != 3
        raise ArgumentError.new("Inkling 2 LoopCD requires exactly three passes")
      end
      if @depth_speculation && (!config.varying? || loops != 10)
        raise ArgumentError.new("Inkling 2 depth speculation requires the variable-loop research checkpoint at 10 passes")
      end
      if threshold = @stop_delta
        raise ArgumentError.new("Adaptive depth requires TML-d24-varloop-research") unless config.varying?
        raise ArgumentError.new("Adaptive depth requires a cap of at least 3 passes") if loops < 3
        unless threshold.finite? && threshold > 0
          raise ArgumentError.new("The stopping threshold must be finite and positive")
        end
      end
      visits = (0...config.core_start).to_a
      loops.times { visits.concat((config.core_start...config.core_end).to_a) }
      visits.concat((config.core_end...config.n_layer).to_a)
      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        if metal && resident && !@stop_delta && !@trace && Inkling2Resident.supported?(@weights)
          if @greedy_verifier_auto
            @greedy_verifier = loops == 3 && !@depth_speculation && @loopcd.nil?
          end
          @fast_prefill = fast_prefill && !@depth_speculation && Inkling2Resident.fast_prefill_supported?(@weights, loops)
          @kv_cache = Inkling2KVCache::F16All if auto_kv_cache && @fast_prefill
          if @prefix_cache_step && !@fast_prefill
            raise ArgumentError.new("Inkling 2 prefix caching requires the supported three-pass fast profile")
          end
          if @kv_cache.qbit_p4? && !@fast_prefill
            raise ArgumentError.new("Inkling 2 QBit P4 requires the supported three-pass fast profile")
          end
          rows = if auto_prefill_tile
                   MAX_AUTO_PREFILL_TILE
                 elsif tile = @prefix_cache_step || prefill_tile
                   tile
                 elsif @fast_prefill
                   FAST_PREFILL_TILE
                 else
                   DEFAULT_PREFILL_TILE
                 end
          if rows == FAST_PREFILL_TILE && !@fast_prefill
            raise ArgumentError.new("A 2048-token Inkling 2 prefill tile requires the supported three-pass fast profile")
          end
          append_rows = MAX_AUTO_APPEND_PREFILL_TILE if auto_prefill_tile
          @resident = Inkling2Resident.new(@weights, loops, visits, @max_seq, rows,
            append_prefill_rows: append_rows, rollback_rows: (@greedy_verifier || @depth_speculation || dspark) ? DEPTH_BLOCK_ROWS : 0,
            depth_speculation: @depth_speculation, fast_prefill: @fast_prefill, loopcd: @loopcd, kv_cache: @kv_cache,
            bounded_qbit_prefill: @kv_cache.qbit_p4? && prefill_tile.nil? && !auto_prefill_tile)
          return {loops, [] of Inkling2AttentionState, [] of Inkling2Convolution, nil}
        end
      {% end %}
      raise ArgumentError.new("Inkling 2 prefix caching requires the supported three-pass resident Metal fast profile") if @prefix_cache_step
      raise ArgumentError.new("Inkling 2 QBit P4 requires the supported three-pass resident Metal fast profile") if @kv_cache.qbit_p4?
      raise ArgumentError.new("Inkling 2 FP16 KV requires the supported three-pass resident Metal fast profile") unless @kv_cache.f32?
      raise ArgumentError.new("Inkling 2 DSpark requires fixed-depth resident Metal") if dspark
      raise ArgumentError.new("Inkling 2 greedy verification requires fixed-depth resident Metal") if @greedy_verifier
      raise ArgumentError.new("Inkling 2 depth speculation requires fixed-depth resident Metal") if @depth_speculation
      raise ArgumentError.new("Inkling 2 LoopCD requires a supported resident Metal checkpoint") if @loopcd
      if prefill_tile || auto_prefill_tile
        raise ArgumentError.new("Setting the Inkling 2 prefill tile requires resident Metal")
      end
      attention = visits.map { |layer| Inkling2AttentionState.new(config, config.sliding?(layer), @max_seq) }
      convolutions = visits.map { Inkling2Convolution.new(config.n_embd, config.conv_size) }
      {loops, attention, convolutions, make_matmul(metal)}
    rescue ex
      @weights.close
      raise ex
    end

    private def make_matmul(metal : Bool) : Inkling2Matmul
      return Inkling2CPUMatmul.new unless metal

      {% if flag?(:darwin) && !flag?(:cpu_only) %}
        Inkling2MetalMatmul.new(@weights.gguf)
      {% else %}
        raise ArgumentError.new("Metal is unavailable in this build. Use --cpu for CPU inference.")
      {% end %}
    end

    private def run_token(token : Int32, with_logits : Bool) : Array(Float32)?
      current = Inkling2Math.rms_norm(@weights.embedding_row(token), config.rms_eps, @weights.token_embd_norm)
      blocks = CoreBank.new
      config.core_start.times do |physical|
        current = layer_forward(physical, physical, current, blocks, @position)
      end

      prelude = current
      prelude_blocks = blocks
      bank = nil
      previous_delta = nil
      threshold = @stop_delta
      trace = @trace
      @passes.times do |pass|
        fill_core_prefix(pass) if threshold
        current, blocks = run_core_pass(pass, @position, prelude, prelude_blocks, bank)
        @core_prefix[pass] = @position + 1 if threshold

        completed = pass + 1
        next if completed == @passes && !trace

        next_bank = core_message_bank(prelude_blocks, blocks, current)
        if bank && (trace || threshold)
          delta = Inkling2Math.relative_delta(bank, next_bank)
          trace.try(&.call(@position, completed, delta))
          if threshold && completed < @passes && Inkling2Math.below_loop_threshold?(previous_delta, delta, threshold)
            @pending_core[@position] = PendingCore.new(prelude, prelude_blocks, next_bank)
            break
          end
          previous_delta = delta
        end
        bank = next_bank
      end

      visit = visit_for_pass(@passes)
      (config.core_end...config.n_layer).each do |physical|
        current = layer_forward(physical, visit, current, blocks, @position)
        visit += 1
      end
      return unless with_logits

      mixed = mix(blocks, current, @weights.output_res_query).first
      normalized = Inkling2Math.rms_norm(mixed, config.rms_eps, @weights.output_norm)
      logits = @matmul.not_nil!.multiply(@weights.output, normalized)
      cap = config.logit_softcap
      logits = logits[0, config.vocab_size]
      logits.map! { |value| cap * Math.tanh(value / cap) } if cap > 0
      logits
    end

    private def visit_for_pass(pass : Int32) : Int32
      config.core_start + pass * (config.core_end - config.core_start)
    end

    private def run_core_pass(pass : Int32, position : Int32, prelude : Array(Float32), prelude_blocks : CoreBank,
                              bank : CoreBank?) : {Array(Float32), CoreBank}
      current = prelude
      blocks = prelude_blocks.dup
      visit = visit_for_pass(pass)
      (config.core_start...config.core_end).each do |physical|
        current = layer_forward(physical, visit, current, blocks, position, bank)
        visit += 1
      end
      {current, blocks}
    end

    private def core_message_bank(prelude_blocks : CoreBank, blocks : CoreBank, current : Array(Float32)) : CoreBank
      # The first core block's input is the prelude, shared across passes.
      Inkling2Math.normalize_bank(blocks[(prelude_blocks.size + 1)..] + [current])
    end

    private def fill_core_prefix(pass : Int32) : Nil
      # The preceding pass already covers this prefix. Fill only the missing
      # positions at this depth, in order, and leave the epilogue history intact.
      position = @core_prefix[pass]
      while position < @position
        pending = @pending_core[position]
        current, blocks = run_core_pass(pass, position, pending.prelude, pending.blocks, pending.bank)
        if pass + 1 == @passes
          @pending_core.delete(position)
        else
          bank = core_message_bank(pending.blocks, blocks, current)
          @pending_core[position] = PendingCore.new(pending.prelude, pending.blocks, bank)
        end
        @backfilled_passes += 1
        position += 1
      end
    end

    private def mix(blocks : Array(Array(Float32)), current : Array(Float32), queries : Array(Float32)) : Array(Array(Float32))
      Inkling2Math.depth_mix(Inkling2Math.normalize_bank(blocks + [current]), queries)
    end

    private def layer_forward(physical : Int32, visit : Int32, current : Array(Float32), blocks : CoreBank,
                              position : Int32, bank : CoreBank? = nil) : Array(Float32)
      layer = @weights.layers[physical]
      sliding = config.sliding?(physical)
      inputs = if query = layer.attn_res_query
                 mixed = mix(blocks, current, query)
                 sliding ? [mixed.first, mixed.first, mixed.first] : mixed
               else
                 [current, current, current]
               end
      controller = bank ? layer.controller.not_nil! : nil
      messages = if bank && controller
                   Inkling2Math.depth_mix(bank, controller.query)
                 end
      if controller && messages
        inputs = apply_controls(controller, inputs, messages, 0)
      end

      q_in = Inkling2Math.rms_norm(inputs[0], config.rms_eps, layer.q_norm)
      if sliding && !messages
        k_in = v_in = q_in
      else
        k_in = Inkling2Math.rms_norm(inputs[1], config.rms_eps, layer.k_norm)
        v_in = Inkling2Math.rms_norm(inputs[2], config.rms_eps, layer.v_norm)
      end
      attended = Inkling2Attention.forward(layer.attention, config, @attention[visit], @matmul.not_nil!, q_in, k_in, v_in, position)

      if physical % config.res_block_size == 0
        blocks << current
        residual = attended
      else
        residual = Array(Float32).new(config.n_embd) { |i| current[i] + attended[i] }
      end
      mixed = mix(blocks, residual, layer.ffn_res_query)
      if controller && messages
        mixed = apply_controls(controller, mixed, messages, 3)
      end
      ffn_in = Inkling2Math.rms_norm(mixed.first, config.rms_eps, layer.ffn_norm)
      ffn_out = moe(layer, ffn_in)
      ffn_out = @ffn_conv[visit].apply(ffn_out, layer.ffn_post_conv)
      Array(Float32).new(config.n_embd) { |i| residual[i] + ffn_out[i] }
    end

    private def apply_controls(loop : Inkling2LoopWeights, inputs : Array(Array(Float32)), messages : Array(Array(Float32)),
                               first : Int32) : Array(Array(Float32))
      down = inputs.map_with_index do |input, i|
        id = first + i
        features = Inkling2Math.rms_norm(input, Inkling2Math::DEPTH_EPS) + Inkling2Math.rms_norm(messages[id], Inkling2Math::DEPTH_EPS)
        {loop.down[id], features}
      end
      matmul = @matmul.not_nil!
      gate = matmul.multiply_many(down)
      jobs = [] of {QuantWeight, Array(Float32)}
      gate.each_with_index do |state, i|
        jobs << {loop.gain[first + i], state} << {loop.forget[first + i], state}
      end
      coefficients = matmul.multiply_many(jobs)
      inputs.map_with_index do |input, i|
        gain, forget, message = coefficients[2 * i], coefficients[2 * i + 1], messages[first + i]
        Array(Float32).new(input.size) do |j|
          input[j] - Math.tanh(forget[j]) * input[j] + Math.tanh(gain[j]) * message[j]
        end
      end
    end

    private def moe(layer : Inkling2LayerWeights, input : Array(Float32)) : Array(Float32)
      matmul = @matmul.not_nil!
      if result = matmul.try_moe(layer, input, config)
        return result
      end

      experts = Inkling2Math.route(matmul.multiply(layer.router, input), layer.router_bias, config.n_expert_used, config.expert_scale)
      activated = matmul.multiply_many(experts.map { |id, _| {layer.gate_up.expert(id), input} })
      width = config.expert_dim
      down = experts.map_with_index do |(id, _), i|
        gate_up = activated[i]
        gated = Array(Float32).new(width) do |j|
          Inkling2Math.situ(gate_up[j], gate_up[width + j], config.situ_beta, config.situ_linear_beta)
        end
        {layer.down.expert(id), gated}
      end
      values = matmul.multiply_many(down)
      result = Array(Float32).new(config.n_embd, 0_f32)
      experts.each_with_index do |(_, weight), i|
        value = values[i]
        config.n_embd.times { |j| result[j] += weight * value[j] }
      end
      result
    end
  end
end
