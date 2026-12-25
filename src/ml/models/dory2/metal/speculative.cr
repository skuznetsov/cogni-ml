require "./checkpoint"

module ML::Dory2::Metal
  record SpeculativeStep, tokens : Array(Int32), proposed : Int32, accepted : Int32,
    verification_logits : Array(Array(Float32))?

  # Greedy self speculation with independent, fixed-depth sessions. The
  # sessions and checkpoint handles remain private to this decoder.
  class SpeculativeDecoder
    EOS = {2, 11}

    @target : CheckpointSession
    @draft : CheckpointSession
    @target_next = 0
    @draft_next = 0
    @ready = false
    @failed = false
    @closed = false
    @busy = false
    @finished = false

    getter window : Int32

    def initialize(weights : Weights, context : Int32 = 4096, @window : Int32 = 4,
                   target_loops : Int32 = 4, draft_loops : Int32 = 1)
      unless @window.in?(1..PredictionSession::MAX_PREDICTIONS)
        raise ArgumentError.new("Dory2 speculation window must be in 1..#{PredictionSession::MAX_PREDICTIONS}")
      end
      unless target_loops.in?({2, 4}) && draft_loops.in?(1..2) && draft_loops < target_loops
        raise ArgumentError.new("Dory2 speculation requires target L2 or L4 and a smaller draft L1 or L2")
      end
      @target = CheckpointSession.new(weights, target_loops, context, strict_prefill: true)
      @draft = begin
        CheckpointSession.new(weights, draft_loops, context, strict_prefill: true)
      rescue ex
        @target.close
        raise ex
      end
    end

    def close : Nil
      return if @closed
      raise IO::Error.new("Dory2 speculation is active") if @busy
      @closed = true
      @draft.close
      @target.close
    end

    # The chunk size controls strict prompt ingestion. A failed round can be
    # recovered by priming again.
    def prime(ids : Array(Int32), chunk : Int32 = 1) : Int32
      raise IO::Error.new("Dory2 speculative decoder is closed") if @closed
      raise IO::Error.new("Dory2 speculation is active") if @busy
      raise ArgumentError.new("Invalid Dory2 prompt chunk") unless chunk.in?(1..Session::MAX_CHUNK)
      @busy = true
      @ready = false
      @failed = true
      begin
        @target.reset
        @draft.reset
        @target_next = @target.append(ids, chunk)
        @draft_next = @draft.append(ids, chunk)
        @finished = false
        @failed = false
        @ready = true
        @target_next
      ensure
        @busy = false
      end
    end

    def position : Int32
      ensure_ready!
      @target.position
    end

    def next_token : Int32
      ensure_ready!
      @target_next
    end

    def logits : Array(Float32)
      ensure_ready!
      @target.logits
    end

    def step : SpeculativeStep
      step(@window)
    end

    def step(limit : Int32) : SpeculativeStep
      run_step(limit, nil, false)
    end

    # Teacher-forced proposals let an experiment exercise each rejection
    # position. Optional logits cover every verified row, including rejected
    # suffixes. The normal path never reads vocabulary rows back to the CPU.
    def verify_candidates(candidates : Array(Int32), *, capture_logits : Bool = false) : SpeculativeStep
      run_step(candidates.size, candidates, capture_logits)
    end

    private def ensure_ready! : Nil
      raise IO::Error.new("Dory2 speculative decoder is closed") if @closed
      raise IO::Error.new("Prime Dory2 speculative decoder after failure") if @failed || !@ready
      raise IO::Error.new("Dory2 speculation is active") if @busy
    end

    private def run_step(limit : Int32, forced : Array(Int32)?, capture_logits : Bool) : SpeculativeStep
      ensure_ready!
      raise IO::Error.new("Dory2 generation reached EOS") if @finished
      unless limit.in?(1..@window) && limit <= @target.context - @target.position
        raise ArgumentError.new("Dory2 speculative window exceeds its bound or context")
      end
      if forced
        unless forced.all? { |id| 0 <= id < 131072 } && forced[0...-1].none? { |id| id.in?(EOS) }
          raise ArgumentError.new("Invalid Dory2 speculative candidates")
        end
      end
      @busy = true
      begin
        # A known first-token mismatch needs no speculative writes or blits.
        # Keep forced proposals on the full path for rollback diagnostics.
        if !forced && (@draft_next != @target_next || limit == 1 || @target_next.in?(EOS))
          accepted = @draft_next == @target_next ? 1 : 0
          tokens = [@target_next]
          @target_next = @target.append(tokens)
          @draft_next = @draft.append(tokens)
          @finished = tokens.last.in?(EOS)
          return SpeculativeStep.new(tokens, 1, accepted, nil)
        end
        @target.save_checkpoint
        @draft.save_checkpoint
        candidates = [] of Int32
        draft_next = @draft_next
        limit.times do |i|
          token = forced ? forced[i] : draft_next
          candidates << token
          draft_next = @draft.append([token])
          break if token.in?(EOS)
        end

        predictions = @target.append_predictions(candidates)
        captured = if capture_logits
                     Array(Array(Float32)).new(candidates.size) { |i| @target.prediction_logits(i) }
                   end
        accepted = 0
        while accepted < candidates.size
          expected = accepted == 0 ? @target_next : predictions[accepted - 1]
          break unless candidates[accepted] == expected
          accepted += 1
        end

        if accepted == candidates.size
          emitted = candidates
          @target_next = predictions.last
          @draft_next = draft_next
          @target.discard_checkpoint
          @draft.discard_checkpoint
        else
          correction = accepted == 0 ? @target_next : predictions[accepted - 1]
          emitted = candidates.first(accepted) << correction
          @target.restore_checkpoint
          @draft.restore_checkpoint
          # Strict chunks preserve serial arithmetic. Only the correction
          # needs a vocabulary head when replaying this retained prefix.
          @target_next = @target.append(emitted)
          @draft_next = @draft.append(emitted)
        end
        @finished = emitted.last.in?(EOS)
        SpeculativeStep.new(emitted, candidates.size, accepted, captured)
      rescue ex
        @failed = true
        @ready = false
        raise ex
      ensure
        @busy = false
      end
    end
  end
end
