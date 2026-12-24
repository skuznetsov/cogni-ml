require "./predictions"

module ML::Dory2::Metal
  # A checkpoint is local to this session and can only move its frontier back
  # once. Ordinary appends only write KV beyond the saved frontier. Reset
  # invalidates the checkpoint before it can overwrite that prefix.
  private class SpeculativeSession < PredictionSession
    @checkpoint : ML::MetalBuffer? = nil
    @checkpoint_buffers = [] of ML::MetalBuffer
    @saved_position : Int32? = nil

    def initialize(weights : Weights, loops : Int32, context : Int32)
      super(weights, loops, context, strict_prefill: true)
      begin
        @gdp.each do |block|
          @checkpoint_buffers << block.state << block.history
        end
        @checkpoint_buffers << @scratch[:logits].buffer
        bytes = @checkpoint_buffers.sum(0_i64, &.size)
        raise ArgumentError.new("Dory2 checkpoint exceeds the Metal blit limit") if bytes > Int32::MAX
        @checkpoint = ML::MetalBuffer.new(bytes, ML::StorageMode::Private)
      rescue ex
        close
        raise ex
      end
    end

    def close : Nil
      @checkpoint.try &.release
      @checkpoint = nil
      @checkpoint_buffers.clear
      @saved_position = nil
      super
    end

    def reset : Nil
      @saved_position = nil
      super
    end

    def save_checkpoint : Nil
      ensure_live!
      raise IO::Error.new("Dory2 checkpoint already active") if @saved_position
      raise IO::Error.new("Dory2 checkpoint requires a nonempty prefix") if @position == 0
      copy_checkpoint(restore: false)
      @saved_position = @position
    end

    def discard_checkpoint : Nil
      raise IO::Error.new("No Dory2 checkpoint") unless @saved_position
      @saved_position = nil
    end

    def restore_checkpoint : Nil
      ensure_live!
      position = @saved_position || raise IO::Error.new("No Dory2 checkpoint")
      raise IO::Error.new("Dory2 checkpoint is beyond the frontier") if position > @position
      @saved_position = nil
      @poisoned = true
      copy_checkpoint(restore: true)
      @position = position
      @trace_valid = false
      @prediction_count = 0
      @poisoned = false
    end

    private def copy_checkpoint(*, restore : Bool) : Nil
      storage = @checkpoint || raise IO::Error.new("Dory2 checkpoint is closed")
      ML::Metal::Dispatch.execute_blit do |encoder|
        offset = 0
        @checkpoint_buffers.each do |buffer|
          bytes = buffer.size.to_i32
          if restore
            encoder.copy_buffer(storage, offset, buffer, 0, bytes)
          else
            encoder.copy_buffer(buffer, 0, storage, offset, bytes)
          end
          offset += bytes
        end
      end
    end
  end

  record SpeculativeStep, tokens : Array(Int32), proposed : Int32, accepted : Int32,
    verification_logits : Array(Array(Float32))?

  # Greedy self speculation with independent, fixed-depth sessions. The
  # sessions and checkpoint handles remain private to this decoder.
  class SpeculativeDecoder
    EOS = {2, 11}

    @target : SpeculativeSession
    @draft : SpeculativeSession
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
      @target = SpeculativeSession.new(weights, target_loops, context)
      @draft = begin
        SpeculativeSession.new(weights, draft_loops, context)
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
