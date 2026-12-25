require "./draft"
require "../first_pass_policy"

module ML::Dory2::Metal
  # Use iteration zero of the actual target, including its (i,L) modulation.
  # A standalone L=1 session would not produce reusable activations.
  class FirstPassSession < DraftSession
    EOS    = {2, 11}
    private RESUME = 14 + 24
    # Relative output-stack indices. Skip the MLPs at 0, 7 and 9 only
    # while proposing. Verification still uses all 14 blocks.
    private DRAFT_LAYERS = {1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13}
    private alias DraftArgmax = ML::GGUF::Qwen4::Metal::StrictArgmax
    private alias DraftScores = ML::GGUF::Qwen4::Metal::ExpertProjection::View
    @draft_argmax : DraftArgmax?
    @saved_h : View?
    @saved_state : View?
    @exit_start : Int32
    @exit_slot : Int32

    def initialize(weights : Weights, loops : Int32, context : Int32, *, strict_prefill : Bool = false)
      raise ArgumentError.new("First-pass drafting requires 2..4 loops") unless loops.in?(2..4)
      super(weights, loops, context, strict_prefill: strict_prefill)
      @exit_start = @layout.layers.size - 14
      @exit_slot = @layout.layers.count { |layer| !layer.section.output? && layer.kind.gdp? }
    end

    def close : Nil
      @draft_argmax.try &.close
      @draft_argmax = nil
      super
    end

    private def save_first_pass(op : Ops, row : Int32, h : View, state : View) : Nil
      op.map("dory2_copy", h.slice(row * 3072, 3072), rows(:input_h, 1)[0])
      op.map("dory2_copy", state.slice(row * 3072, 3072), rows(:state, 1)[0])
    end

    # Read the next loop's normalized, mixed input through the output stack.
    # The provisional exit owns no retained projections and cannot commit.
    private def propose(token : Int32, row : Int32, h : View, state : View) : Int32
      if !@strict_prefill && @weights.inspector.quantized?
        head = @draft_argmax ||= DraftArgmax.new(Ops::DRAFT_VOCAB)
      end
      @recording = true
      @record_row = row
      forward_command([token], @position + row, :all, false, RESUME) do |op|
        save_first_pass(op, row, h, state)
        @recording = false
        enter_loop(op, 1, 1)
        if head
          DRAFT_LAYERS.each do |index|
            layer_step(op, @layout.layers[@exit_start + index], @position + row, 1, false, 1)
          end
          norm = rows(:norm, 1)[0]
          op.norm(rows(:hidden, 1)[0], "output_norm.weight", norm)
          logits = op.draft_logits(norm, @scratch[:logits])
          head.encode(op.encoder, DraftScores.new(logits.buffer, logits.offset, logits.size))
        else
          forward_layers(op, @position + row, 1, :last, false, @exit_start, @layout.layers.size)
        end
      end
      (head || @argmax.not_nil!).read
    end

    # Only tests supply forced guesses. Still run the real draft exit so that
    # tests exercise its state writes and recovery at every rejection index.
    def verify_first_pass(pending : Int32, extras : Int32, forced : Array(Int32)? = nil) : Tuple(Array(Int32), Int32, Int32)
      ensure_live!
      unless extras.in?(1...MAX_PREDICTIONS) && extras < @context - @position &&
             pending.in?(0...131072) && !pending.in?(FirstPassSession::EOS) &&
             (!forced || (forced.size == extras && forced.all? { |id| id.in?(0...131072) } &&
             forced[0...-1].none? { |id| id.in?(EOS) }))
        raise ArgumentError.new("Invalid Dory2 first-pass window")
      end
      h = @saved_h ||= allocate(MAX_PREDICTIONS * 3072)
      state = @saved_state ||= allocate(MAX_PREDICTIONS * 3072)
      draft = Array(Int32).new(extras)
      save_checkpoint
      begin
        token = pending
        extras.times do |row|
          guess = propose(token, row, h, state)
          token = forced ? forced[row] : guess
          break if token.in?(FirstPassSession::EOS)
          draft << token
        end

        # The exit rewrites all speculative KV entries causally. Rewind its
        # recurrent history only. The first loop has already advanced in order.
        copy_checkpoint(restore: true, first_slot: @exit_slot)
        n = draft.size + 1
        predictions = predict_rows(n) do |op|
          # A draft EOS stops proposals before the guessed EOS. Its input
          # has already run, otherwise the final proposal still needs a row.
          @recording = true
          if draft.size == extras
            @record_row = n - 1
            op.embed([token], rows(:hidden, 1))
            forward_layers(op, @position + n - 1, 1, :all, false, 0, RESUME)
            save_first_pass(op, n - 1, h, state)
          end
          @record_row = 0
          op.map("dory2_copy", rows(:input_h, n).storage, h.slice(0, n * 3072))
          op.map("dory2_copy", rows(:state, n).storage, state.slice(0, n * 3072))
          forward_layers(op, @position, n, :all, false, RESUME, @layout.layers.size)
        end
        accepted, next_id = commit_verified(draft, predictions)
        {draft, accepted, next_id}
      rescue ex
        @poisoned = true
        raise ex
      ensure
        @recording = false
        @record_row = 0
      end
    end
  end

  class FirstPassDecoder
    @session : FirstPassSession
    @first : Int32?

    delegate default_chunk, context, position, logits, to: @session

    def initialize(weights : Weights, loops : Int32 = 2, context : Int32 = 4096, *,
                   strict_prefill : Bool = false, @max_rows : Int32 = PredictionSession::MAX_PREDICTIONS,
                   @adaptive : Bool = true)
      unless @max_rows.in?(1..PredictionSession::MAX_PREDICTIONS)
        raise ArgumentError.new("Invalid Dory2 first-pass row limit")
      end
      @session = FirstPassSession.new(weights, loops, context, strict_prefill: strict_prefill)
    end

    def close : Nil
      @first = nil
      @session.close
    end

    def prime(prompt : Array(Int32), chunk : Int32 = default_chunk) : Int32
      @first = nil
      @session.reset
      @first = @session.append(prompt, chunk)
    end

    def generate(limit : Int32) : DraftResult
      pending = @first || raise IO::Error.new("Prime Dory2 before first-pass generation")
      unless limit.in?(1..(context - position + 1))
        raise ArgumentError.new("Invalid Dory2 first-pass generation limit")
      end
      @first = nil
      ids = [pending]
      blocks = proposed = accepted = rollbacks = 0
      policy = FirstPassPolicy.new(@max_rows, adaptive: @adaptive, measure_cost: true)
      while ids.size < limit && !pending.in?(FirstPassSession::EOS)
        rows = policy.rows(limit - ids.size)
        start = Time.instant
        before = ids.size
        if rows == 1
          pending = @session.append([pending])
        else
          draft, count, pending = @session.verify_first_pass(pending, rows - 1)
          unless draft.empty?
            blocks += 1
            proposed += draft.size
            accepted += count
            rollbacks += 1 if count < draft.size
            policy.observe(draft.size, count)
            count.times { |i| ids << draft[i] }
          end
        end
        ids << pending
        policy.record_cost(rows > 1, ids.size - before, Time.instant - start)
      end
      DraftResult.new(ids, blocks, proposed, accepted, rollbacks)
    end
  end
end
