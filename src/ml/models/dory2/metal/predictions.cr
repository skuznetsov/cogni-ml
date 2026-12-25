require "./session"

module ML::Dory2::Metal
  # Only the experimental verifier needs a vocabulary head for every row.
  # Keep the extra logits and reductions out of ordinary decode sessions.
  class PredictionSession < Session
    MAX_PREDICTIONS = 8

    private VOCAB = 131072
    private alias Reduction = ML::GGUF::Qwen4::Metal::StrictArgmax
    private alias ScoreView = ML::GGUF::Qwen4::Metal::ExpertProjection::View
    @heads = [] of Reduction
    @scores : View?
    @prediction_count = 0

    def close : Nil
      @heads.each(&.close)
      @heads.clear
      super
    end

    def reset : Nil
      @prediction_count = 0
      super
    end

    def append(ids : Array(Int32), chunk : Int32 = @default_chunk, *, trace : Bool = false) : Int32
      @prediction_count = 0
      super
    end

    # Return the greedy successor of each input, including the last one's
    # bonus prediction. No vocabulary scores cross the CPU boundary here.
    def append_predictions(ids : Array(Int32)) : Array(Int32)
      ensure_live!
      n = ids.size
      unless n.in?(1..MAX_PREDICTIONS) && n <= @context - @position &&
             ids.all? { |token| token.in?(0...VOCAB) }
        raise ArgumentError.new("Invalid Dory2 verification window")
      end
      predict_rows(n) { |op| forward(op, ids, @position, :all, false) }
    end

    # The first-pass verifier supplies cached loop inputs instead of tokens.
    # Both paths finish with the same per-row vocabulary reductions.
    private def predict_rows(n : Int32, & : Ops ->) : Array(Int32)
      @prediction_count = 0
      if !@strict_prefill && @position + n > Ops::ATTENTION_SPLIT_MIN_POS
        # Only attention partials may outgrow the eight-row scratch. The
        # first-pass verifier already owns live input_h and state rows.
        workspace = @scratch[:workspace]
        row_bytes = Ops::ATTENTION_PARTIAL_FLOATS.to_i64 * sizeof(Float32)
        if workspace.size < n * row_bytes
          bytes = n.next_power_of_two * row_bytes
          @scratch[:workspace] = View.new(ML::MetalBuffer.new(bytes, ML::StorageMode::Private))
          workspace.buffer.release
        end
      end
      scores = @scores ||= allocate(VOCAB * MAX_PREDICTIONS, shared: true)
      while @heads.size < n
        @heads << Reduction.new(VOCAB)
      end
      logits = Rows.new(scores.slice(0, VOCAB * n), n, VOCAB, VOCAB)
      @poisoned = true
      command(decode_rows: true) do |op|
        yield op
        norm = rows(:norm, n)
        op.norm(rows(:hidden, n), "output_norm.weight", norm)
        op.project("output.weight", norm, logits)
        n.times do |i|
          row = logits[i]
          @heads[i].encode(op.encoder, ScoreView.new(row.buffer, row.offset, row.size))
        end
        op.map("dory2_copy", @scratch[:logits], logits[n - 1])
      end
      predictions = Array(Int32).new(n) { |i| @heads[i].read }
      @position += n
      @trace_valid = false
      @prediction_count = n
      @poisoned = false
      predictions
    end

    # Opt-in audit of the most recent successful block before another append.
    def prediction_logits(index : Int32) : Array(Float32)
      ensure_live!
      raise IndexError.new unless 0 <= index < @prediction_count
      scores = @scores.not_nil!.buffer.contents.as(Float32*) + index * VOCAB
      Slice.new(scores, VOCAB).to_a
    end
  end
end
