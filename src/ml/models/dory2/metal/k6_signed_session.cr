module ML::Dory2::Metal
  class K6Session
    # Calibrate signed page exchanges against one known continuation without
    # advancing the live generation frontier. All replay rows share the dense
    # arm's exact input tokens, and the winning custom map is published only
    # after every measured candidate has restored the checkpoint.
    def freeze_k6_signed!(hot_rows : Int32, token : Int32) : Nil
      ensure_live!
      raise IO::Error.new("Dory2 K6 prefix already frozen") unless @prefixes.empty?
      raise IO::Error.new("Finish checkpoint before freezing Dory2 K6") if @saved_position
      unless !@strict_prefill && @position.in?(Ops::ATTENTION_SPLIT_MIN_POS...@context) &&
             hot_rows.in?(PAGE_QUERY_ROWS * 2...@position) && token.in?(0...131072) && @kv.size == 9 &&
             @context - @position >= 3
        raise ArgumentError.new("Invalid Dory2 K6 signed calibration range, token, or replay capacity")
      end
      unless @paired_kind == "split" && @paired_hot_rows == hot_rows &&
             @page_query_span == PAGE_QUERY_ROWS && @page_query_start + @page_query_span == @position &&
             @early_query_span == PAGE_QUERY_ROWS && @early_query_start + @early_query_span == @page_query_start
        raise ArgumentError.new("Dory2 K6 signed calibration requires matching split query capture")
      end
      @kv.size.times do |index|
        captured_page_queries(index)
        captured_early_queries(index)
      end

      rows = @position - hot_rows
      plan = K6PagePlan.new(rows, @context, "k46-signed")
      ensure_logit_resources!(plan, rows)

      early_modes = [] of Array(UInt8)
      late_modes = [] of Array(UInt8)
      @kv.each_with_index do |slot, index|
        early_scores = K6PagesPrefix.output_scores(slot, rows, @position - PAGE_QUERY_ROWS,
          captured_early_queries(index), PAGE_QUERY_ROWS)
        late_scores = K6PagesPrefix.output_scores(slot, rows, @position,
          captured_page_queries(index), PAGE_QUERY_ROWS)
        early_modes << plan.select(index, early_scores)
        late_modes << plan.select(index, late_scores)
      end

      inputs, top, runner, dense = checkpointed_signed_dense_trial(token)
      seed = checkpointed_signed_packed_trial(inputs, top, runner, rows, early_modes)
      swaps = K6SignedPlan.swaps(early_modes, late_modes)
      singles = [] of Array(Float64)
      swaps.each_with_index do |_swap, index|
        map = K6SignedPlan.apply(early_modes, swaps, (1_i32 << index))
        singles << checkpointed_signed_packed_trial(inputs, top, runner, rows, map)
      end

      proposal = K6SignedPlan.proposal(dense, seed, singles)
      combined = if proposal.popcount > 1
                   map = K6SignedPlan.apply(early_modes, swaps, proposal)
                   checkpointed_signed_packed_trial(inputs, top, runner, rows, map)
                 else
                   [] of Float64
                 end
      winner = K6SignedPlan.winner(dense, seed, singles, proposal, combined)
      winner_modes = K6SignedPlan.apply(early_modes, swaps, winner)
      choice = K6SignedChoice.new(inputs, top, runner, dense, seed, singles, combined,
        swaps.map { |swap| [swap.visit, swap.left, swap.right] }, proposal, winner)

      freeze_prefix!(hot_rows, "k46-signed", winner_modes)
      @signed_choice = choice
    ensure
      release_page_queries!
    end

    private def checkpointed_signed_dense_trial(token : Int32) : Tuple(Array(Int32), Array(Int32), Array(Int32), Array(Float64))
      inputs = [token]
      top = [] of Int32
      runner = [] of Int32
      gaps = [] of Float64
      save_checkpoint
      begin
        3.times do |step|
          predicted = append([inputs[step]])
          values = logits
          best, next_best = top_two_logits(values)
          top << best
          runner << next_best
          gaps << values[best].to_f64 - values[next_best].to_f64
          unless predicted == best
            raise IO::Error.new("Dory2 K6 dense top-two disagrees with greedy reduction")
          end
          inputs << best if step < 2
        end
      ensure
        # A failed command keeps the existing poisoned-session behavior.
        restore_checkpoint unless @poisoned
      end
      {inputs, top, runner, gaps}
    end

    private def checkpointed_signed_packed_trial(inputs : Array(Int32), top : Array(Int32), runner : Array(Int32),
                                                 rows : Int32, modes : Array(Array(UInt8))) : Array(Float64)
      unless inputs.size == 3 && top.size == 3 && runner.size == 3
        raise ArgumentError.new("Invalid Dory2 K6 signed logit trial")
      end
      with_packed_trial(rows, modes) do
        save_checkpoint
        begin
          gaps = Array(Float64).new(3, 0.0_f64)
          3.times do |step|
            append([inputs[step]])
            values = logits
            gaps[step] = logit_margin(values, top[step], runner[step])
          end
          gaps
        ensure
          restore_checkpoint unless @poisoned
        end
      end
    end
  end
end
