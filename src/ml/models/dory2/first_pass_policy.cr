module ML::Dory2
  # Controls the total first-pass window, including the guaranteed pending
  # token. A width of one uses the ordinary target append without speculation.
  # One instance belongs to one generation.
  class FirstPassPolicy
    private HITS_TO_GROW    =    2
    private MAX_BACKOFF     =    4
    private BASELINE_STEPS  =    3
    private MIN_DRAFT_STEPS =    3
    private COST_MARGIN     = 1.05

    @width : Int32
    @hits = 0
    @backoff = 0
    @cooldown = 0
    @ordinary_samples = 0
    @ordinary_ns = 0.0
    @draft_samples = 0
    @draft_ns = 0.0
    @draft_ids = 0.0
    @cost_disabled = false

    def initialize(@max_rows : Int32 = 8, *, @adaptive : Bool = true, @measure_cost : Bool = false)
      raise ArgumentError.new("max_rows must be in 1..8") unless @max_rows.in?(1..8)

      @width = Math.min(2, @max_rows)
    end

    # Report elapsed wall time for every completed round, including a draft
    # aborted at EOS. Such an attempt still consumes the pending token.
    # Fixed mode and unmeasured policies validate feedback but never gate.
    def record_cost(drafted : Bool, committed : Int32, elapsed : Time::Span) : Nil
      unless committed.in?(1..@max_rows) && (drafted ? @max_rows > 1 : committed == 1) &&
             elapsed > Time::Span.zero
        raise ArgumentError.new("invalid first-pass cost sample")
      end
      return unless measuring?
      return if @cost_disabled

      if drafted
        @draft_samples = Math.min(MIN_DRAFT_STEPS, @draft_samples + 1)
        @draft_ns += elapsed.total_nanoseconds
        @draft_ids += committed
      elsif @ordinary_samples < BASELINE_STEPS
        @ordinary_samples += 1
        @ordinary_ns += elapsed.total_nanoseconds
      end

      if @ordinary_samples == BASELINE_STEPS && @draft_samples == MIN_DRAFT_STEPS
        ordinary_per_id = @ordinary_ns / BASELINE_STEPS
        drafted_per_id = @draft_ns / @draft_ids
        @cost_disabled = true if drafted_per_id > ordinary_per_id * COST_MARGIN
      end
    end

    private def measuring? : Bool
      @measure_cost && @adaptive && @max_rows > 1
    end

    # Call once per decoding round. A cooldown consumes an ordinary append
    # and requires no separate draft state to be advanced or restored.
    def rows(remaining : Int32) : Int32
      raise ArgumentError.new("remaining must be positive") unless remaining >= 1
      return Math.min(@max_rows, remaining) unless @adaptive
      return 1 if measuring? && (@ordinary_samples < BASELINE_STEPS || @cost_disabled)

      if @cooldown > 0
        @cooldown -= 1
        return 1
      end
      Math.min(@width, remaining)
    end

    # Counts exclude the pending token. Call only for a nonempty proposal.
    # A short full hit may be caused by the generation limit, so it cannot
    # justify growth of the configured window.
    def observe(proposed : Int32, accepted : Int32) : Nil
      unless proposed.in?(1...@max_rows) && accepted.in?(0..proposed)
        raise ArgumentError.new("invalid first-pass proposal counts")
      end
      return unless @adaptive

      if accepted == proposed
        if proposed == @width - 1
          @hits += 1
          if @hits >= HITS_TO_GROW
            @width = Math.min(@max_rows, @width + 1)
            @hits = 0
            @backoff = 0
          end
        else
          @hits = 0
        end
      else
        @hits = 0
        # Keep at most the accepted prefix plus the pending token, and shrink
        # even on a late rejection. Width one is reserved for cooldown.
        @width = Math.max(2, Math.min(@width - 1, accepted + 1))
        @backoff = Math.min(MAX_BACKOFF, @backoff + 1)
        @cooldown = 1 << @backoff
      end
    end
  end
end
