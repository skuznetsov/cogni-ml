require "../../gguf/ngram_draft"

module ML::Dory2
  # Proposals contain only the tokens after the guaranteed pending token. The
  # caller appends accepted extras and supplies any correction as the next
  # pending token. A policy belongs to one generation.
  class NgramPolicy
    EOS = {2, 11}

    private MAX_MATCH    = 8
    private MIN_MATCH    = 6
    private BASE_ROWS    = 4
    private HITS_TO_GROW = 2
    private MAX_BACKOFF  = 4

    getter target_rows : Int32

    # max_rows and the rows passed to propose are in 1..8.
    def initialize(prefix : Array(Int32), @max_rows : Int32 = 8)
      raise ArgumentError.new("max_rows must be in 1..8") unless @max_rows.in?(1..MAX_MATCH)

      @index = ML::GGUF::NgramDraft::IndexedHistory.new(prefix, max_ngram: MAX_MATCH, min_ngram: MIN_MATCH)
      @target_rows = Math.min(BASE_ROWS, @max_rows)
      @hits = 0
      @backoff = 0
      @cooldown = 0
      @ended = false
    end

    # Append a committed token. Prompt tokens may contain EOS, but generation
    # ends at the first EOS supplied to append or propose.
    def append(id : Int32) : Nil
      return if @ended

      @index.append(id)
      @ended = true if id.in?(EOS)
    end

    def propose(pending : Int32, rows : Int32) : Array(Int32)
      raise ArgumentError.new("rows must be in 1..max_rows") unless rows.in?(1..@max_rows)

      append(pending)
      return [] of Int32 if @ended || rows == 1

      if @cooldown > 0
        @cooldown -= 1
        return [] of Int32
      end

      count = Math.min(rows, @target_rows) - 1
      return [] of Int32 if count == 0
      spans = @index.consensus_spans(count)
      return [] of Int32 if spans.empty?
      first = spans[0]
      second = spans[1]?
      result = [] of Int32
      count.times do |i|
        id = continuation_token(first, i)
        break unless id
        break if id.in?(EOS) || (second && continuation_token(second, i) != id)
        result << id
      end

      # A full verifier launch is rarely worthwhile for one or two extras,
      # except when the caller itself has only two or three rows available.
      result.size >= Math.min(BASE_ROWS - 1, count) ? result : [] of Int32
    end

    # A matching suffix can overlap itself. Extend a short observed period
    # without forking or modifying the index.
    private def continuation_token(span : ML::GGUF::NgramDraft::CandidateSpan, offset : Int32) : Int32?
      period = @index.history.size - span.match_len - span.source_start
      if period <= 4 && span.match_len >= period && span.ids.size == period
        span.ids[offset % period]
      else
        span.ids[offset]?
      end
    end

    # Call only for nonempty proposals; counts exclude the guaranteed pending
    # token. Growth requires full-width hits, and expensive early rejection
    # returns to four rows with a bounded scalar cooldown.
    def observe(proposed : Int32, accepted : Int32) : Nil
      unless proposed.in?(1...@max_rows) && accepted.in?(0..proposed)
        raise ArgumentError.new("invalid proposal counts")
      end

      if accepted == proposed
        @backoff = Math.max(0, @backoff - 1)
        if proposed == @target_rows - 1
          @hits += 1
          if @hits >= HITS_TO_GROW
            @target_rows = Math.min(@max_rows, @target_rows + 2)
            @hits = 0
          end
        else
          @hits = 0
        end
      else
        @hits = 0
        if accepted < 2 || accepted * 2 < proposed
          @target_rows = Math.min(BASE_ROWS, @max_rows)
          @backoff = Math.min(MAX_BACKOFF, @backoff + 1)
          @cooldown = 1 << @backoff
        end
      end
    end
  end
end
