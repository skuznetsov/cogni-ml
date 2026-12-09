require "./engine"
require "../../gguf/ngram_draft"

module ML::GGUF
  module Inkling2GreedyDecode
    extend self

    MIN_DSPARK_COMPLETION =    8
    private DSPARK_SCALAR_STEPS   =    2
    private DSPARK_PROBE_BUDGET   =  2.0
    private DSPARK_SAVINGS_LIMIT  =  2.0
    private DSPARK_WIDEN_STREAK   =    6
    private DSPARK_HISTORY_PREFIX = 4096

    record Result, ids : Array(Int32), blocks : Int32, accepted_rows : Int32

    def generate(engine : Inkling2Engine, prefix : Array(Int32), first_id : Int32, limit : Int32,
                 eos_id : Int32, *, ngram : Bool, depth_speculation : Bool = false, dspark : Bool = false) : Result
      generate(engine, prefix, first_id, limit, eos_id, ngram: ngram, depth_speculation: depth_speculation, dspark: dspark) { true }
    end

    # Emit the target's accepted IDs in order. If the consumer stops mid-block,
    # the sequence may already hold the rest of that block. Reset before reuse.
    def generate(engine : Inkling2Engine, prefix : Array(Int32), first_id : Int32, limit : Int32,
                 eos_id : Int32, *, ngram : Bool, depth_speculation : Bool = false, dspark : Bool = false,
                 & : Int32 -> Bool) : Result
      if dspark
        if ngram || depth_speculation
          raise ArgumentError.new("Inkling 2 DSpark cannot be combined with another greedy drafter")
        end
        raise ArgumentError.new("Inkling 2 DSpark was not enabled") unless engine.dspark?
        engine.configure_dspark_shortlist(prefix, eos_id) if limit >= MIN_DSPARK_COMPLETION
      end
      if depth_speculation
        raise ArgumentError.new("Inkling 2 cannot combine depth speculation and n-gram verification") if ngram
        raise ArgumentError.new("Inkling 2 depth speculation was not enabled") unless engine.depth_speculation?
      end
      history = NgramDraft::IndexedHistory.new(prefix, max_ngram: 8, min_ngram: 6) if ngram && limit > 4
      draft_history = nil.as(NgramDraft::IndexedHistory?)
      ids = [] of Int32
      blocks = 0
      accepted_rows = 0
      pending = first_id
      dspark_scalar_steps = 0
      dspark_scalar_ms = 0.0
      dspark_debt_ms = 0.0
      history_savings_ms = 0.0
      dspark_pair_streak = 0
      dspark_wide = nil.as(Bool?)

      while ids.size < limit
        ids << pending
        break if !yield(pending) || pending == eos_id || ids.size == limit

        # Keep space for the exact pending ID after the four evaluated rows.
        if depth_speculation && limit - ids.size >= 4 && engine.max_seq - engine.position >= 4
          block, accepted, pending = engine.verify_depth_block4(pending, eos_id: eos_id)
          blocks += 1
          accepted_rows += accepted
          (1...accepted).each do |row|
            ids << block[row]
            return Result.new(ids, blocks, accepted_rows) unless yield(block[row])
          end
          next
        end

        if dspark
          available = Math.min(limit - ids.size, engine.max_seq - engine.position)
          # Defer building the index until after the first token is emitted.
          if ids.size == 1 && limit >= MIN_DSPARK_COMPLETION && available >= 4 &&
             ENV.fetch("INKLING2_DSPARK_HISTORY", "1") == "1"
            draft_history = NgramDraft::IndexedHistory.new(prefix.last(DSPARK_HISTORY_PREFIX), max_ngram: 8, min_ngram: 6)
          end
          draft_history.try(&.append(pending))
          if available >= 2 && dspark_scalar_steps < DSPARK_SCALAR_STEPS
            # The first scalar step can absorb the prompt and warm pipelines.
            # Time the next step as the local cost of advancing one row.
            started = Time.instant
            pending = engine.forward_greedy(pending)
            dspark_scalar_steps += 1
            dspark_scalar_ms = (Time.instant - started).total_milliseconds
            next
          elsif available >= 2
            started = Time.instant
            # Try four rows only after exact pairs have paid for drafting.
            # A losing wide round retires that width for the response.
            use_wide = dspark_wide.nil? ? dspark_pair_streak >= DSPARK_WIDEN_STREAK && dspark_debt_ms <= 0.0 : dspark_wide
            width = available >= 4 && use_wide ? 4 : 2
            triplet = available >= 4 ? draft_history.try(&.agreed_triplet) : nil
            triplet = nil if triplet.try(&.includes?(eos_id))
            block, accepted, pending = if triplet
                                         engine.verify_dspark_history([pending, triplet[0], triplet[1], triplet[2]], eos_id: eos_id)
                                       else
                                         engine.verify_dspark(pending, width, eos_id: eos_id)
                                       end
            elapsed = (Time.instant - started).total_milliseconds
            blocks += 1
            accepted_rows += accepted
            (1...accepted).each do |row|
              ids << block[row]
              return Result.new(ids, blocks, accepted_rows) unless yield(block[row])
              draft_history.try(&.append(block[row]))
            end
            if triplet
              # Let a profitable history block fund another try after a
              # partial match. Cap the credit at one scalar step.
              history_savings_ms = (history_savings_ms + accepted * dspark_scalar_ms - elapsed).clamp(0.0, dspark_scalar_ms)
              draft_history = nil if accepted < 3 && history_savings_ms <= 0.0
              next
            end
            # Charge discarded work and retain up to two scalar steps of
            # savings so a brief dip in acceptance can spend prior gains.
            scalar_cost = accepted * dspark_scalar_ms
            if width == 4
              dspark_wide = elapsed < scalar_cost
            else
              dspark_pair_streak = accepted == 2 ? dspark_pair_streak + 1 : 0
            end
            dspark_debt_ms = Math.max(-DSPARK_SAVINGS_LIMIT * dspark_scalar_ms,
              dspark_debt_ms + elapsed - scalar_cost)
            if dspark_debt_ms > DSPARK_PROBE_BUDGET * dspark_scalar_ms
              dspark = false
              engine.disable_dspark
            end
            next
          end
          dspark = false
          engine.disable_dspark
        end

        if index = history
          index.append(pending)
          # Keep space for the exact next ID after the four evaluated rows.
          if limit - ids.size >= 4 && engine.max_seq - engine.position >= 4
            candidates = index.candidates(3, min_candidates: 3)
            unless candidates.empty? || candidates.includes?(eos_id)
              block = StaticArray[pending, candidates[0], candidates[1], candidates[2]]
              accepted, pending = engine.verify_greedy_block4(block)
              blocks += 1
              accepted_rows += accepted
              (1...accepted).each do |row|
                ids << block[row]
                return Result.new(ids, blocks, accepted_rows) unless yield(block[row])
                index.append(block[row])
              end
              # The M2 Max timings put break-even above two committed rows.
              # Stop drafting for this completion after such a block.
              history = nil if accepted < 3
              next
            end
          end
        end

        pending = engine.forward_greedy(pending)
      end

      Result.new(ids, blocks, accepted_rows)
    end
  end
end
