require "./draft"
require "../ngram_policy"

module ML::Dory2::Metal
  alias NgramResult = DraftResult

  class NgramSession < DraftSession
    # The caller already knows pending from the target. Only the extra IDs
    # are guesses. On return the session has consumed pending and exactly the
    # matching prefix of draft. The next greedy ID remains unconsumed.
    def verify_ngram(pending : Int32, draft : Array(Int32)) : Tuple(Int32, Int32)
      ensure_live!
      unless draft.size.in?(1...MAX_PREDICTIONS) && draft.size < @context - @position &&
             pending.in?(0...131072) && !pending.in?(NgramPolicy::EOS) &&
             draft.all? { |id| id.in?(0...131072) && !id.in?(NgramPolicy::EOS) }
        raise ArgumentError.new("Invalid Dory2 n-gram window")
      end
      ids = [pending].concat(draft)
      save_checkpoint
      begin
        @recording = true
        commit_verified(draft, append_predictions(ids))
      rescue ex
        @poisoned = true
        raise ex
      ensure
        @recording = false
      end
    end
  end

  # One completion per prime. The final emitted ID, including EOS, is the
  # prediction of the last committed row, just like ordinary greedy decode.
  class NgramDecoder
    @session : NgramSession
    @prefix : Array(Int32)?
    @first = 0

    delegate default_chunk, context, position, logits, to: @session

    def initialize(weights : Weights, loops : Int32 = 2, context : Int32 = 4096, *,
                   strict_prefill : Bool = false, @max_rows : Int32 = PredictionSession::MAX_PREDICTIONS)
      unless @max_rows.in?(1..PredictionSession::MAX_PREDICTIONS)
        raise ArgumentError.new("Invalid Dory2 n-gram row limit")
      end
      @session = NgramSession.new(weights, loops, context, strict_prefill: strict_prefill)
    end

    def close : Nil
      @prefix = nil
      @session.close
    end

    def prime(prompt : Array(Int32), chunk : Int32 = default_chunk) : Int32
      @prefix = nil
      @session.reset
      @first = @session.append(prompt, chunk)
      @prefix = prompt.dup
      @first
    end

    def generate(limit : Int32) : NgramResult
      prefix = @prefix || raise IO::Error.new("Prime Dory2 before n-gram generation")
      unless limit.in?(1..(context - position + 1))
        raise ArgumentError.new("Invalid Dory2 n-gram generation limit")
      end
      @prefix = nil
      pending = @first
      ids = [pending]
      blocks = proposed = accepted = rollbacks = 0
      if limit > 1 && !pending.in?(NgramPolicy::EOS)
        policy = NgramPolicy.new(prefix, @max_rows)
        while ids.size < limit && !pending.in?(NgramPolicy::EOS)
          rows = Math.min(@max_rows, limit - ids.size)
          draft = policy.propose(pending, rows)
          if draft.empty?
            pending = @session.append([pending])
          else
            count, pending = @session.verify_ngram(pending, draft)
            blocks += 1
            proposed += draft.size
            accepted += count
            rollbacks += 1 if count < draft.size
            policy.observe(draft.size, count)
            count.times do |i|
              ids << draft[i]
              policy.append(draft[i])
            end
          end
          ids << pending
        end
      end
      NgramResult.new(ids, blocks, proposed, accepted, rollbacks)
    end
  end
end
