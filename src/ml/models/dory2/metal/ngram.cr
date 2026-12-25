require "./checkpoint"
require "../ngram_policy"

module ML::Dory2::Metal
  class NgramSession < CheckpointSession
    @recording = false
    @retained = {} of Int32 => View

    # Route the verifier's projected inputs directly into per-layer storage.
    # A rejected suffix can then be removed without re-running any projection.
    private def gdp_inputs(layer : Layer, n : Int32, output : Rows)
      return super unless @recording
      slot = layer.state_slot.not_nil!
      storage = @retained[slot] ||= allocate(MAX_PREDICTIONS * (11264 + 3072 + 96 + 288))
      retained_rows(storage, n)
    end

    private def retained_rows(storage : View, n : Int32)
      offset = 0
      {11264, 3072, 96, 288}.map do |width|
        view = storage.slice(offset, n * width)
        offset += MAX_PREDICTIONS * width
        Rows.new(view, n, width, width)
      end
    end

    # All prior KV entries and prefix predictions are still valid by
    # causality. Only the recurrent matrices and convolution history need
    # advancing from the checkpoint to the end of the accepted prefix.
    private def retain_prefix(n : Int32) : Nil
      restore_checkpoint
      command do |op|
        @layout.layers.each do |layer|
          next unless layer.kind.gdp?
          inputs = retained_rows(@retained[layer.state_slot.not_nil!], n)
          gdp_core(op, "blk.#{layer.physical}.", layer, *inputs)
        end
        op.map("dory2_copy", @scratch[:logits], @scores.not_nil!.slice((n - 1) * 131072, 131072))
      end
      @position += n
      @prediction_count = n
    end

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
        predictions = append_predictions(ids)
        accepted = 0
        while accepted < draft.size && draft[accepted] == predictions[accepted]
          accepted += 1
        end
        if accepted == draft.size
          discard_checkpoint
        else
          retain_prefix(accepted + 1)
        end
        {accepted, predictions[accepted]}
      rescue ex
        @poisoned = true
        raise ex
      ensure
        @recording = false
      end
    end
  end

  record NgramResult, ids : Array(Int32), blocks : Int32, proposed : Int32, accepted : Int32, rollbacks : Int32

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
