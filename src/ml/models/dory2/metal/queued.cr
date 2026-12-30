require "./session"

module ML::Dory2::Metal
  # The queued decoder is shared by dense and paged sessions. It owns the
  # second GDP/head/logits bank and keeps the ordinary single-token path intact.
  module QueuedDecode
    private alias Head = ML::GGUF::Qwen4::Metal::StrictArgmax
    @other_gdp = [] of GDPBlock
    @other_head : Head?
    @other_logits : View?

    private def initialize_queued_decode!(prepare_sparse : Bool) : Nil
      begin
        @layout.state_slots.times { @other_gdp << GDPBlock.new(fused: true) }
        @other_head = Head.new(131072)
        @other_logits = View.new(ML::MetalBuffer.new(131072_i64 * 4))
        @weights.prepare_sparse_down if prepare_sparse
      rescue ex
        close
        raise ex
      end
    end

    private def close_queued_decode! : Nil
      @other_gdp.each(&.close)
      @other_gdp.clear
      @other_head.try &.close
      @other_head = nil
      @other_logits.try &.buffer.release
      @other_logits = nil
    end

    def close : Nil
      close_queued_decode!
      super
    end

    private def flip : Nil
      @gdp, @other_gdp = @other_gdp, @gdp
      @argmax, @other_head = @other_head, @argmax
      @scratch[:logits], @other_logits = @other_logits.not_nil!, @scratch[:logits]
    end

    private def queue_step(pos : Int32) : ML::Metal::CommandBuffer
      flip
      @prior_gdp = @other_gdp
      submit do |op|
        op.embed(@other_head.not_nil!, rows(:hidden, 1))
        forward_layers(op, pos, 1, :last, false, 0, @layout.layers.size)
      end
    ensure
      @prior_gdp = nil
    end

    # Include the prediction already produced by append. As with scalar
    # generation the last token returned is still pending consumption.
    def greedy(limit : Int32) : Array(Int32)
      ensure_live!
      raise IO::Error.new("No Dory2 output") if @position == 0
      unless limit.in?(1..(@context - @position + 1))
        raise ArgumentError.new("Invalid queued Dory2 generation length")
      end
      first = @argmax.not_nil!.read
      ids = [first]
      return ids if limit == 1 || first.in?(2, 11)
      ids.concat(queued_successors(limit - 1, stop_at_eos: true))
    end

    # Return exactly the requested number of successors after the current
    # prefill prediction. EOS is an ordinary token for fixed-count replay.
    def greedy_steps(steps : Int32) : Array(Int32)
      ensure_live!
      raise ArgumentError.new("Invalid queued Dory2 step count") if steps < 0
      return [] of Int32 if steps == 0
      raise IO::Error.new("No Dory2 output") if @position == 0
      unless steps <= @context - @position
        raise ArgumentError.new("Queued Dory2 step count exceeds context")
      end
      queued_successors(steps, stop_at_eos: false)
    end

    private def queued_successors(steps : Int32, *, stop_at_eos : Bool) : Array(Int32)
      ids = [] of Int32
      return ids if steps == 0

      @poisoned = true
      @trace_valid = false
      current = nil.as(ML::Metal::CommandBuffer?)
      ahead = nil.as(ML::Metal::CommandBuffer?)
      begin
        current = queue_step(@position)
        loop do
          ready = @argmax.not_nil!
          ahead = queue_step(@position + 1) if ids.size + 1 < steps
          @gpu_seconds += current.not_nil!.wait_gpu_elapsed_seconds? || 0.0
          id = ready.read
          @position += 1
          ids << id
          unless stop_at_eos && id.in?(2, 11)
            break unless pending = ahead
            current = pending
            ahead = nil
            next
          end

          if pending = ahead
            @gpu_seconds += pending.wait_gpu_elapsed_seconds? || 0.0
            ahead = nil
            # Drop the queued successor's bank and restore the just-validated
            # frontier before returning the EOS token.
            flip
          end
          break
        end
        @poisoned = false
        ids
      ensure
        begin
          if pending = current
            pending.wait unless pending.completed?
          end
        ensure
          if pending = ahead
            pending.wait unless pending.completed?
          end
        end
      end
    end
  end

  class QueuedSession < Session
    include QueuedDecode

    def initialize(weights : Weights, loops : Int32 = 2, context : Int32 = 4096, *, prepare_sparse : Bool = true)
      raise ArgumentError.new("Queued Dory2 requires Q4_K_M weights") unless weights.inspector.quantized?
      super(weights, loops, context)
      initialize_queued_decode!(prepare_sparse)
    end
  end
end
