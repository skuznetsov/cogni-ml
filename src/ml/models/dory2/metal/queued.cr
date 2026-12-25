require "./session"

module ML::Dory2::Metal
  # Keep at most one unvalidated successor on the same serial Metal queue.
  # Activations are transient. Only GDP, the head and the logits need two
  # banks. KV entries beyond the confirmed position are causally invisible.
  class QueuedSession < Session
    private alias Head = ML::GGUF::Qwen4::Metal::StrictArgmax
    @other_gdp = [] of GDPBlock
    @other_head : Head?
    @other_logits : View?

    def initialize(weights : Weights, loops : Int32 = 2, context : Int32 = 4096)
      raise ArgumentError.new("Queued Dory2 requires Q4_K_M weights") unless weights.inspector.quantized?
      super(weights, loops, context)
      begin
        @layout.state_slots.times { @other_gdp << GDPBlock.new(fused: true) }
        @other_head = Head.new(131072)
        @other_logits = View.new(ML::MetalBuffer.new(131072_i64 * 4))
        @weights.prepare_sparse_down
      rescue ex
        close
        raise ex
      end
    end

    def close : Nil
      @other_gdp.each(&.close)
      @other_gdp.clear
      @other_head.try &.close
      @other_head = nil
      @other_logits.try &.buffer.release
      @other_logits = nil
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
      @poisoned = true
      @trace_valid = false
      current = queue_step(@position)
      ahead = nil.as(ML::Metal::CommandBuffer?)
      begin
        loop do
          ready = @argmax.not_nil!
          ahead = queue_step(@position + 1) if ids.size + 1 < limit
          @gpu_seconds += current.wait_gpu_elapsed_seconds? || 0.0
          id = ready.read
          @position += 1
          ids << id
          break unless pending = ahead
          if id.in?(2, 11)
            # Discard the completed suffix without validating its prediction.
            @gpu_seconds += pending.wait_gpu_elapsed_seconds? || 0.0
            flip
            break
          end
          current = pending
          ahead = nil
        end
        @poisoned = false
        ids
      ensure
        # A failed encode or a non-finite result must not leave GPU work
        # accessing bank storage when the caller resets or closes the session.
        begin
          current.wait unless current.completed?
        ensure
          if pending = ahead
            pending.wait unless pending.completed?
          end
        end
      end
    end
  end
end
