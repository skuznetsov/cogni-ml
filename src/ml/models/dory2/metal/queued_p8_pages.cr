require "./queued"
require "./p8_pages_session"

module ML::Dory2::Metal
  # Paged P8 prefix storage with the same queued, strict single-token decoder
  # used by QueuedSession. Dense FP16 prefill remains available before freeze.
  class QueuedPagedP8Session < PagedP8Session
    include QueuedDecode

    def initialize(weights : Weights, loops : Int32 = 2, context : Int32 = 4096, *, prepare_sparse : Bool = true)
      raise ArgumentError.new("Queued Dory2 requires Q4_K_M weights") unless weights.inspector.quantized?
      super(weights, loops, context)
      initialize_queued_decode!(prepare_sparse)
    end

    # Verification overwrites the paged session's logits without updating the
    # active strict head. Keep queued generation's frontier unambiguous.
    def append_predictions(ids : Array(Int32)) : Array(Int32)
      ensure_live!
      raise ArgumentError.new("Queued paged Dory2 does not support verification")
    end

    protected def refresh_checkpoint_buffers! : Nil
      checkpoint = @checkpoint || raise IO::Error.new("Dory2 checkpoint is closed")
      unless bind_checkpoint_buffers == checkpoint.size
        raise IO::Error.new("Queued Dory2 checkpoint bank size changed")
      end
    end

    protected def after_checkpoint_restore! : Nil
      logits = @scratch[:logits]
      command do |op|
        @argmax.not_nil!.encode(op.encoder,
          ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(logits.buffer, logits.offset, logits.size))
      end
    end
  end
end
