require "./predictions"

module ML::Dory2::Metal
  # A checkpoint is local to this session and can only move its frontier back
  # once. Ordinary appends only write KV beyond the saved frontier. Reset
  # invalidates the checkpoint before it can overwrite that prefix.
  class CheckpointSession < PredictionSession
    @checkpoint : ML::MetalBuffer? = nil
    @checkpoint_buffers = [] of ML::MetalBuffer
    @saved_position : Int32? = nil

    def initialize(weights : Weights, loops : Int32, context : Int32, *, strict_prefill : Bool = false)
      super(weights, loops, context, strict_prefill: strict_prefill)
      begin
        bytes = bind_checkpoint_buffers
        raise ArgumentError.new("Dory2 checkpoint exceeds the Metal blit limit") if bytes > Int32::MAX
        @checkpoint = ML::MetalBuffer.new(bytes, ML::StorageMode::Private)
      rescue ex
        close
        raise ex
      end
    end

    def close : Nil
      @checkpoint.try &.release
      @checkpoint = nil
      @checkpoint_buffers.clear
      @saved_position = nil
      super
    end

    def reset : Nil
      @saved_position = nil
      super
    end

    def save_checkpoint : Nil
      ensure_live!
      raise IO::Error.new("Dory2 checkpoint already active") if @saved_position
      raise IO::Error.new("Dory2 checkpoint requires a nonempty prefix") if @position == 0
      refresh_checkpoint_buffers!
      copy_checkpoint(restore: false)
      @saved_position = @position
    end

    def discard_checkpoint : Nil
      raise IO::Error.new("No Dory2 checkpoint") unless @saved_position
      @saved_position = nil
    end

    def restore_checkpoint : Nil
      ensure_live!
      position = @saved_position || raise IO::Error.new("No Dory2 checkpoint")
      raise IO::Error.new("Dory2 checkpoint is beyond the frontier") if position > @position
      @saved_position = nil
      @poisoned = true
      refresh_checkpoint_buffers!
      copy_checkpoint(restore: true)
      @position = position
      @trace_valid = false
      @prediction_count = 0
      after_checkpoint_restore!
      @poisoned = false
    end

    # Each GDP slot owns one state and one convolution history, in layout
    # order. A speculative exit can rewind just the output stack and logits
    # while leaving the first loop and the full checkpoint intact.
    private def copy_checkpoint(*, restore : Bool, first_slot : Int32 = 0) : Nil
      storage = @checkpoint || raise IO::Error.new("Dory2 checkpoint is closed")
      ML::Metal::Dispatch.execute_blit do |encoder|
        offset = 0
        @checkpoint_buffers.each_with_index do |buffer, index|
          bytes = buffer.size.to_i32
          if index < 2 * first_slot
            offset += bytes
            next
          elsif restore
            encoder.copy_buffer(storage, offset, buffer, 0, bytes)
          else
            encoder.copy_buffer(buffer, 0, storage, offset, bytes)
          end
          offset += bytes
        end
      end
    end

    protected def bind_checkpoint_buffers : Int64
      @checkpoint_buffers.clear
      @gdp.each do |block|
        @checkpoint_buffers << block.state << block.history
      end
      @checkpoint_buffers << @scratch[:logits].buffer
      @checkpoint_buffers.sum(0_i64, &.size)
    end

    # Double-buffered sessions can change the active bank between calls.
    # Subclasses may rebuild these references before copying a checkpoint.
    protected def refresh_checkpoint_buffers! : Nil
    end

    protected def after_checkpoint_restore! : Nil
    end
  end
end
