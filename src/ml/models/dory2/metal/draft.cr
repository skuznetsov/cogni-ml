require "./checkpoint"

module ML::Dory2::Metal
  abstract class DraftSession < CheckpointSession
    @recording = false
    @record_row = 0
    @retained = {} of Int32 => View

    # Route the verifier's projected inputs directly into per-layer storage.
    # A rejected suffix can then be removed without re-running any projection.
    private def gdp_inputs(layer : Layer, n : Int32, output : Rows)
      return super unless @recording
      slot = layer.state_slot.not_nil!
      storage = @retained[slot] ||= allocate(MAX_PREDICTIONS * (11264 + 3072 + 96 + 288))
      retained_rows(storage, n, @record_row)
    end

    private def retained_rows(storage : View, n : Int32, first : Int32 = 0)
      offset = 0
      {11264, 3072, 96, 288}.map do |width|
        view = storage.slice(offset + first * width, n * width)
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

    private def commit_verified(draft : Array(Int32), predictions : Array(Int32)) : Tuple(Int32, Int32)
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
    end
  end

  record DraftResult, ids : Array(Int32), blocks : Int32, proposed : Int32, accepted : Int32, rollbacks : Int32
end
