module ML::GGUF
  class Inkling2Resident
    private PREFIX_SNAPSHOT_LIMIT = 2

    private record PrefixSnapshot, position : Int32, logits : Array(Float32)?,
      storage : ML::MetalBuffer, buffers : Array(ML::MetalBuffer), dspark : Inkling2DSpark::PrefixState? do
      def copy(restore : Bool) : Nil
        ML::Metal::Dispatch.execute_blit do |encoder|
          offset = 0
          buffers.each do |buffer|
            bytes = buffer.size.to_i32
            if restore
              encoder.copy_buffer(storage, offset, buffer, 0, bytes)
            else
              encoder.copy_buffer(buffer, 0, storage, offset, bytes)
            end
            offset += bytes
          end
        end
      end
    end

    @prefix_tokens = [] of Int32
    @prefix_snapshots = [] of PrefixSnapshot
    @retained_offline_prefix : PrefixSnapshot? = nil
    @offline_suffix : PrefixSnapshot? = nil

    # Global KV is an append-only shared prefix. A branch must drop any
    # snapshots beyond its restore point before touching the shared suffix.
    def prefill_request(tokens : Array(Int32), step : Int32, dspark : Bool) : {Array(Float32), Int32}
      dspark &&= dspark?
      common = 0
      limit = Math.min(@prefix_tokens.size, tokens.size)
      while common < limit && @prefix_tokens[common] == tokens[common]
        common += 1
      end
      snapshot = @prefix_snapshots.reverse_each.find do |candidate|
        candidate.position <= common && (!candidate.dspark.nil?) == dspark
      end
      if snapshot
        while @prefix_snapshots.last.position > snapshot.position
          @prefix_snapshots.pop.storage.release
        end
        snapshot.copy(restore: true)
        @visits.each(&.reset(snapshot.position))
        @dspark.try(&.restore_prefix(snapshot.dspark))
        start = snapshot.position
        logits = snapshot.logits.not_nil!.dup if start == tokens.size
      else
        reset(dspark)
        start = 0
      end

      position = start
      last_boundary = tokens.size - tokens.size % step
      snapshot_from = last_boundary - step
      first_span_end = start + Math.min(step, tokens.size - start)
      # Keep the draft window of the earliest new endpoint. Later spans also
      # bound capture by their own end to fit the staging buffer.
      first_endpoint = Math.max(first_span_end, snapshot_from)
      capture_from = Math.max(first_endpoint - Inkling2DSpark::WINDOW, 0)
      while position < tokens.size
        rows = Math.min(step, tokens.size - position)
        end_position = position + rows
        save = rows == step && end_position >= snapshot_from
        logits = prefill_tiles(tokens[position, rows], position,
          with_logits: save || end_position == tokens.size, capture_from: capture_from)
        save_prefix(end_position, logits.not_nil!) if save
        position = end_position
      end
      @prefix_tokens = tokens.first(@prefix_snapshots.last?.try(&.position) || 0)
      {logits.not_nil!, start}
    rescue ex
      clear_prefix_cache
      raise ex
    end

    private def save_prefix(position : Int32, logits : Array(Float32)) : Nil
      if @prefix_snapshots.size == PREFIX_SNAPSHOT_LIMIT
        @prefix_snapshots.shift.storage.release
      end
      buffers = [] of ML::MetalBuffer
      @visits.each(&.append_prefix_buffers(buffers))
      draft_state = @dspark.try(&.prefix_state(buffers))
      @prefix_snapshots << copy_prefix_snapshot(position, logits, buffers, draft_state)
    end

    private def copy_prefix_snapshot(position : Int32, logits : Array(Float32)?, buffers : Array(ML::MetalBuffer),
                                     draft_state : Inkling2DSpark::PrefixState? = nil) : PrefixSnapshot
      bytes = buffers.sum(0_i64, &.size)
      raise "Inkling 2 prefix snapshot exceeds the Metal blit size limit" if bytes > Int32::MAX
      storage = allocate_private(bytes)
      snapshot = PrefixSnapshot.new(position, logits.try(&.dup), storage, buffers, draft_state)
      snapshot.copy(restore: false)
      snapshot
    rescue ex
      storage.try(&.release)
      raise ex
    end

    private def clear_prefix_cache : Nil
      @prefix_snapshots.each(&.storage.release)
      @prefix_snapshots.clear
      @prefix_tokens.clear
      @retained_offline_prefix.try(&.storage.release)
      @retained_offline_prefix = nil
      clear_offline_suffix
    end

    private def clear_offline_suffix : Nil
      @offline_suffix.try(&.storage.release)
      @offline_suffix = nil
    end
  end
end
