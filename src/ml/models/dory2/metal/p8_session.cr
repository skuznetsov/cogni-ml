require "./checkpoint"
require "./p8_attention"

module ML::Dory2::Metal
  # Experimental, one-way conversion after ordinary prefill. No producer
  # can overwrite the packed prefix, even through a checkpoint or reset.
  class P8Session < CheckpointSession
    @prefixes = {} of Int32 => P8Prefix
    # Includes the calibration candidates later kept dense.
    getter p8_repaired_heads = 0

    # Choose either an explicit per-slot map or a prompt-local budget of
    # sensitive slots. The returned logical slot IDs keep their dense KV.
    # Refinement spends any of the four common exception records left
    # after outliers on the largest binary16 reconstruction errors.
    # An optional inclusive cutoff selects wide storage at freeze time.
    # Only the immutable prefix counts. Shorter prefixes and the default
    # still widen individual slots when four exceptions are insufficient.
    def freeze_p8!(hot_rows : Int32, *, fp16_slots : Array(Int32) = [] of Int32,
                   protect : Int32 = 0, refine : Bool = false, gpu : Bool = true,
                   wide_from_cold_rows : Int32? = nil) : Array(Int32)
      ensure_live!
      raise IO::Error.new("Dory2 P8 prefix already frozen") unless @prefixes.empty?
      raise IO::Error.new("Finish checkpoint before freezing Dory2 P8") if @saved_position
      unless !@strict_prefill && @position.in?(Ops::ATTENTION_SPLIT_MIN_POS...@context) && hot_rows.in?(0...@position)
        raise ArgumentError.new("Dory2 P8 needs a split-decode prompt, cold rows and room to append")
      end
      unless fp16_slots.size < @kv.size && fp16_slots.uniq.size == fp16_slots.size &&
             fp16_slots.all? { |slot| slot.in?(0...@kv.size) } && protect.in?(0...@kv.size) &&
             (protect == 0 || fp16_slots.empty?)
        raise ArgumentError.new("Invalid Dory2 FP16 slot plan")
      end
      rows = @position - hot_rows
      if wide_from_cold_rows && !wide_from_cold_rows.in?(1...MAX_CONTEXT)
        raise ArgumentError.new("Invalid Dory2 P8 wide prefix cutoff")
      end
      force_wide = wide_from_cold_rows ? rows >= wide_from_cold_rows : false
      cold_bytes = rows.to_i64 * P8Codec::ROW_BYTES
      hot_bytes = (@context - rows).to_i64 * Ops::KV_BYTES_PER_TOKEN
      device = ML::Metal::Device.instance
      workspace = gpu ? P8Prefix.gpu_working_bytes(rows) : 256_i64 * Ops::KV_BYTES_PER_TOKEN
      needed = (@kv.size - fp16_slots.size) * (cold_bytes + hot_bytes) + 1024 + workspace
      if needed > device.recommended_working_set_size - device.current_allocated_size
        raise IO::Error.new("Insufficient Metal working set for Dory2 P8 conversion")
      end

      # Keep all old slots usable until packing and calibration succeed.
      repaired_heads = 0
      fresh = [] of ML::MetalBuffer
      prefixes = {} of Int32 => P8Prefix
      suffixes = @kv.dup
      begin
        levels = ML::MetalBuffer.from_array(P8Codec.levels)
        fresh << levels
        @kv.each_with_index do |slot, index|
          next if fp16_slots.includes?(index)
          prefix = P8Prefix.pack(slot, View.new(levels), rows, refine: refine, gpu: gpu, force_wide: force_wide)
          fresh << prefix.packed.buffer
          repaired_heads += prefix.repaired_heads
          hot = ML::MetalBuffer.new(hot_bytes, ML::StorageMode::Private)
          fresh << hot
          if hot_rows > 0
            ML::Metal::Dispatch.execute_blit do |blit|
              blit.copy_buffer(slot.buffer, rows * Ops::KV_BYTES_PER_TOKEN, hot, 0, hot_rows * Ops::KV_BYTES_PER_TOKEN)
            end
          end
          prefixes[index] = prefix
          suffixes[index] = View.new(hot)
        end
        if protect > 0
          fp16_slots = sensitive_slots(prefixes, suffixes, protect)
          fp16_slots.each do |slot|
            prefixes.delete(slot).not_nil!.packed.buffer.release
            suffixes[slot].buffer.release
            suffixes[slot] = @kv[slot]
          end
        end
        retired = prefixes.keys.map { |index| @kv[index].buffer }
        owners = @buffers.reject { |buffer| retired.includes?(buffer) }
        owners.concat(fresh.select(&.valid?))
      rescue ex
        fresh.each(&.release)
        raise ex
      end
      @kv = suffixes
      @prefixes = prefixes
      @p8_repaired_heads = repaired_heads
      @buffers = owners
      retired.each(&.release)
      fp16_slots
    end

    # Like the Qwen adaptive layer map, choose one tier per attention
    # visit. Here we measure the effect on the next logits in this request.
    # Only the prompt's greedy successor is available. No subsequent
    # continuation or quality labels enter the selection.
    private def sensitive_slots(prefixes : Hash(Int32, P8Prefix), suffixes : Array(View), count : Int32) : Array(Int32)
      prompt = logits
      token = (0...prompt.size).max_by { |i| prompt[i] }
      reference = probe(token)
      errors = prefixes.map do |slot, prefix|
        dense = @kv[slot]
        begin
          @prefixes[slot] = prefix
          @kv[slot] = suffixes[slot]
          candidate = probe(token)
          error = candidate.each_with_index.sum(0.0) { |x, i| (x.to_f64 - reference[i]) ** 2 }
          raise "Nonfinite P8 sensitivity" unless error.finite?
          {slot, error}
        ensure
          @kv[slot] = dense
          @prefixes.delete(slot)
        end
      end
      errors.sort_by { |slot, error| {-error, slot} }.first(count).map(&.[0]).sort
    end

    private def probe(token : Int32) : Array(Float32)
      save_checkpoint
      begin
        append([token])
        logits
      ensure
        # A readback error must not commit the probe. A failed GPU command
        # already poisoned this session and requires reset or close.
        restore_checkpoint unless @poisoned
      end
    end

    def compact_slots : Array(Int32)
      ensure_live!
      @prefixes.keys.select { |slot| @prefixes[slot].compact? }
    end

    def kv_bytes : Int64
      ensure_live!
      bytes = @kv.sum(0_i64, &.size)
      return bytes if @prefixes.empty?
      bytes + @prefixes.values.sum(0_i64) { |prefix| prefix.packed.size } + @prefixes.first_value.levels.size
    end

    def reset : Nil
      raise IO::Error.new("Cannot reset a frozen Dory2 P8 session") unless @prefixes.empty?
      super
    end

    def append(ids : Array(Int32), chunk : Int32 = @default_chunk, *, trace : Bool = false) : Int32
      if !@prefixes.empty? && ids.size != 1
        raise ArgumentError.new("Frozen Dory2 P8 requires single-token decode")
      end
      super
    end

    def append_predictions(ids : Array(Int32)) : Array(Int32)
      raise ArgumentError.new("Frozen Dory2 P8 does not support verification") unless @prefixes.empty?
      super
    end

    private def attend(op : Ops, slot : Int32, q : Rows, k : Rows, v : Rows, pos : Int32, output : Rows) : Nil
      if prefix = @prefixes[slot]?
        op.attention_p8(q, k, v, @kv[slot], prefix, pos, output, @scratch[:workspace])
      else
        super
      end
    end
  end
end
