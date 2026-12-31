require "./checkpoint"
require "./k6_attention"

module ML::Dory2::Metal
  # Opt-in post-prefill conversion. Each logical visit keeps its own packed
  # prefix and an FP16 suffix that includes all future decode positions.
  class K6Session < CheckpointSession
    @prefixes = [] of K6Prefix

    def freeze_k6!(hot_rows : Int32) : Nil
      ensure_live!
      raise IO::Error.new("Dory2 K6 prefix already frozen") unless @prefixes.empty?
      raise IO::Error.new("Finish checkpoint before freezing Dory2 K6") if @saved_position
      unless !@strict_prefill && @position.in?(Ops::ATTENTION_SPLIT_MIN_POS...@context) && hot_rows.in?(0...@position)
        raise ArgumentError.new("Dory2 K6 requires a nonempty cold prefix and room to append")
      end
      rows = @position - hot_rows
      hot_bytes = (@context - rows).to_i64 * Ops::KV_BYTES_PER_TOKEN
      device = ML::Metal::Device.instance
      needed = @kv.size * (K6Prefix.bytes_for(rows) + hot_bytes) + sizeof(UInt32)
      if needed > device.recommended_working_set_size - device.current_allocated_size
        raise IO::Error.new("Insufficient Metal working set for Dory2 K6 conversion")
      end

      # Publish all slots together. A failed pack or copy leaves the dense
      # views and their owners intact, including an incomplete final page.
      fresh = [] of ML::MetalBuffer
      prefixes = [] of K6Prefix
      suffixes = [] of View
      begin
        @kv.each do |slot|
          prefix = K6Prefix.pack(slot, rows)
          fresh << prefix.packed.buffer
          prefixes << prefix
          hot = ML::MetalBuffer.new(hot_bytes, ML::StorageMode::Private)
          fresh << hot
          suffixes << View.new(hot)
        end
        if hot_rows > 0
          ML::Metal::Dispatch.execute_blit do |blit|
            @kv.each_with_index do |slot, i|
              offset = slot.offset + rows.to_i64 * Ops::KV_BYTES_PER_TOKEN
              blit.copy_buffer(slot.buffer, offset.to_i32, suffixes[i].buffer, 0, hot_rows * Ops::KV_BYTES_PER_TOKEN)
            end
          end
        end
        retired = @kv.map(&.buffer)
        owners = @buffers.reject { |buffer| retired.includes?(buffer) }
        owners.concat(fresh)
      rescue ex
        fresh.each(&.release)
        raise ex
      end
      @buffers = owners
      @kv = suffixes
      @prefixes = prefixes
      retired.each(&.release)
    end

    def kv_bytes : Int64
      ensure_live!
      @kv.sum(0_i64, &.size) + @prefixes.sum(0_i64) { |prefix| prefix.packed.size }
    end

    def reset : Nil
      raise IO::Error.new("Cannot reset a frozen Dory2 K6 session") unless @prefixes.empty?
      super
    end

    def append(ids : Array(Int32), chunk : Int32 = @default_chunk, *, trace : Bool = false) : Int32
      if !@prefixes.empty? && ids.size != 1
        raise ArgumentError.new("Frozen Dory2 K6 requires single-token decode")
      end
      super
    end

    def append_predictions(ids : Array(Int32)) : Array(Int32)
      raise ArgumentError.new("Frozen Dory2 K6 does not support verification") unless @prefixes.empty?
      super
    end

    private def attend(op : Ops, slot : Int32, q : Rows, k : Rows, v : Rows, pos : Int32, output : Rows) : Nil
      return super if @prefixes.empty?
      op.attention_k6(q, k, v, @kv[slot], @prefixes[slot], pos, output, @scratch[:workspace])
    end
  end
end
