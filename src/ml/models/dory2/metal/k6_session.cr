require "./checkpoint"
require "./k6_attention"
require "./k6_page_plan"
require "./k6_pages_attention"
require "./k6_pages_output"

module ML::Dory2::Metal
  # Opt-in post-prefill conversion. Each logical visit keeps its own packed
  # prefix and an FP16 suffix that includes all future decode positions.
  class K6Session < CheckpointSession
    private alias FrozenPrefix = K6Prefix | K6PagesPrefix
    @prefixes = [] of FrozenPrefix
    @page_modes = [] of Array(UInt8)

    private PAGE_QUERY_ROWS  =     8
    private PAGE_QUERY_WIDTH = 3_072

    @page_queries = [] of View
    @page_query_start = 0
    @page_query_span = 0
    @page_query_hits = [] of Int32

    # Eight inclusive samples from [end_position - query_span, end_position).
    # Arm before the first sample. The default keeps the final eight rows.
    def capture_page_queries!(end_position : Int32, query_span : Int32 = PAGE_QUERY_ROWS) : Nil
      ensure_live!
      raise IO::Error.new("Dory2 K6 prefix already frozen") unless @prefixes.empty?
      raise IO::Error.new("Finish checkpoint before Dory2 query capture") if @saved_position
      unless !@strict_prefill && @kv.size == 9 &&
             end_position.in?(PAGE_QUERY_ROWS...@context) &&
             query_span.in?(PAGE_QUERY_ROWS..end_position) && end_position - query_span >= @position
        raise ArgumentError.new("Invalid Dory2 K6 query capture range")
      end
      raise IO::Error.new("Dory2 K6 query capture already armed") unless @page_queries.empty?

      capture_bytes = @kv.size.to_i64 * PAGE_QUERY_ROWS * PAGE_QUERY_WIDTH * sizeof(Float32)
      device = ML::Metal::Device.instance
      if capture_bytes > device.recommended_working_set_size - device.current_allocated_size
        raise IO::Error.new("Insufficient Metal working set for Dory2 query capture")
      end

      fresh = [] of View
      begin
        @kv.size.times do
          buffer = ML::MetalBuffer.new(PAGE_QUERY_ROWS.to_i64 * PAGE_QUERY_WIDTH * sizeof(Float32),
            ML::StorageMode::Private)
          fresh << View.new(buffer)
        end
      rescue ex
        fresh.each(&.buffer.release)
        raise ex
      end

      @page_query_start = end_position - query_span
      @page_query_span = query_span
      @page_query_hits = Array.new(@kv.size, 0)
      @page_queries = fresh
    end

    # Called from attend before the ordinary prefill attention path. It adds
    # only the opt-in copies to the command that is already being encoded.
    private def capture_page_queries(op : Ops, slot : Int32, q : Rows, pos : Int32) : Nil
      return if @page_queries.empty?
      capture = @page_queries[slot]? || raise IO::Error.new("Missing Dory2 K6 query slot")
      # Use the same integer interpolation as the causal Metal scorer. Each
      # visit tracks its own progress, including across prefill chunk splits.
      while (index = @page_query_hits[slot]) < PAGE_QUERY_ROWS
        position = @page_query_start + index * (@page_query_span - 1) // (PAGE_QUERY_ROWS - 1)
        break if position >= pos + q.count
        row = position - pos
        unless row >= 0 && q.width == PAGE_QUERY_WIDTH
          raise IO::Error.new("Unexpected Dory2 K6 query visit")
        end
        op.map("dory2_copy", capture.slice(index * PAGE_QUERY_WIDTH, PAGE_QUERY_WIDTH), q[row])
        @page_query_hits[slot] += 1
      end
    end

    # Return one slot's eight captured rows after the append command completes.
    private def captured_page_queries(slot : Int32) : View
      unless @page_query_start + @page_query_span == @position && slot.in?(0...@page_queries.size) && @page_query_hits.size == @kv.size &&
             @page_query_hits.all? { |count| count == PAGE_QUERY_ROWS }
        raise IO::Error.new("Incomplete Dory2 K6 query capture")
      end
      capture = @page_queries[slot]
      expected_bytes = PAGE_QUERY_ROWS.to_i64 * PAGE_QUERY_WIDTH * sizeof(Float32)
      raise "Invalid Dory2 K6 query capture size" unless capture.size == expected_bytes
      capture
    end

    # Keep this explicit so the calibration caller can release after consuming
    # queries; close and reset also call it as failure and lifecycle safeguards.
    private def release_page_queries! : Nil
      @page_queries.each(&.buffer.release)
      @page_queries.clear
      @page_query_hits.clear
      @page_query_start = 0
      @page_query_span = 0
    end

    def close : Nil
      release_page_queries!
      super
    end

    # The private GPU directory cannot follow later changes to an exported map.
    def page_modes : Array(Array(UInt8))
      @page_modes.map(&.dup)
    end

    def freeze_k6!(hot_rows : Int32) : Nil
      freeze_prefix!(hot_rows, nil)
    ensure
      release_page_queries!
    end

    def freeze_k6_pages!(hot_rows : Int32, policy : String) : Nil
      if K6PagePlan.query_policy?(policy) && hot_rows < PAGE_QUERY_ROWS
        raise ArgumentError.new("K6 calibration queries must follow the cold prefix")
      end
      if K6PagePlan.query_policy?(policy) && !@page_queries.empty?
        expected_span = K6PagePlan.spread_policy?(policy) ? hot_rows : PAGE_QUERY_ROWS
        unless @page_query_span == expected_span
          raise ArgumentError.new("Dory2 K6 query span does not match the page policy")
        end
      end
      freeze_prefix!(hot_rows, policy)
    ensure
      release_page_queries!
    end

    private def freeze_prefix!(hot_rows : Int32, policy : String?) : Nil
      ensure_live!
      raise IO::Error.new("Dory2 K6 prefix already frozen") unless @prefixes.empty?
      raise IO::Error.new("Finish checkpoint before freezing Dory2 K6") if @saved_position
      unless !@strict_prefill && @position.in?(Ops::ATTENTION_SPLIT_MIN_POS...@context) && hot_rows.in?(0...@position)
        raise ArgumentError.new("Dory2 K6 requires a nonempty cold prefix and room to append")
      end
      rows = @position - hot_rows
      hot_bytes = (@context - rows).to_i64 * Ops::KV_BYTES_PER_TOKEN
      device = ML::Metal::Device.instance
      raise ArgumentError.new("Dory2 page budgets require nine KV slots") if policy && @kv.size != 9
      plan = K6PagePlan.new(rows, @context, policy) if policy
      cold_bytes = plan ? plan.bytes : K6Prefix.bytes_for(rows)
      scratch = plan ? plan.entries.to_i64 * 8 + 32768 : sizeof(UInt32)
      if policy && K6PagePlan.output_policy?(policy)
        # Each visit releases its scoring buffers before packing its stream.
        scratch = Math.max(scratch, K6PagesPrefix.output_scratch_bytes(rows, @position))
      end
      needed = @kv.size.to_i64 * (cold_bytes + hot_bytes) + scratch
      if needed > device.recommended_working_set_size - device.current_allocated_size
        raise IO::Error.new("Insufficient Metal working set for Dory2 K6 conversion")
      end

      # Publish all slots together. A failed pack or copy leaves the dense
      # views and their owners intact, including an incomplete final page.
      fresh = [] of ML::MetalBuffer
      prefixes = [] of FrozenPrefix
      chosen = [] of Array(UInt8)
      suffixes = [] of View
      begin
        @kv.each_with_index do |slot, index|
          prefix = if plan
                     scores = if K6PagePlan.output_policy?(plan.policy)
                                K6PagesPrefix.output_scores(slot, rows, @position, captured_page_queries(index), @page_query_span)
                              elsif plan.policy == "k46-q"
                                K6PagesPrefix.scores(slot, rows, captured_page_queries(index))
                              elsif !plan.control?
                                K6PagesPrefix.scores(slot, rows)
                              end
                     modes = plan.select(index, scores)
                     raise "Dory2 page budget mismatch" unless K6PagesPrefix.bytes_for(rows, modes) == cold_bytes
                     chosen << modes
                     K6PagesPrefix.pack(slot, rows, modes)
                   else
                     K6Prefix.pack(slot, rows)
                   end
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
      @page_modes = chosen
      retired.each(&.release)
    end

    def kv_bytes : Int64
      ensure_live!
      @kv.sum(0_i64, &.size) + @prefixes.sum(0_i64) { |prefix| prefix.packed.size }
    end

    def reset : Nil
      raise IO::Error.new("Cannot reset a frozen Dory2 K6 session") unless @prefixes.empty?
      release_page_queries!
      super
    end

    def append(ids : Array(Int32), chunk : Int32 = @default_chunk, *, trace : Bool = false) : Int32
      if !@prefixes.empty? && ids.size != 1
        raise ArgumentError.new("Frozen Dory2 K6 requires single-token decode")
      end
      super
    rescue ex
      release_page_queries!
      raise ex
    end

    def append_predictions(ids : Array(Int32)) : Array(Int32)
      raise ArgumentError.new("Frozen Dory2 K6 does not support verification") unless @prefixes.empty?
      super
    end

    private def attend(op : Ops, slot : Int32, q : Rows, k : Rows, v : Rows, pos : Int32, output : Rows) : Nil
      if @prefixes.empty?
        capture_page_queries(op, slot, q, pos) unless @page_queries.empty?
        return super
      end
      prefix = @prefixes[slot]
      if prefix.is_a?(K6PagesPrefix)
        op.attention_k6_pages(q, k, v, @kv[slot], prefix, pos, output, @scratch[:workspace])
      else
        op.attention_k6(q, k, v, @kv[slot], prefix, pos, output, @scratch[:workspace])
      end
    end
  end
end
