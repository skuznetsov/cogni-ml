require "./checkpoint"
require "./k6_attention"
require "./k6_page_plan"
require "./k6_page_mode_map"
require "./k6_pages_attention"
require "./k6_pages_output"
require "./k6_logit_choice"
require "./k6_signed_choice"
require "./k6_signed_plan"

module ML::Dory2::Metal
  # Opt-in post-prefill conversion. Each logical visit keeps its own packed
  # prefix and an FP16 suffix that includes all future decode positions.
  class K6Session < CheckpointSession
    private alias FrozenPrefix = K6Prefix | K6PagesPrefix
    @prefixes = [] of FrozenPrefix
    @page_modes = [] of K6PageModeMap
    getter logit_choice : K6LogitChoice?
    @logit_choice : K6LogitChoice? = nil
    getter signed_choice : K6SignedChoice?
    @signed_choice : K6SignedChoice? = nil

    private PAGE_QUERY_ROWS  =     8
    private PAGE_QUERY_WIDTH = 3_072

    @page_queries = [] of View
    @page_query_start = 0
    @page_query_span = 0
    @page_query_hits = [] of Int32
    @early_queries = [] of View
    @early_query_start = 0
    @early_query_span = 0
    @early_query_hits = [] of Int32
    @paired_hot_rows = 0
    @paired_kind = ""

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
      raise IO::Error.new("Dory2 K6 query capture already armed") unless @page_queries.empty? && @early_queries.empty?

      fresh = allocate_page_query_views(@kv.size)

      @page_query_start = end_position - query_span
      @page_query_span = query_span
      @page_query_hits = Array.new(@kv.size, 0)
      @paired_hot_rows = 0
      @page_queries = fresh
      @paired_kind = ""
    end

    # Capture the final eight exact consecutive queries and a second set of
    # eight evenly spread queries strictly before them in the same hot region.
    def capture_tie_queries!(end_position : Int32, hot_rows : Int32) : Nil
      capture_query_pair!(end_position, hot_rows, "tie")
    end

    # Propose on the previous eight queries, then validate on the final eight.
    def capture_split_queries!(end_position : Int32, hot_rows : Int32) : Nil
      capture_query_pair!(end_position, hot_rows, "split")
    end

    private def capture_query_pair!(end_position : Int32, hot_rows : Int32, kind : String) : Nil
      ensure_live!
      raise ArgumentError.new("Dory2 K6 #{kind} queries require at least 16 hot rows") if hot_rows < PAGE_QUERY_ROWS * 2
      raise IO::Error.new("Dory2 K6 prefix already frozen") unless @prefixes.empty?
      raise IO::Error.new("Finish checkpoint before Dory2 query capture") if @saved_position
      unless !@strict_prefill && @kv.size == 9 && end_position.in?(PAGE_QUERY_ROWS * 2...@context) &&
             hot_rows.in?(PAGE_QUERY_ROWS * 2..end_position) && end_position - hot_rows >= @position
        raise ArgumentError.new("Invalid Dory2 K6 #{kind} query capture range")
      end
      raise IO::Error.new("Dory2 K6 query capture already armed") unless @page_queries.empty? && @early_queries.empty?

      primary, early = allocate_page_query_pair
      @page_query_start = end_position - PAGE_QUERY_ROWS
      @page_query_span = PAGE_QUERY_ROWS
      @page_query_hits = Array.new(@kv.size, 0)
      @early_query_span = kind == "split" ? PAGE_QUERY_ROWS : hot_rows - PAGE_QUERY_ROWS
      @early_query_start = @page_query_start - @early_query_span
      @early_query_hits = Array.new(@kv.size, 0)
      # At hot_rows == 16 both samplers have identical bounds. Bind the
      # requested policy and the original cold/hot boundary independently.
      @paired_hot_rows = hot_rows
      @paired_kind = kind
      @page_queries = primary
      @early_queries = early
    end

    private def allocate_page_query_pair : Tuple(Array(View), Array(View))
      fresh = allocate_page_query_views(@kv.size * 2)
      primary = [] of View
      early = [] of View
      begin
        @kv.size.times do |index|
          primary << fresh[index]
          early << fresh[index + @kv.size]
        end
      rescue ex
        fresh.each(&.buffer.release)
        raise ex
      end
      {primary, early}
    end

    private def allocate_page_query_views(count : Int32) : Array(View)
      capture_bytes = count.to_i64 * PAGE_QUERY_ROWS * PAGE_QUERY_WIDTH * sizeof(Float32)
      device = ML::Metal::Device.instance
      if capture_bytes > device.recommended_working_set_size - device.current_allocated_size
        raise IO::Error.new("Insufficient Metal working set for Dory2 query capture")
      end

      fresh = [] of View
      begin
        count.times do
          buffer = ML::MetalBuffer.new(PAGE_QUERY_ROWS.to_i64 * PAGE_QUERY_WIDTH * sizeof(Float32),
            ML::StorageMode::Private)
          fresh << View.new(buffer)
        end
      rescue ex
        fresh.each(&.buffer.release)
        raise ex
      end
      fresh
    end

    # Called from attend before the ordinary prefill attention path. It adds
    # only the opt-in copies to the command that is already being encoded.
    private def capture_page_queries(op : Ops, slot : Int32, q : Rows, pos : Int32) : Nil
      capture_query_rows(op, @page_queries, @page_query_start, @page_query_span, @page_query_hits, slot, q, pos)
      capture_query_rows(op, @early_queries, @early_query_start, @early_query_span, @early_query_hits, slot, q, pos)
    end

    private def capture_query_rows(op : Ops, queries : Array(View), start : Int32, span : Int32,
                                   hits : Array(Int32), slot : Int32, q : Rows, pos : Int32) : Nil
      return if queries.empty?
      capture = queries[slot]? || raise IO::Error.new("Missing Dory2 K6 query slot")
      count = hits[slot]? || raise IO::Error.new("Missing Dory2 K6 query progress")
      # Use the same integer interpolation as the causal Metal scorer. Each
      # visit tracks its own progress, including across prefill chunk splits.
      while count < PAGE_QUERY_ROWS
        position = start + count * (span - 1) // (PAGE_QUERY_ROWS - 1)
        break if position >= pos + q.count
        row = position - pos
        unless row >= 0 && q.width == PAGE_QUERY_WIDTH
          raise IO::Error.new("Unexpected Dory2 K6 query visit")
        end
        op.map("dory2_copy", capture.slice(count * PAGE_QUERY_WIDTH, PAGE_QUERY_WIDTH), q[row])
        count += 1
        hits[slot] = count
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

    private def captured_early_queries(slot : Int32) : View
      tie_capture = @paired_kind == "tie" && @paired_hot_rows >= PAGE_QUERY_ROWS * 2
      split_capture = @paired_kind == "split" && @paired_hot_rows >= PAGE_QUERY_ROWS * 2 &&
                      @early_query_span == PAGE_QUERY_ROWS && @early_query_start == @position - PAGE_QUERY_ROWS * 2
      unless (tie_capture || split_capture) &&
             @early_query_start + @early_query_span == @position - PAGE_QUERY_ROWS &&
             slot.in?(0...@early_queries.size) && @early_query_hits.size == @kv.size &&
             @early_query_hits.all? { |count| count == PAGE_QUERY_ROWS }
        raise IO::Error.new("Incomplete Dory2 K6 early query capture")
      end
      capture = @early_queries[slot]
      expected_bytes = PAGE_QUERY_ROWS.to_i64 * PAGE_QUERY_WIDTH * sizeof(Float32)
      raise "Invalid Dory2 K6 early query capture size" unless capture.size == expected_bytes
      capture
    end

    # Keep this explicit so the calibration caller can release after consuming
    # queries; close and reset also call it as failure and lifecycle safeguards.
    private def release_page_queries! : Nil
      @page_queries.each(&.buffer.release)
      @early_queries.each(&.buffer.release)
      @page_queries.clear
      @page_query_hits.clear
      @page_query_start = 0
      @page_query_span = 0
      @early_queries.clear
      @early_query_hits.clear
      @early_query_start = 0
      @early_query_span = 0
      @paired_hot_rows = 0
      @paired_kind = ""
    end

    def close : Nil
      release_page_queries!
      super
    end

    # The private GPU directory cannot follow later changes to an exported map.
    def page_modes : Array(Array(UInt8))
      @page_modes.map(&.expand)
    end

    # Packed audit-map payload retained by this session, excluding object headers.
    def page_modes_retained_bytes : Int64
      @page_modes.sum(0_i64, &.retained_bytes)
    end

    def freeze_k6!(hot_rows : Int32) : Nil
      unless @early_queries.empty?
        raise ArgumentError.new("Dory2 K6 #{@paired_kind} capture requires freeze_k6_pages!")
      end
      freeze_prefix!(hot_rows, nil)
    ensure
      release_page_queries!
    end

    def freeze_k6_pages!(hot_rows : Int32, policy : String) : Nil
      if policy == "k46-logit"
        raise ArgumentError.new("Dory2 k46-logit requires freeze_k6_logit! with a known continuation token")
      end
      if policy == "k46-signed"
        raise ArgumentError.new("Dory2 k46-signed requires freeze_k6_signed! with a known continuation token")
      end
      if K6PagePlan.paired_seed_policy?(policy) || K6PagePlan.tie_policy?(policy) || K6PagePlan.split_policy?(policy)
        kind = K6PagePlan.paired_seed_policy?(policy) || K6PagePlan.split_policy?(policy) ? "split" : "tie"
        if @page_queries.empty? || @early_queries.empty?
          raise IO::Error.new("Incomplete Dory2 K6 #{kind} query capture")
        end
        unless @paired_kind == kind
          raise ArgumentError.new("Dory2 K6 #{kind} policy requires #{kind} query capture")
        end
        unless @page_query_hits.size == @kv.size && @page_query_hits.all? { |count| count == PAGE_QUERY_ROWS } &&
               @early_query_hits.size == @kv.size && @early_query_hits.all? { |count| count == PAGE_QUERY_ROWS }
          raise IO::Error.new("Incomplete Dory2 K6 #{kind} query capture")
        end
        early_span = kind == "split" ? PAGE_QUERY_ROWS : hot_rows - PAGE_QUERY_ROWS
        unless hot_rows == @paired_hot_rows && @page_query_span == PAGE_QUERY_ROWS &&
               @page_query_start + @page_query_span == @position &&
               @early_query_start + @early_query_span == @page_query_start &&
               @early_query_span == early_span
          raise ArgumentError.new("Dory2 K6 #{kind} query capture does not match the page policy")
        end
      elsif !@early_queries.empty?
        required = @paired_kind == "split" ? "k46-split, k46-early, or k46-logit" : "k46-tie"
        raise ArgumentError.new("Dory2 K6 #{@paired_kind} query capture requires #{required}")
      end
      if K6PagePlan.query_policy?(policy) && hot_rows < PAGE_QUERY_ROWS
        raise ArgumentError.new("K6 calibration queries must follow the cold prefix")
      end
      if K6PagePlan.query_policy?(policy) && @early_queries.empty? && !@page_queries.empty?
        expected_span = K6PagePlan.spread_policy?(policy) ? hot_rows : PAGE_QUERY_ROWS
        unless @page_query_span == expected_span
          raise ArgumentError.new("Dory2 K6 query span does not match the page policy")
        end
      end
      freeze_prefix!(hot_rows, policy)
    ensure
      release_page_queries!
    end

    # Compare both paired page maps against a dense decode of a caller-supplied
    # known continuation token. The continuation is only a trial here; the
    # winner is frozen at the original prefill frontier and the driver appends
    # that token once through its ordinary path.
    def freeze_k6_logit!(hot_rows : Int32, token : Int32) : Nil
      ensure_live!
      raise IO::Error.new("Dory2 K6 prefix already frozen") unless @prefixes.empty?
      raise IO::Error.new("Finish checkpoint before freezing Dory2 K6") if @saved_position
      unless !@strict_prefill && @position.in?(Ops::ATTENTION_SPLIT_MIN_POS...@context) &&
             hot_rows.in?(PAGE_QUERY_ROWS * 2...@position) && token.in?(0...131072) && @kv.size == 9
        raise ArgumentError.new("Invalid Dory2 K6 logit calibration range or token")
      end
      unless @paired_kind == "split" && @paired_hot_rows == hot_rows &&
             @page_query_span == PAGE_QUERY_ROWS && @page_query_start + @page_query_span == @position &&
             @early_query_span == PAGE_QUERY_ROWS && @early_query_start + @early_query_span == @page_query_start
        raise ArgumentError.new("Dory2 K6 logit calibration requires matching split query capture")
      end
      @kv.size.times do |index|
        captured_page_queries(index)
        captured_early_queries(index)
      end

      rows = @position - hot_rows
      plan = K6PagePlan.new(rows, @context, "k46-out")
      ensure_logit_resources!(plan, rows)

      early_modes = [] of Array(UInt8)
      late_modes = [] of Array(UInt8)
      @kv.each_with_index do |slot, index|
        early_scores = K6PagesPrefix.output_scores(slot, rows, @position - PAGE_QUERY_ROWS,
          captured_early_queries(index), PAGE_QUERY_ROWS)
        late_scores = K6PagesPrefix.output_scores(slot, rows, @position,
          captured_page_queries(index), PAGE_QUERY_ROWS)
        early_modes << plan.select(index, early_scores)
        late_modes << plan.select(index, late_scores)
      end

      dense_logits = checkpointed_logit_trial(token)
      top, runner = top_two_logits(dense_logits)
      dense_margin = dense_logits[top].to_f64 - dense_logits[runner].to_f64
      early_logits = checkpointed_packed_logit_trial(token, rows, early_modes)
      late_logits = checkpointed_packed_logit_trial(token, rows, late_modes)
      early_margin = logit_margin(early_logits, top, runner)
      late_margin = logit_margin(late_logits, top, runner)
      choice = K6LogitChoice.new(token, top, runner, dense_margin, early_margin, late_margin)

      if choice.winner == "k46-early"
        freeze_k6_pages!(hot_rows, choice.winner)
      else
        # Keep the split capture for its late sample while using the ordinary
        # k46-out freeze path for the selected map.
        freeze_prefix!(hot_rows, choice.winner)
      end
      @logit_choice = choice
    ensure
      release_page_queries!
    end

    private def ensure_logit_resources!(plan : K6PagePlan, rows : Int32) : Nil
      device = ML::Metal::Device.instance
      available = device.recommended_working_set_size - device.current_allocated_size
      output_scratch = Math.max(
        K6PagesPrefix.output_scratch_bytes(rows, @position - PAGE_QUERY_ROWS),
        K6PagesPrefix.output_scratch_bytes(rows, @position),
      )
      suffix_bytes = (@context - rows).to_i64 * Ops::KV_BYTES_PER_TOKEN
      final_bytes = @kv.size.to_i64 * (plan.bytes + suffix_bytes) + output_scratch
      pack_stage = ((rows.to_i64 + 63) // 64) * 8 * sizeof(UInt32) + sizeof(UInt32)
      trial_bytes = @kv.size.to_i64 * plan.bytes + pack_stage
      unless Math.max(final_bytes, trial_bytes) <= available
        raise IO::Error.new("Insufficient Metal working set for Dory2 K6 logit calibration")
      end
    end

    private def checkpointed_logit_trial(token : Int32) : Array(Float32)
      save_checkpoint
      begin
        append([token])
        logits
      ensure
        # A failed GPU command preserves the normal poisoned-session boundary.
        restore_checkpoint unless @poisoned
      end
    end

    private def checkpointed_packed_logit_trial(token : Int32, rows : Int32,
                                                modes : Array(Array(UInt8))) : Array(Float32)
      with_packed_trial(rows, modes) { checkpointed_logit_trial(token) }
    end

    # Borrow the dense suffix in place. Each caller checkpoints its own
    # trajectory and restores it before the temporary prefixes are released.
    private def with_packed_trial(rows : Int32, modes : Array(Array(UInt8)), &)
      unless @prefixes.empty? && modes.size == @kv.size
        raise ArgumentError.new("Invalid Dory2 K6 logit trial map")
      end
      dense = @kv
      original_prefixes = @prefixes
      trial_prefixes = [] of FrozenPrefix
      trial_suffixes = [] of View
      begin
        dense.each_with_index do |slot, index|
          map = modes[index]? || raise ArgumentError.new("Incomplete Dory2 K6 logit trial map")
          prefix = K6PagesPrefix.pack(slot, rows, map)
          trial_prefixes << prefix
          offset = slot.offset + rows.to_i64 * Ops::KV_BYTES_PER_TOKEN
          size = slot.size - rows.to_i64 * Ops::KV_BYTES_PER_TOKEN
          trial_suffixes << View.new(slot.buffer, offset, size)
        end
        @prefixes = trial_prefixes
        @kv = trial_suffixes
        yield
      ensure
        @kv = dense
        @prefixes = original_prefixes
        trial_prefixes.each { |prefix| prefix.packed.buffer.release }
      end
    end

    private def top_two_logits(values : Array(Float32)) : Tuple(Int32, Int32)
      unless values.size == 131072 && values.all?(&.finite?)
        raise ArgumentError.new("Dory2 K6 logit calibration requires finite vocabulary logits")
      end
      top = -1
      runner = -1
      values.each_with_index do |value, index|
        if top < 0 || value > values[top] || (value == values[top] && index < top)
          runner = top
          top = index
        elsif runner < 0 || value > values[runner] || (value == values[runner] && index < runner)
          runner = index
        end
      end
      raise ArgumentError.new("Dory2 K6 logit calibration has no top-two margin") unless top >= 0 && runner >= 0
      {top.to_i32, runner.to_i32}
    end

    private def logit_margin(values : Array(Float32), top : Int32, runner : Int32) : Float64
      unless values.size == 131072 && values.all?(&.finite?) && top.in?(0...values.size) && runner.in?(0...values.size)
        raise ArgumentError.new("Dory2 K6 logit calibration requires finite vocabulary logits")
      end
      values[top].to_f64 - values[runner].to_f64
    end

    private def freeze_prefix!(hot_rows : Int32, policy : String?, custom_modes : Array(Array(UInt8))? = nil) : Nil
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
      if custom_modes
        unless plan && custom_modes.size == @kv.size && custom_modes.all? do |modes|
                 modes.size == plan.not_nil!.entries && modes.all? { |mode| mode.in?(4_u8, 6_u8, 16_u8) } &&
                 modes.count(16_u8) == plan.not_nil!.exact && modes.count(6_u8) == plan.not_nil!.six
               end
          raise ArgumentError.new("Invalid Dory2 K6 custom page map")
        end
      end
      cold_bytes = plan ? plan.bytes : K6Prefix.bytes_for(rows)
      scratch = plan ? plan.entries.to_i64 * 8 + 32768 : sizeof(UInt32)
      if policy && (K6PagePlan.joint_policy?(policy) || K6PagePlan.split_policy?(policy))
        # The joint probes need the seed, replacement scores and simultaneous
        # validation output alive at their peak, as reported by the prefix.
        scratch = Math.max(scratch, K6PagesPrefix.joint_scratch_bytes(rows, @position))
      elsif policy && K6PagePlan.output_policy?(policy)
        # Each visit releases its output scoring buffers before packing its stream.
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
      chosen = [] of K6PageModeMap
      suffixes = [] of View
      begin
        @kv.each_with_index do |slot, index|
          prefix = if plan
                     modes = if K6PagePlan.tie_policy?(plan.policy)
                               scores = K6PagesPrefix.output_scores(slot, rows, @position,
                                 captured_page_queries(index), 8)
                               early_scores = K6PagesPrefix.output_scores(slot, rows, @position - 8,
                                 captured_early_queries(index), hot_rows - 8)
                               plan.select(index, scores, early_scores)
                             elsif K6PagePlan.joint_policy?(plan.policy)
                               queries = captured_page_queries(index)
                               seed = plan.select(index,
                                 K6PagesPrefix.output_scores(slot, rows, @position, queries, @page_query_span))
                               replacement_scores = K6PagesPrefix.joint_scores(slot, rows, @position, queries, seed)
                               proposal = plan.joint_proposal(seed, replacement_scores)
                               errors = K6PagesPrefix.joint_errors(slot, rows, @position, queries, seed, proposal)
                               plan.joint_accept(seed, proposal, errors)
                             elsif K6PagePlan.split_policy?(plan.policy)
                               early_queries = captured_early_queries(index)
                               seed_scores = K6PagesPrefix.output_scores(slot, rows, @position - PAGE_QUERY_ROWS,
                                 early_queries, PAGE_QUERY_ROWS)
                               seed = plan.select(index, seed_scores)
                               replacement_scores = K6PagesPrefix.joint_scores(slot, rows,
                                 @position - PAGE_QUERY_ROWS, early_queries, seed)
                               proposal = plan.joint_proposal(seed, replacement_scores)
                               validation_queries = captured_page_queries(index)
                               errors = K6PagesPrefix.joint_errors(slot, rows, @position,
                                 validation_queries, seed, proposal)
                               plan.joint_accept(seed, proposal, errors)
                             elsif plan.policy == "k46-early"
                               early_queries = captured_early_queries(index)
                               scores = K6PagesPrefix.output_scores(slot, rows,
                                 @position - PAGE_QUERY_ROWS, early_queries, PAGE_QUERY_ROWS)
                               plan.select(index, scores)
                             elsif custom_modes
                               custom_modes[index]? || raise ArgumentError.new("Incomplete Dory2 K6 custom page map")
                             else
                               scores = if K6PagePlan.output_policy?(plan.policy)
                                          K6PagesPrefix.output_scores(slot, rows, @position,
                                            captured_page_queries(index), @page_query_span)
                                        elsif plan.policy == "k46-q"
                                          K6PagesPrefix.scores(slot, rows, captured_page_queries(index))
                                        elsif !plan.control?
                                          K6PagesPrefix.scores(slot, rows)
                                        end
                               plan.select(index, scores)
                             end
                     raise "Dory2 page budget mismatch" unless K6PagesPrefix.bytes_for(rows, modes) == cold_bytes
                     chosen << K6PageModeMap.pack(modes)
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
      @logit_choice = nil
      @signed_choice = nil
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

require "./k6_signed_session"
