require "./checkpoint"
require "./p8_pages_attention"
require "./p8_pages_score"

module ML::Dory2::Metal
  # Both policies rank joint K/V page upgrades using only projected K error.
  enum PagedP8KeyRanking
    Raw
    SquaredProbability
  end

  # Opt-in one-way freeze. Queries are captured from the final prefill chunk(s)
  # only. The immutable pages are addressed directly by single-token decode.
  class PagedP8Session < CheckpointSession
    @prefixes = [] of PagedP8Prefix
    @plans = [] of Array(Int32)
    @queries = [] of View
    @query_start = 0
    @hits = [] of Int32
    getter freeze_seconds = 0.0
    getter selection_seconds = 0.0

    def wide_pages : Array(Array(Int32))
      ensure_live!
      @plans.map(&.dup)
    end

    def cold_rows : Int32
      @prefixes.first?.try(&.rows) || 0
    end

    def kv_bytes : Int64
      ensure_live!
      bytes = @kv.sum(0_i64, &.size)
      return bytes if @prefixes.empty?
      bytes + @prefixes.sum(0_i64) { |prefix| prefix.packed.size } + @prefixes.first.levels.size
    end

    # A partial page stays hot. Calibration rows must all be in the hot tail,
    # so the same cold candidates are visible to every causal query.
    # The reconstruction percentage divides the optional upgrades after
    # mandatory pages. A zero share defaults to attention-only selection.
    # Query weighting projects key errors onto the captured hot queries.
    # Alternatively, key_ranking replaces both scores with a K-only ranking.
    def append_and_freeze_p8_pages!(ids : Array(Int32), hot_rows : Int32, *,
                                    wide_percent : Int32 = 10, query_rows : Int32 = 8,
                                    uniform : Bool = false, reconstruction_percent : Int32 = 0,
                                    stratified : Bool = false, query_weighted : Bool = false,
                                    key_ranking : PagedP8KeyRanking? = nil,
                                    chunk : Int32 = @default_chunk) : Int32
      ensure_live!
      raise IO::Error.new("Dory2 pages already frozen") unless @prefixes.empty?
      raise IO::Error.new("Finish checkpoint before freezing Dory2 pages") if @saved_position
      finish = @position.to_i64 + ids.size
      unless !@strict_prefill && finish.in?(Ops::ATTENTION_SPLIT_MIN_POS...@context) &&
             query_rows.in?(1..ids.size) && hot_rows.in?(query_rows..(finish - 32)) && wide_percent.in?(0..100) &&
             reconstruction_percent.in?(0..100) && !(uniform && reconstruction_percent > 0) &&
             !(key_ranking && (uniform || reconstruction_percent > 0)) &&
             !((stratified || query_weighted) && reconstruction_percent == 0)
        raise ArgumentError.new("Invalid Dory2 page freeze or calibration range")
      end
      rows = (finish.to_i32 - hot_rows) // 32 * 32
      # Only unweighted reconstruction can skip Q at a full quota.
      query_rows = 0 if wide_percent == 0 || (reconstruction_percent == 100 && !query_weighted)
      device = ML::Metal::Device.instance
      capture_bytes = @kv.size * query_rows.to_i64 * 3072 * sizeof(Float32)
      if capture_bytes > device.recommended_working_set_size - device.current_allocated_size
        raise IO::Error.new("Insufficient Metal working set for Dory2 query capture")
      end
      @query_start = finish.to_i32 - query_rows
      @hits = Array.new(@kv.size, 0)
      begin
        if query_rows > 0
          @kv.size.times do
            @queries << View.new(ML::MetalBuffer.new(query_rows.to_i64 * 3072 * sizeof(Float32), ML::StorageMode::Shared))
          end
        end
        next_id = append(ids, chunk)
        raise IO::Error.new("Incomplete Dory2 page calibration") unless @hits.all? { |count| count == query_rows }
        started = Time.instant
        # All prefill commands have drained. Only single-row decode follows
        # a successful freeze. On failure dense append can grow the arena
        # again, with the same logits, recurrent state and original KV.
        resize_scratch(8) if @scratch_rows > 8
        freeze_pages(rows, query_rows, wide_percent, uniform, reconstruction_percent, stratified, query_weighted, key_ranking)
        @freeze_seconds = (Time.instant - started).total_seconds
        next_id
      ensure
        @queries.each(&.buffer.release)
        @queries.clear
        @hits.clear
      end
    end

    private def select_pages(slot : View, index : Int32, candidates : PagedP8Candidates, percent : Int32,
                             uniform : Bool, reconstruction_percent : Int32, stratified : Bool,
                             query_weighted : Bool, key_ranking : PagedP8KeyRanking?) : Array(Int32)
      mandatory = candidates.mandatory
      return mandatory if percent == 0
      if key_ranking
        gains = PagedP8Score.projected_k(slot, candidates.base, candidates.wide, @queries[index], @position,
          weighted: key_ranking.squared_probability?)
        mandatory.each { |page| gains[page] = -Float64::INFINITY }
        return PagedP8Rank.choose(gains, percent)
      end
      attention = if reconstruction_percent == 100
                    marks = Array.new(candidates.rows // PagedP8Codec::ROWS_PER_PAGE, 0.0)
                    mandatory.each { |page| marks[page] = -Float64::INFINITY }
                    marks
                  else
                    PagedP8Score.scores(slot, candidates.base, candidates.wide, @queries[index], @position, mandatory)
                  end
      return PagedP8Rank.choose(attention, percent, uniform: uniform) if reconstruction_percent == 0
      cold = View.new(slot.buffer, slot.offset, candidates.base.size)
      reconstruction = if query_weighted
                         PagedP8Score.query_reconstruction(cold, candidates.base, candidates.wide, @queries[index])
                       else
                         PagedP8Score.reconstruction(cold, candidates.base, candidates.wide)
                       end
      PagedP8Rank.choose_hybrid(attention, reconstruction, percent, reconstruction_percent, stratified: stratified)
    end

    # Keep the dense prefill usable if ranking, packing or an allocation fails.
    private def freeze_pages(rows : Int32, query_rows : Int32, percent : Int32, uniform : Bool,
                             reconstruction_percent : Int32, stratified : Bool, query_weighted : Bool,
                             key_ranking : PagedP8KeyRanking?) : Nil
      stride = Ops::KV_BYTES_PER_TOKEN
      hot_bytes = (@context - rows).to_i64 * stride
      maximum = stride + rows.to_i64 * 16 * 160 + (rows // 32) * 4 + 15
      device = ML::Metal::Device.instance
      # The two score passes never retain each other's Metal scratch.
      attention_bytes = if query_rows == 0 || reconstruction_percent == 100
                          0_i64
                        elsif key_ranking
                          PagedP8Score.projected_k_working_bytes(rows, @position, query_rows,
                            weighted: key_ranking.squared_probability?)
                        else
                          PagedP8Score.working_bytes(@position, query_rows)
                        end
      reconstruction_bytes = if reconstruction_percent == 0 || percent == 0
                               0_i64
                             elsif query_weighted
                               PagedP8Score.query_reconstruction_working_bytes(rows)
                             else
                               PagedP8Score.reconstruction_working_bytes(rows)
                             end
      slots = @kv.size.to_i64
      earlier_prefixes_and_hot = Math.max(slots - 1_i64, 0_i64) * maximum + slots * hot_bytes
      score_bytes = PagedP8Candidates.score_working_bytes(rows)
      packed_bytes = PagedP8Candidates.packed_working_bytes(rows)
      score_scratch = Math.max(attention_bytes, reconstruction_bytes)
      candidate_peak = earlier_prefixes_and_hot + PagedP8Candidates.working_bytes(rows)
      selection_peak = earlier_prefixes_and_hot + packed_bytes + score_bytes + score_scratch
      assembly_peak = slots * (maximum + hot_bytes) + packed_bytes
      needed = 1024 + Math.max(candidate_peak, Math.max(selection_peak, assembly_peak))
      if needed > device.recommended_working_set_size - device.current_allocated_size
        raise IO::Error.new("Insufficient Metal working set for Dory2 page conversion")
      end

      fresh = [] of ML::MetalBuffer
      prefixes = [] of PagedP8Prefix
      plans = [] of Array(Int32)
      suffixes = [] of View
      selection = 0.seconds
      begin
        levels = ML::MetalBuffer.from_array(P8Codec.levels)
        fresh << levels
        @kv.each_with_index do |slot, index|
          hot = ML::MetalBuffer.new(hot_bytes, ML::StorageMode::Private)
          fresh << hot
          ML::Metal::Dispatch.execute_blit do |blit|
            blit.copy_buffer(slot.buffer, slot.offset.to_i32 + rows * stride, hot, 0, (@position - rows) * stride)
          end
          candidates = PagedP8Candidates.new(slot, View.new(levels), rows)
          begin
            started = Time.instant
            plan = select_pages(slot, index, candidates, percent, uniform, reconstruction_percent, stratified, query_weighted, key_ranking)
            selection += Time.instant - started
            candidates.release_score_buffers!
            prefix = PagedP8Prefix.new(candidates, plan)
            fresh << prefix.packed.buffer
            prefixes << prefix
          ensure
            candidates.close
          end
          suffixes << View.new(hot)
          plans << plan
        end
        retired = @kv.map(&.buffer)
        owners = @buffers.reject { |buffer| retired.includes?(buffer) }.concat(fresh)
      rescue ex
        fresh.each(&.release)
        raise ex
      end
      @kv = suffixes
      @prefixes = prefixes
      @plans = plans
      @selection_seconds = selection.total_seconds
      @buffers = owners
      retired.each(&.release)
    end

    def reset : Nil
      raise IO::Error.new("Cannot reset a frozen Dory2 page session") unless @prefixes.empty?
      super
    end

    def append(ids : Array(Int32), chunk : Int32 = @default_chunk, *, trace : Bool = false) : Int32
      if !@prefixes.empty? && ids.size != 1
        raise ArgumentError.new("Frozen Dory2 pages require single-token decode")
      end
      super
    end

    def append_predictions(ids : Array(Int32)) : Array(Int32)
      raise ArgumentError.new("Frozen Dory2 pages do not support verification") unless @prefixes.empty?
      super
    end

    private def attend(op : Ops, slot : Int32, q : Rows, k : Rows, v : Rows, pos : Int32, output : Rows) : Nil
      if prefix = @prefixes[slot]?
        op.attention_p8_pages(q, k, v, @kv[slot], prefix, pos, output, @scratch[:workspace])
      else
        if capture = @queries[slot]?
          q.count.times do |row|
            index = pos + row - @query_start
            next if index < 0
            raise IO::Error.new("Unexpected Dory2 query visit") unless @hits[slot] == index && q.width == 3072
            op.map("dory2_copy", capture.slice(index * 3072, 3072), q[row])
            @hits[slot] += 1
          end
        end
        super
      end
    end
  end
end
