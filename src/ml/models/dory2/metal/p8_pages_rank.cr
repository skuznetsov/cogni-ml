require "./p8_pages_codec"

module ML::Dory2::Metal::PagedP8Rank
  extend self

  PAGE_ROWS       =  32
  HEAD_DIM        = 128
  QUERY_HEADS     =  24
  KV_HEADS        =   8
  QUERY_GROUP     = QUERY_HEADS // KV_HEADS
  SOURCE_ROW_SIZE = 2 * KV_HEADS * HEAD_DIM
  QUERY_ROW_SIZE  = QUERY_HEADS * HEAD_DIM
  PAGE_SIZE       = PAGE_ROWS * SOURCE_ROW_SIZE
  INV_SQRT_HEAD   = 1.0_f64 / Math.sqrt(HEAD_DIM.to_f64)

  private struct PageCandidate
    getter owner : PagedP8Codec::Candidates
    getter compact_decoded : Slice(UInt16)?
    getter wide_decoded : Slice(UInt16)

    def initialize(@owner, @compact_decoded, @wide_decoded)
    end
  end

  # `numerator` and `denominator` are scaled by exp(-max_score).
  private struct AttentionState
    getter max_score : Float64
    getter denominator : Float64
    getter numerator : Array(Float64)
    getter reference : Array(Float64)
    getter base_error : Float64

    def initialize(@max_score, @denominator, @numerator, @reference)
      error = 0.0_f64
      HEAD_DIM.times do |d|
        delta = @numerator[d] / @denominator - @reference[d]
        error += delta * delta
      end
      @base_error = error
    end
  end

  # Return the exact reduction in summed squared attention-output error from
  # replacing each optional Compact4 page with its Wide8 candidate. Mandatory
  # pages are represented by negative infinity.
  def scores(source : Slice(UInt16), cold_rows : Int32,
             queries : Slice(Float32)) : Array(Float64)
    prefix_rows, query_rows = validate(source, cold_rows, queries)
    candidates = build_candidates(source, cold_rows)
    states = build_attention_states(source, candidates, cold_rows, prefix_rows, query_rows, queries)
    page_count = cold_rows // PAGE_ROWS
    result = Array(Float64).new(page_count, 0.0_f64)

    page_count.times do |page_id|
      candidate = candidates[page_id]
      unless compact = candidate.compact_decoded
        result[page_id] = -Float64::INFINITY
        next
      end
      if same_decoded_page?(compact, candidate.wide_decoded)
        result[page_id] = 0.0_f64
        next
      end

      page_start = page_id * PAGE_ROWS
      gain = 0.0_f64
      roundoff_tolerance = 0.0_f64
      query_rows.times do |query_row|
        query_position = prefix_rows - query_rows + query_row
        next if page_start > query_position
        QUERY_HEADS.times do |query_head|
          query_offset = query_row * QUERY_ROW_SIZE + query_head * HEAD_DIM
          state = states[query_row * QUERY_HEADS + query_head]
          kv_head = query_head // QUERY_GROUP
          page_end = Math.min(page_start + PAGE_ROWS - 1, query_position)

          # Find a local max for Wide; Compact weights use the full-prefix max.
          wide_max = -Float64::INFINITY
          page_start.upto(page_end) do |row|
            local_row = row - page_start
            key_offset = local_row * SOURCE_ROW_SIZE + kv_head * HEAD_DIM
            score = attention_score(queries, query_offset, candidate.wide_decoded, key_offset)
            wide_max = score if score > wide_max
          end

          old_denominator = 0.0_f64
          old_numerator = Array(Float64).new(HEAD_DIM, 0.0_f64)
          wide_denominator = 0.0_f64
          wide_numerator = Array(Float64).new(HEAD_DIM, 0.0_f64)
          page_start.upto(page_end) do |row|
            local_row = row - page_start
            key_offset = local_row * SOURCE_ROW_SIZE + kv_head * HEAD_DIM
            old_score = attention_score(queries, query_offset, compact, key_offset)
            wide_score = attention_score(queries, query_offset, candidate.wide_decoded, key_offset)
            old_weight = Math.exp(old_score - state.max_score)
            wide_weight = Math.exp(wide_score - wide_max)
            old_denominator += old_weight
            wide_denominator += wide_weight
            value_offset = key_offset + KV_HEADS * HEAD_DIM
            HEAD_DIM.times do |d|
              old_numerator[d] += old_weight * ML::GGUF::Inkling2ColdP4Codec.fp16_to_f32(compact[value_offset + d]).to_f64
              wide_numerator[d] += wide_weight * ML::GGUF::Inkling2ColdP4Codec.fp16_to_f32(candidate.wide_decoded[value_offset + d]).to_f64
            end
          end

          rest_denominator = Math.max(0.0_f64, state.denominator - old_denominator)
          rest_numerator = Array(Float64).new(HEAD_DIM, 0.0_f64)
          if rest_denominator > 0.0_f64
            HEAD_DIM.times do |d|
              rest_numerator[d] = state.numerator[d] - old_numerator[d]
            end
          end

          new_error = 0.0_f64
          if rest_denominator == 0.0_f64
            HEAD_DIM.times do |d|
              delta = wide_numerator[d] / wide_denominator - state.reference[d]
              new_error += delta * delta
            end
          else
            rest_log_mass = state.max_score + Math.log(rest_denominator)
            wide_log_mass = wide_max + Math.log(wide_denominator)
            shared_max = Math.max(rest_log_mass, wide_log_mass)
            rest_weight = Math.exp(rest_log_mass - shared_max)
            wide_weight = Math.exp(wide_log_mass - shared_max)
            denominator = rest_weight + wide_weight
            HEAD_DIM.times do |d|
              rest_value = rest_numerator[d] / rest_denominator
              wide_value = wide_numerator[d] / wide_denominator
              actual = (rest_value * rest_weight + wide_value * wide_weight) / denominator
              delta = actual - state.reference[d]
              new_error += delta * delta
            end
          end
          gain += state.base_error - new_error
          roundoff_tolerance += 1.0e-12_f64 * Math.max(1.0_f64, Math.max(state.base_error, new_error))
        end
      end
      result[page_id] = gain.abs <= roundoff_tolerance ? 0.0_f64 : gain
    end

    result
  end

  # The optional budget is ceil(page_count * wide_percent / 100). All pages
  # that cannot be encoded as Compact4 remain selected even when over budget.
  # Only positive output-error reductions are eligible. `uniform` selects the
  # same optional count at evenly spaced page IDs for a diagnostic control.
  def select(source : Slice(UInt16), cold_rows : Int32,
             queries : Slice(Float32), wide_percent : Int32,
             *, uniform : Bool = false) : Array(Int32)
    unless wide_percent.in?(0..100)
      raise ArgumentError.new("Invalid Dory2 P8 wide percentage")
    end
    choose(scores(source, cold_rows, queries), wide_percent, uniform: uniform)
  end

  # Select from precomputed exact page benefits. This is also useful to keep
  # diagnostics and the production selector on the same budget/tie policy.
  def choose(page_scores : Array(Float64), wide_percent : Int32,
             *, uniform : Bool = false) : Array(Int32)
    unless wide_percent.in?(0..100)
      raise ArgumentError.new("Invalid Dory2 P8 wide percentage")
    end
    page_scores.each do |score|
      unless score.finite? || score == -Float64::INFINITY
        raise ArgumentError.new("Invalid Dory2 P8 page score")
      end
    end
    page_count = page_scores.size
    budget = ((page_count.to_i64 * wide_percent + 99) // 100).to_i32
    mandatory = [] of Int32
    ranked = [] of Tuple(Int32, Float64)
    page_count.times do |page_id|
      score = page_scores[page_id]
      if score == -Float64::INFINITY
        mandatory << page_id
      elsif score > 0.0_f64
        ranked << {page_id, score}
      end
    end

    ranked.sort! do |left, right|
      by_gain = right[1] <=> left[1]
      by_gain == 0 ? left[0] <=> right[0] : by_gain
    end
    optional_count = Math.min(Math.max(budget - mandatory.size, 0), ranked.size)
    selected = mandatory.dup
    if uniform
      eligible = Array(Int32).new(page_count - mandatory.size) do |index|
        page_id = index
        mandatory.each do |fixed|
          page_id += 1 if fixed <= page_id
        end
        page_id
      end
      optional_count.times do |i|
        index = ((2 * i + 1) * eligible.size) // (2 * optional_count)
        selected << eligible[index]
      end
    else
      optional_count.times { |i| selected << ranked[i][0] }
    end
    selected.sort!
    selected.uniq!
    selected
  end

  # Reserve a rounded share of the optional budget for reconstruction gains,
  # then use attention gains for remaining slots. Mandatory pages always stay.
  # A zero reconstruction share delegates to `choose` exactly; a full share
  # selects only positive reconstruction gains.
  def choose_hybrid(attention : Array(Float64), reconstruction : Array(Float64),
                    wide_percent : Int32, reconstruction_percent : Int32,
                    *, stratified : Bool = false) : Array(Int32)
    unless wide_percent.in?(0..100) && reconstruction_percent.in?(0..100)
      raise ArgumentError.new("Invalid Dory2 P8 hybrid percentage")
    end
    unless attention.size == reconstruction.size
      raise ArgumentError.new("Dory2 P8 hybrid score arrays must match")
    end
    attention.each do |score|
      unless score.finite? || score == -Float64::INFINITY
        raise ArgumentError.new("Invalid Dory2 P8 attention score")
      end
    end
    reconstruction.each do |score|
      unless score.finite?
        raise ArgumentError.new("Invalid Dory2 P8 reconstruction score")
      end
    end

    return choose(attention, wide_percent) if reconstruction_percent == 0

    page_count = attention.size
    budget = ((page_count.to_i64 * wide_percent + 99) // 100).to_i32
    mandatory = [] of Int32
    reconstruction_ranked = [] of Tuple(Int32, Float64)
    attention_ranked = [] of Tuple(Int32, Float64)
    page_count.times do |page_id|
      attention_score = attention[page_id]
      reconstruction_score = reconstruction[page_id]
      if attention_score == -Float64::INFINITY
        mandatory << page_id
      else
        if reconstruction_percent < 100 && attention_score > 0.0_f64
          attention_ranked << {page_id, attention_score}
        end
        reconstruction_ranked << {page_id, reconstruction_score} if reconstruction_score > 0.0_f64
      end
    end
    rank_by_gain = ->(left : Tuple(Int32, Float64), right : Tuple(Int32, Float64)) do
      by_gain = right[1] <=> left[1]
      by_gain == 0 ? left[0] <=> right[0] : by_gain
    end
    reconstruction_ranked.sort! { |left, right| rank_by_gain.call(left, right) }
    if reconstruction_percent < 100
      attention_ranked.sort! { |left, right| rank_by_gain.call(left, right) }
    end

    optional_count = Math.max(budget - mandatory.size, 0)
    reconstruction_slots = ((optional_count.to_i64 * reconstruction_percent + 50) // 100).to_i32
    selected = mandatory.dup
    chosen = Array(Bool).new(page_count, false)
    mandatory.each { |page_id| chosen[page_id] = true }

    if reconstruction_slots > 0
      if stratified
        best_by_bin = Array(Tuple(Int32, Float64)?).new(reconstruction_slots, nil)
        reconstruction_ranked.each do |candidate|
          bin = ((candidate[0].to_i64 * reconstruction_slots) // page_count).to_i32
          best_by_bin[bin] ||= candidate
        end
        best_by_bin.each do |candidate|
          next unless candidate
          page_id = candidate[0]
          next if chosen[page_id]
          selected << page_id
          chosen[page_id] = true
        end
      else
        reconstruction_ranked.each do |candidate|
          break if selected.size - mandatory.size >= reconstruction_slots
          page_id = candidate[0]
          next if chosen[page_id]
          selected << page_id
          chosen[page_id] = true
        end
      end
    end

    if reconstruction_percent < 100
      attention_ranked.each do |candidate|
        break if selected.size - mandatory.size >= optional_count
        page_id = candidate[0]
        next if chosen[page_id]
        selected << page_id
        chosen[page_id] = true
      end
    end

    reconstruction_ranked.each do |candidate|
      break if selected.size - mandatory.size >= optional_count
      page_id = candidate[0]
      next if chosen[page_id]
      selected << page_id
      chosen[page_id] = true
    end

    selected.sort!
    selected
  end

  private def validate(source : Slice(UInt16), cold_rows : Int32,
                       queries : Slice(Float32)) : Tuple(Int32, Int32)
    unless source.size > 0 && source.size % SOURCE_ROW_SIZE == 0
      raise ArgumentError.new("Invalid Dory2 P8 source shape")
    end
    prefix_rows = source.size // SOURCE_ROW_SIZE
    unless cold_rows >= 0 && cold_rows <= prefix_rows && cold_rows % PAGE_ROWS == 0
      raise ArgumentError.new("Invalid Dory2 P8 cold row count")
    end
    unless queries.size > 0 && queries.size % QUERY_ROW_SIZE == 0
      raise ArgumentError.new("Invalid Dory2 P8 query shape")
    end
    query_rows = queries.size // QUERY_ROW_SIZE
    unless query_rows <= prefix_rows - cold_rows
      raise ArgumentError.new("Dory2 P8 queries overlap cold rows")
    end
    source.each do |half|
      if (half & 0x7c00_u16) == 0x7c00_u16
        raise ArgumentError.new("Dory2 P8 source values must be finite FP16")
      end
    end
    queries.each do |query|
      raise ArgumentError.new("Dory2 P8 queries must be finite") unless query.finite?
    end
    {prefix_rows, query_rows}
  end

  private def build_candidates(source : Slice(UInt16), cold_rows : Int32) : Array(PageCandidate)
    page_count = cold_rows // PAGE_ROWS
    Array(PageCandidate).new(page_count) do |page_id|
      source_offset = page_id * PAGE_SIZE
      page_source = Array(UInt16).new(PAGE_SIZE) { |i| source[source_offset + i] }
      if page_id == 0
        SOURCE_ROW_SIZE.times { |i| page_source[i] = 0_u16 }
      end
      candidate = PagedP8Codec.candidates(Slice.new(page_source.to_unsafe, page_source.size))
      compact = candidate.compact_decoded
      wide = candidate.wide_decoded
      unless wide.size == PAGE_SIZE && (!compact || compact.not_nil!.size == PAGE_SIZE)
        raise ArgumentError.new("Invalid Dory2 P8 page candidate size")
      end
      if page_id == 0
        SOURCE_ROW_SIZE.times do |i|
          wide[i] = source[i]
          compact.not_nil![i] = source[i] if compact
        end
      end
      PageCandidate.new(candidate, compact, wide)
    end
  end

  private def build_attention_states(source : Slice(UInt16), candidates : Array(PageCandidate),
                                     cold_rows : Int32, prefix_rows : Int32, query_rows : Int32,
                                     queries : Slice(Float32)) : Array(AttentionState)
    states = [] of AttentionState
    query_rows.times do |query_row|
      query_position = prefix_rows - query_rows + query_row
      QUERY_HEADS.times do |query_head|
        query_offset = query_row * QUERY_ROW_SIZE + query_head * HEAD_DIM
        kv_head = query_head // QUERY_GROUP
        reference_max = -Float64::INFINITY
        base_max = -Float64::INFINITY
        0.upto(query_position) do |row|
          source_key_offset = row * SOURCE_ROW_SIZE + kv_head * HEAD_DIM
          reference_score = attention_score(queries, query_offset, source, source_key_offset)
          reference_max = reference_score if reference_score > reference_max
          base_store, base_key_offset = base_key(source, candidates, cold_rows, row, kv_head)
          base_score = attention_score(queries, query_offset, base_store, base_key_offset)
          base_max = base_score if base_score > base_max
        end

        reference_denominator = 0.0_f64
        base_denominator = 0.0_f64
        reference_numerator = Array(Float64).new(HEAD_DIM, 0.0_f64)
        base_numerator = Array(Float64).new(HEAD_DIM, 0.0_f64)
        0.upto(query_position) do |row|
          source_key_offset = row * SOURCE_ROW_SIZE + kv_head * HEAD_DIM
          reference_score = attention_score(queries, query_offset, source, source_key_offset)
          reference_weight = Math.exp(reference_score - reference_max)
          reference_value_offset = source_key_offset + KV_HEADS * HEAD_DIM
          base_store, base_key_offset = base_key(source, candidates, cold_rows, row, kv_head)
          base_score = attention_score(queries, query_offset, base_store, base_key_offset)
          base_weight = Math.exp(base_score - base_max)
          base_value_offset = base_key_offset + KV_HEADS * HEAD_DIM
          reference_denominator += reference_weight
          base_denominator += base_weight
          HEAD_DIM.times do |d|
            reference_numerator[d] += reference_weight * ML::GGUF::Inkling2ColdP4Codec.fp16_to_f32(source[reference_value_offset + d]).to_f64
            base_numerator[d] += base_weight * ML::GGUF::Inkling2ColdP4Codec.fp16_to_f32(base_store[base_value_offset + d]).to_f64
          end
        end
        reference_output = Array(Float64).new(HEAD_DIM) { |d| reference_numerator[d] / reference_denominator }
        states << AttentionState.new(base_max, base_denominator, base_numerator, reference_output)
      end
    end
    states
  end

  private def base_key(source : Slice(UInt16), candidates : Array(PageCandidate), cold_rows : Int32,
                       row : Int32, kv_head : Int32) : Tuple(Slice(UInt16), Int32)
    if row < cold_rows
      candidate = candidates[row // PAGE_ROWS]
      decoded = candidate.compact_decoded || candidate.wide_decoded
      local_row = row % PAGE_ROWS
      {decoded, local_row * SOURCE_ROW_SIZE + kv_head * HEAD_DIM}
    else
      {source, row * SOURCE_ROW_SIZE + kv_head * HEAD_DIM}
    end
  end

  private def attention_score(queries : Slice(Float32), query_offset : Int32,
                              keys : Slice(UInt16), key_offset : Int32) : Float64
    dot = 0.0_f64
    HEAD_DIM.times do |d|
      query = queries[query_offset + d].to_f64
      key = ML::GGUF::Inkling2ColdP4Codec.fp16_to_f32(keys[key_offset + d]).to_f64
      dot += query * key
    end
    dot * INV_SQRT_HEAD
  end

  private def same_decoded_page?(left : Slice(UInt16), right : Slice(UInt16)) : Bool
    PAGE_SIZE.times do |i|
      return false if left[i] != right[i]
    end
    true
  end
end
