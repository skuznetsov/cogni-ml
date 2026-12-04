# Qwen4 QSA full-attention reference path for autoregressive decoding.
#
# The layer owns bounded causal KV and raw index-key history. Completed
# compression groups are scored by their normalized, RoPE-rotated mean key;
# the top-ranked groups and the incomplete tail supply the dense GQA context.

module ML::GGUF::Qwen4
  class AttentionConfig
    getter n_embd : Int32
    getter n_head : Int32
    getter n_head_kv : Int32
    getter head_dim : Int32
    getter index_n_head : Int32
    getter index_head_dim : Int32
    getter indexer_top_k : Int32
    getter compress_ratio : Int32
    getter rope_dim : Int32
    getter rope_freq_base : Float32
    getter rms_eps : Float32

    def initialize(
      @n_embd : Int32,
      @n_head : Int32,
      @n_head_kv : Int32,
      @head_dim : Int32,
      @index_n_head : Int32,
      @index_head_dim : Int32,
      @indexer_top_k : Int32,
      @compress_ratio : Int32,
      @rope_dim : Int32,
      @rope_freq_base : Float32,
      @rms_eps : Float32,
    )
      positive = {
        {"embedding width", @n_embd},
        {"attention head count", @n_head},
        {"KV head count", @n_head_kv},
        {"attention head width", @head_dim},
        {"indexer head count", @index_n_head},
        {"indexer head width", @index_head_dim},
        {"indexer top-k", @indexer_top_k},
      }
      positive.each do |label, value|
        raise ArgumentError.new("Qwen4 #{label} must be positive") unless value > 0
      end
      raise ArgumentError.new("Qwen4 attention heads must be divisible by KV heads") unless @n_head % @n_head_kv == 0
      raise ArgumentError.new("Qwen4 compression ratio must be greater than one") unless @compress_ratio > 1
      raise ArgumentError.new("Qwen4 indexer top-k must be divisible by compression ratio") unless @indexer_top_k % @compress_ratio == 0
      unless @rope_dim >= 0 && @rope_dim <= @head_dim && @rope_dim <= @index_head_dim && @rope_dim.even?
        raise ArgumentError.new("Qwen4 RoPE width must be even and fit both attention head widths")
      end
      raise ArgumentError.new("Qwen4 RoPE frequency base must be positive") unless @rope_freq_base > 0_f32
      raise ArgumentError.new("Qwen4 RMS epsilon must be positive") unless @rms_eps > 0_f32
    end
  end

  # Per-layer state for one autoregressive sequence. Slots are written in
  # cache order, which is also the order used to form compression groups.
  class AttentionState
    getter capacity : Int32

    @keys : Array(Array(Float32)?)
    @values : Array(Array(Float32)?)
    @index_keys : Array(Array(Float32)?)
    @pooled_index_keys = [] of Array(Float32)
    @positions : Array(Int32)
    @kv_width : Int32
    @index_width : Int32
    @compress_ratio : Int32
    @count = 0
    @last_position : Int32? = nil

    def initialize(config : AttentionConfig, max_seq : Int32)
      raise ArgumentError.new("Qwen4 attention max_seq must be positive") unless max_seq > 0
      @capacity = max_seq
      @kv_width = config.n_head_kv * config.head_dim
      @index_width = config.index_head_dim
      @compress_ratio = config.compress_ratio
      @keys = Array(Array(Float32)?).new(@capacity, nil)
      @values = Array(Array(Float32)?).new(@capacity, nil)
      @index_keys = Array(Array(Float32)?).new(@capacity, nil)
      @positions = Array(Int32).new(@capacity, -1)
    end

    def count : Int32
      @count
    end

    def validate_position!(position : Int32) : Nil
      raise ArgumentError.new("Qwen4 attention positions must be non-negative") if position < 0
      if previous = @last_position
        raise ArgumentError.new("Qwen4 attention positions must increase within a state") if position <= previous
      end
      raise ArgumentError.new("Qwen4 attention cache exceeded max_seq #{@capacity}") if @count >= @capacity
    end

    def append(key : Array(Float32), value : Array(Float32), index_key : Array(Float32), position : Int32) : Nil
      validate_position!(position)
      unless key.size == @kv_width && value.size == @kv_width && index_key.size == @index_width
        raise ArgumentError.new("Qwen4 attention cache entry has an unexpected width")
      end
      @keys[@count] = key.dup
      @values[@count] = value.dup
      @index_keys[@count] = index_key.dup
      @positions[@count] = position
      @count += 1
      @last_position = position
    end

    def key_value_at(index : Int32) : Tuple(Array(Float32), Array(Float32))
      check_index!(index)
      {@keys[index].not_nil!, @values[index].not_nil!}
    end

    def index_key_at(index : Int32) : Array(Float32)
      check_index!(index)
      @index_keys[index].not_nil!
    end

    def pooled_index_key_count : Int32
      @pooled_index_keys.size.to_i32
    end

    def pooled_index_key_at(index : Int32) : Array(Float32)
      unless 0 <= index < @pooled_index_keys.size
        raise IndexError.new("Qwen4 pooled index cache index out of bounds")
      end
      @pooled_index_keys[index]
    end

    def append_pooled_index_key(key : Array(Float32)) : Nil
      unless key.size == @index_width
        raise ArgumentError.new("Qwen4 pooled index key has an unexpected width")
      end
      unless @count % @compress_ratio == 0 && @pooled_index_keys.size + 1 == @count // @compress_ratio
        raise ArgumentError.new("Qwen4 pooled index cache is out of sync with completed groups")
      end
      @pooled_index_keys << key.dup
    end

    def position_at(index : Int32) : Int32
      check_index!(index)
      @positions[index]
    end

    def reset : Nil
      @keys.fill(nil)
      @values.fill(nil)
      @index_keys.fill(nil)
      @pooled_index_keys.clear
      @positions.fill(-1)
      @count = 0
      @last_position = nil
    end

    private def check_index!(index : Int32) : Nil
      raise IndexError.new("Qwen4 attention cache index out of bounds") unless 0 <= index < @count
    end
  end

  module Attention
    extend self

    # Returns the gated attention output projection; the layer builder adds
    # the residual. `weights` supplies suffix-only `project` and `vector`
    # methods so callers can bind this math to any per-layer weight provider.
    def forward(
      weights,
      config : AttentionConfig,
      state : AttentionState,
      input : Array(Float32),
      position : Int32,
    ) : Array(Float32)
      state.validate_position!(position)
      raise ArgumentError.new("Qwen4 attention input width mismatch") unless input.size == config.n_embd

      q_width = config.n_head * config.head_dim
      kv_width = config.n_head_kv * config.head_dim
      index_width = config.index_n_head * config.index_head_dim

      q_and_gate = weights.project("attn_q.weight", input)
      validate_projection!(q_and_gate, q_width * 2, "Q and gate")
      raw_key = weights.project("attn_k.weight", input)
      validate_projection!(raw_key, kv_width, "K")
      value = weights.project("attn_v.weight", input)
      validate_projection!(value, kv_width, "V")

      q_norm = weights.vector("attn_q_norm.weight")
      k_norm = weights.vector("attn_k_norm.weight")
      validate_projection!(q_norm, config.head_dim, "Q norm")
      validate_projection!(k_norm, config.head_dim, "K norm")

      query = Array(Float32).new(q_width, 0_f32)
      gate = Array(Float32).new(q_width, 0_f32)
      config.n_head.times do |head|
        source = head * 2 * config.head_dim
        target = head * config.head_dim
        config.head_dim.times do |dim|
          query[target + dim] = q_and_gate[source + dim]
          gate[target + dim] = q_and_gate[source + config.head_dim + dim]
        end
      end

      config.n_head.times do |head|
        offset = head * config.head_dim
        rms_norm_slice!(query, offset, config.head_dim, q_norm, config.rms_eps)
        rope_slice!(query, offset, config.head_dim, config.rope_dim, position, config.rope_freq_base)
      end
      config.n_head_kv.times do |head|
        offset = head * config.head_dim
        rms_norm_slice!(raw_key, offset, config.head_dim, k_norm, config.rms_eps)
        rope_slice!(raw_key, offset, config.head_dim, config.rope_dim, position, config.rope_freq_base)
      end

      index_query = weights.project("indexer.q_proj.weight", input)
      validate_projection!(index_query, index_width, "indexer Q")
      raw_index_key = weights.project("indexer.k_proj.weight", input)
      validate_projection!(raw_index_key, config.index_head_dim, "indexer K")
      index_q_norm = weights.vector("indexer.q_norm.weight")
      index_k_norm = weights.vector("indexer.k_norm.weight")
      validate_projection!(index_q_norm, config.index_head_dim, "indexer Q norm")
      validate_projection!(index_k_norm, config.index_head_dim, "indexer K norm")

      config.index_n_head.times do |head|
        offset = head * config.index_head_dim
        rms_norm_slice!(index_query, offset, config.index_head_dim, index_q_norm, config.rms_eps)
        rope_slice!(index_query, offset, config.index_head_dim, config.rope_dim, position, config.rope_freq_base)
      end

      state.append(raw_key, value, raw_index_key, position)

      if state.count % config.compress_ratio == 0
        pool_index = state.pooled_index_key_count
        pooled_key = pooled_index_key(state, config, index_k_norm, pool_index)
        state.append_pooled_index_key(pooled_key)
      end

      selected_indices = selected_key_indices(index_query, state, config)
      context = dense_gqa_context(query, selected_indices, state, config)
      q_width.times do |i|
        context[i] *= sigmoid(gate[i])
      end

      output = weights.project("attn_output.weight", context)
      validate_projection!(output, config.n_embd, "attention output")
      output
    end

    private def pooled_index_key(
      state : AttentionState,
      config : AttentionConfig,
      norm : Array(Float32),
      pool_index : Int32,
    ) : Array(Float32)
      first = pool_index * config.compress_ratio
      pooled = Array(Float32).new(config.index_head_dim, 0_f32)
      config.compress_ratio.times do |member|
        key = state.index_key_at(first + member)
        config.index_head_dim.times do |dim|
          pooled[dim] += key[dim]
        end
      end
      config.index_head_dim.times { |dim| pooled[dim] /= config.compress_ratio.to_f32 }
      rms_norm_slice!(pooled, 0, config.index_head_dim, norm, config.rms_eps)
      rope_slice!(pooled, 0, config.index_head_dim, config.rope_dim, state.position_at(first), config.rope_freq_base)
      pooled
    end

    private def selected_key_indices(
      query : Array(Float32),
      state : AttentionState,
      config : AttentionConfig,
    ) : Array(Int32)
      pool_count = state.pooled_index_key_count
      n_top_pools = config.indexer_top_k // config.compress_ratio
      # All completed groups and the tail fit, so the score cannot change
      # the selected set. Dense attention still sees keys in sequence order.
      return (0...state.count).to_a if pool_count <= n_top_pools

      scores = Array(Float32).new(pool_count, 0_f32)
      score_scale = 1.0_f32 / Math.sqrt(config.index_head_dim.to_f64).to_f32

      pool_count.times do |pool|
        score = 0_f64
        pooled_key = state.pooled_index_key_at(pool)
        config.index_n_head.times do |head|
          query_offset = head * config.index_head_dim
          dot = 0_f64
          config.index_head_dim.times do |dim|
            dot += query[query_offset + dim].to_f64 * pooled_key[dim].to_f64
          end
          score += Math.max(0.0, dot)
        end
        scores[pool] = (score * score_scale).to_f32
      end

      ranked = (0...pool_count).to_a
      ranked.sort! do |left, right|
        comparison = scores[right] <=> scores[left]
        comparison == 0 ? left <=> right : comparison
      end

      selected = [] of Int32
      n_top_pools.times do |rank|
        first = ranked[rank] * config.compress_ratio
        config.compress_ratio.times { |member| selected << first + member }
      end

      # An unfinished group is always retained, independent of its size.
      tail_start = pool_count * config.compress_ratio
      (tail_start...state.count).each { |index| selected << index }
      selected.sort!
      selected
    end

    private def dense_gqa_context(
      query : Array(Float32),
      selected_indices : Array(Int32),
      state : AttentionState,
      config : AttentionConfig,
    ) : Array(Float32)
      raise ArgumentError.new("Qwen4 QSA selected no causal keys") if selected_indices.empty?
      context = Array(Float32).new(config.n_head * config.head_dim, 0_f32)
      heads_per_group = config.n_head // config.n_head_kv
      score_scale = 1.0_f64 / Math.sqrt(config.head_dim.to_f64)

      config.n_head.times do |head|
        query_offset = head * config.head_dim
        kv_offset = (head // heads_per_group) * config.head_dim
        logits = Array(Float64).new(selected_indices.size, 0_f64)

        selected_indices.each_with_index do |index, selected_offset|
          key, _ = state.key_value_at(index)
          dot = 0_f64
          config.head_dim.times do |dim|
            dot += query[query_offset + dim].to_f64 * key[kv_offset + dim].to_f64
          end
          logits[selected_offset] = dot * score_scale
        end

        max_logit = logits[0]
        logits.each { |logit| max_logit = logit if logit > max_logit }
        denominator = 0_f64
        logits.map! do |logit|
          exp = Math.exp(logit - max_logit)
          denominator += exp
          exp
        end

        weighted = Array(Float64).new(config.head_dim, 0_f64)
        selected_indices.each_with_index do |index, selected_offset|
          _, value = state.key_value_at(index)
          probability = logits[selected_offset] / denominator
          config.head_dim.times do |dim|
            weighted[dim] += probability * value[kv_offset + dim].to_f64
          end
        end
        config.head_dim.times { |dim| context[query_offset + dim] = weighted[dim].to_f32 }
      end
      context
    end

    private def rms_norm_slice!(
      values : Array(Float32),
      offset : Int32,
      length : Int32,
      weights : Array(Float32),
      epsilon : Float32,
    ) : Nil
      sum_squares = 0_f64
      length.times do |i|
        value = values[offset + i].to_f64
        sum_squares += value * value
      end
      inverse = 1.0 / Math.sqrt(sum_squares / length + epsilon.to_f64)
      length.times do |i|
        values[offset + i] = (values[offset + i].to_f64 * inverse * weights[i].to_f64).to_f32
      end
    end

    private def rope_slice!(
      values : Array(Float32),
      offset : Int32,
      head_dim : Int32,
      rope_dim : Int32,
      position : Int32,
      frequency_base : Float32,
    ) : Nil
      half = rope_dim // 2
      half.times do |i|
        frequency = 1.0_f64 / frequency_base.to_f64 ** (2.0_f64 * i / rope_dim)
        theta = position.to_f64 * frequency
        cos_theta = Math.cos(theta)
        sin_theta = Math.sin(theta)
        first = offset + i
        second = first + half
        x0 = values[first].to_f64
        x1 = values[second].to_f64
        values[first] = (x0 * cos_theta - x1 * sin_theta).to_f32
        values[second] = (x0 * sin_theta + x1 * cos_theta).to_f32
      end
    end

    private def sigmoid(value : Float32) : Float32
      if value >= 0_f32
        (1.0 / (1.0 + Math.exp(-value.to_f64))).to_f32
      else
        exp_value = Math.exp(value.to_f64)
        (exp_value / (1.0 + exp_value)).to_f32
      end
    end

    private def validate_projection!(values : Array(Float32), expected : Int32, label : String) : Nil
      unless values.size == expected
        raise ArgumentError.new("Qwen4 #{label} projection size mismatch: expected #{expected}, got #{values.size}")
      end
    end
  end
end
