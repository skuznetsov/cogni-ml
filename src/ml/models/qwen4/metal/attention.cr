require "../cpu/attention"
require "./batch_projection"
require "./sparse_pool_selector"
require "./session_snapshot"
require "../../../metal/device"
require "../../../metal/dispatch"
require "../../../core/buffer"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # Causal Qwen4 QSA. It keeps the complete K/V and index caches on the GPU,
    # ranks completed compression pools with the reference scorer, and
    # sends only the top pools plus the unfinished tail into dense GQA.
    class AttentionBlock
      alias View = ExpertProjection::View

      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/attention.metal") }}
      private FLASH_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/attention_flash.metal") }}
      private PACK_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/attention_pack_half.metal") }}
      private MMA_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen35/qwen35_attn_flash_d256.metal") }}
      private SHORT_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/attention_short.metal") }}
      private SHORT_SPLIT_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/attention_short_split.metal") }}

      private SPARSE_SELECT_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/attention_sparse_select.metal") }}
      private SPARSE_SPLIT_SOURCE = "#define QWEN4_SPARSE_CONTEXT 1\n" + SHORT_SPLIT_SOURCE

      private KV_PAIR_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/shared_gateup_q8.metal") }}

      private HALF_KV_DEFINE = "#define QWEN4_KV_F16 1\n"
      private SOURCE_F16 = HALF_KV_DEFINE + SOURCE
      private FLASH_SOURCE_F16 = HALF_KV_DEFINE + FLASH_SOURCE
      private SHORT_SOURCE_F16 = HALF_KV_DEFINE + SHORT_SOURCE
      private SHORT_SPLIT_SOURCE_F16 = HALF_KV_DEFINE + SHORT_SPLIT_SOURCE
      private SPARSE_SPLIT_SOURCE_F16 = HALF_KV_DEFINE + SPARSE_SPLIT_SOURCE

      private MAX_EMBEDDING_WIDTH = 16_384
      private MAX_HEADS = 256
      private MAX_KV_HEADS = 128
      private MAX_HEAD_DIM = 512
      private MAX_INDEX_HEADS = 64
      private MAX_INDEX_HEAD_DIM = 512
      private MAX_TOP_K = 65_536
      private MAX_COMPRESS_RATIO = 4_096
      private MAX_CAPACITY = 1_048_576
      private MAX_CACHE_BYTES = 2_i64 * 1024 * 1024 * 1024
      private MAX_WORKSPACE_BYTES = 512_i64 * 1024 * 1024
      private CONTEXT_THREADS = 512
      private SPARSE_D256_THREADS = 256
      private SCALAR_THREADS = 128
      private PREPARE_SIMD_WIDTH = 32
      private FLASH_ROWS = 4
      private FLASH_THREADS = 256
      private SHORT_SPLIT_MIN_PREFIX = 1280
      private SHORT_SPLIT_PARTS = 24
      private SHORT_SPLIT_PART_WIDTH = 256 + 2
      # Native short sessions end at 2,056 positions with four rows per pool.
      private LEGACY_SPARSE_MAX_POOLS = 514
      private SCORE_TILE = 16
      private SCORE_THREADS = SCORE_TILE * SCORE_TILE
      private TWO_POOL_SCORE_THREADS = SCORE_THREADS // 2
      # Keep short queries on the single-pool scorer, which wins at width 1.
      private TWO_POOL_SCORE_MIN_POOLS = 8192
      private SPARSE_TILE_ROWS = 32
      private SPARSE_CONTEXT_ROWS      = 8 * SPARSE_TILE_ROWS
      private SPARSE_CONTEXT_TAIL_ROWS = 2 * SPARSE_TILE_ROWS
      private SPARSE_PREFILL_PARTS = 4
      private MMA_ROWS = 8
      private MMA_THREADS = 128
      private MMA_THREADGROUP_BYTES = 16_384

      private record WorkspaceLayout,
        q_and_gate : Int64,
        raw_key : Int64,
        raw_value : Int64,
        raw_index_query : Int64,
        raw_index_key : Int64,
        query : Int64,
        gate : Int64,
        index_query : Int64,
        context : Int64,
        pool_mean : Int64,
        scores : Int64,
        ranked_pools : Int64,
        selected_tokens : Int64,
        dense_scratch : Int64,
        bytes : Int64

      @config : ML::GGUF::Qwen4::AttentionConfig
      @capacity : Int32
      @q_width : Int32
      @q_gate_width : Int32
      @kv_width : Int32
      @kv_row_bytes : Int64
      @index_width : Int32
      @pool_capacity : Int32
      @top_pool_count : Int32
      @max_selected_tokens : Int32
      @workspace : WorkspaceLayout
      @cache : ML::MetalBuffer
      @key_offset : Int64
      @value_offset : Int64
      @raw_index_tail_offset : Int64
      @raw_index_tail_slots : Int32
      @raw_index_history_floor = 0
      @pooled_key_offset : Int64
      @cache_bytes : Int64
      @positions : Array(Int32)
      @count = 0
      @last_position : Int32? = nil
      @closed = false

      def initialize(@config : ML::GGUF::Qwen4::AttentionConfig, @capacity : Int32, *, @fast_prefill : Bool = false, @kv_f16 : Bool = false, @batched_sparse : Bool = false)
        validate_config!
        unless @capacity.in?(1..MAX_CAPACITY)
          raise ArgumentError.new("Qwen4 Metal attention capacity must be in 1..#{MAX_CAPACITY}")
        end

        @q_width = checked_int32_product(@config.n_head, @config.head_dim, "query width")
        @q_gate_width = checked_int32_product(@q_width, 2, "Q and gate width")
        @kv_width = checked_int32_product(@config.n_head_kv, @config.head_dim, "KV width")
        @index_width = checked_int32_product(@config.index_n_head, @config.index_head_dim, "index query width")
        @pool_capacity = @capacity // @config.compress_ratio
        @top_pool_count = @config.indexer_top_k // @config.compress_ratio
        @max_selected_tokens = Math.min(@capacity, @config.indexer_top_k + @config.compress_ratio - 1)
        @workspace = workspace_layout
        if @workspace.bytes > MAX_WORKSPACE_BYTES
          raise ArgumentError.new("Qwen4 Metal attention workspace exceeds the allocation bound")
        end

        @key_offset = 0_i64
        @kv_row_bytes = @kv_width.to_i64 * (@kv_f16 ? sizeof(UInt16) : sizeof(Float32))
        key_bytes = @kv_row_bytes * @capacity
        @value_offset = key_bytes
        value_bytes = key_bytes
        @raw_index_tail_offset = checked_add(@value_offset, value_bytes, "Qwen4 index cache")
        # Two groups retain all members of any partial pool exposed by a
        # one- or two-row verification rollback, including at ring wrap.
        @raw_index_tail_slots = Math.min(@capacity, 2 * @config.compress_ratio)
        tail_bytes = checked_bytes(@raw_index_tail_slots, @config.index_head_dim, "Qwen4 raw index tail")
        @pooled_key_offset = checked_add(@raw_index_tail_offset, tail_bytes, "Qwen4 pooled index cache")
        pooled_bytes = checked_bytes(@pool_capacity, @config.index_head_dim, "Qwen4 pooled index cache")
        @cache_bytes = checked_add(@pooled_key_offset, pooled_bytes, "Qwen4 attention cache")
        if @cache_bytes > MAX_CACHE_BYTES
          raise ArgumentError.new("Qwen4 Metal attention cache exceeds the 2 GiB per-layer bound")
        end

        @positions = Array(Int32).new(@capacity, -1)
        @cache = ML::MetalBuffer.new(@cache_bytes, ML::StorageMode::Private)
      end

      def workspace_bytes(tokens : Int32 = 1) : Int64
        tokens == 1 ? @workspace.bytes : workspace_layout(tokens).bytes
      end

      def close : Nil
        return if @closed
        @closed = true
        @cache.release
      end

      # Decoder sessions use contiguous positions starting at zero.
      # Write only the populated KV rows, raw tail and completed pools.
      def transfer_session(snapshot : SessionSnapshot, count : Int32, start : Int32, restore_state : Bool) : Nil
        ensure_open!
        unless count.in?(1..@capacity) && start.in?(0...count)
          raise IO::Error.new("Invalid Qwen4 attention session length")
        end
        history_floor = Math.max(0, count - @raw_index_tail_slots)
        if snapshot.restoring?
          raise IO::Error.new("Qwen4 attention restore does not start at the cache tail") unless @count == start
        elsif @count != count || @last_position != count - 1 ||
              @raw_index_history_floor != history_floor || (start...count).any? { |i| @positions[i] != i }
          raise IO::Error.new("Qwen4 attention cache is outside the sequential session format")
        end

        kv_start = @kv_row_bytes * start
        kv_bytes = @kv_row_bytes * (count - start)
        index_row_bytes = @config.index_head_dim.to_i64 * sizeof(Float32)
        pool_start = start // @config.compress_ratio
        pools = count // @config.compress_ratio - pool_start
        snapshot.transfer(@cache, @key_offset + kv_start, kv_bytes)
        snapshot.transfer(@cache, @value_offset + kv_start, kv_bytes)
        snapshot.transfer(@cache, @raw_index_tail_offset, index_row_bytes * Math.min(count, @raw_index_tail_slots), restore_buffer: restore_state)
        snapshot.transfer(@cache, @pooled_key_offset + index_row_bytes * pool_start, index_row_bytes * pools)

        if snapshot.restoring?
          (start...count).each { |i| @positions[i] = i }
          @count = count
          @last_position = count - 1
          @raw_index_history_floor = history_floor
        end
      end

      # `weights` is bound to the same borrowed encoder. Its project calls add
      # the five checkpoint GEMVs to this command before the QSA kernels.
      def encode(
        encoder : ML::Metal::ComputeEncoder,
        weights,
        input : View,
        output : View,
        workspace : View,
        position : Int32,
      ) : Nil
        encode_rows(encoder, weights, input, output, workspace, position, 1) do |suffix, from, to, in_dim, out_dim|
          weights.project(suffix, from, to, in_dim, out_dim)
        end
      end

      def encode_batch(encoder : ML::Metal::ComputeEncoder, weights, input : View, output : View,
                       workspace : View, position : Int32, tokens : Int32) : Nil
        encode_rows(encoder, weights, input, output, workspace, position, tokens) do |suffix, from, to, in_dim, out_dim|
          weights.project(suffix, from, to, in_dim, out_dim, tokens)
        end
      end

      # Seed K/V and index pools for rows whose attention output is unused.
      def encode_cache_batch(encoder : ML::Metal::ComputeEncoder, weights, input : View,
                             workspace : View, position : Int32, tokens : Int32) : Nil
        encode_rows(encoder, weights, input, nil, workspace, position, tokens) do |suffix, from, to, in_dim, out_dim|
          weights.project(suffix, from, to, in_dim, out_dim, tokens)
        end
      end

      def discard_last(position : Int32) : Nil
        unless @count >= 2 && @last_position == position
          raise IO::Error.new("Invalid Qwen4 attention verification position")
        end
        retained = @count - 1
        partial_start = retained - retained % @config.compress_ratio
        if retained != partial_start && partial_start < @raw_index_history_floor
          raise IO::Error.new("Qwen4 attention rollback exceeds retained raw index history")
        end
        @count = retained
        @positions[@count] = -1
        @last_position = @positions[@count - 1]
        # A rejected row's completed pool is outside the new count.
        # The next write completing that pool rebuilds it from the live rows.
      end

      private def encode_rows(encoder : ML::Metal::ComputeEncoder, weights, input : View, output : View?,
                              workspace : View, position : Int32, tokens : Int32, &) : Nil
        ensure_open!
        validate_position!(position)
        unless tokens.in?(1..(@capacity - @count)) && tokens - 1 <= Int32::MAX - position
          raise ArgumentError.new("Qwen4 Metal attention batch exceeds the available positions")
        end
        last_pool_count = (@count + tokens) // @config.compress_ratio
        if output && last_pool_count > Math.max(@top_pool_count, LEGACY_SPARSE_MAX_POOLS) && !batched_sparse?
          raise ArgumentError.new("Qwen4 attention requires tiled sparse QSA for #{last_pool_count} completed pools")
        end

        input_bytes = checked_bytes(tokens, @config.n_embd, "Qwen4 attention input")
        input.validate!(input_bytes, "attention input")
        output.try &.validate!(input_bytes, "attention output")
        layout = tokens == 1 ? @workspace : workspace_layout(tokens)
        workspace.validate!(layout.bytes, "attention workspace")
        validate_io_views!(input, output, workspace, input_bytes, layout.bytes)
        layout_views = workspace_views(workspace, layout)

        q_norm = weights.vector("attn_q_norm.weight")
        k_norm = weights.vector("attn_k_norm.weight")
        index_q_norm = weights.vector("indexer.q_norm.weight")
        index_k_norm = weights.vector("indexer.k_norm.weight")
        {
          {q_norm, @config.head_dim, "Q norm"},
          {k_norm, @config.head_dim, "K norm"},
          {index_q_norm, @config.index_head_dim, "index Q norm"},
          {index_k_norm, @config.index_head_dim, "index K norm"},
        }.each do |view, width, label|
          validate_vector!(view, width, label, workspace, output, input_bytes, layout.bytes)
        end

        # The last dense row has at most top_pool_count completed groups.
        # The first row after that limit must see the native sparse selector.
        dense_limit = @config.indexer_top_k + @config.compress_ratio - 1
        yield "attn_q.weight", input, layout_views[:q_and_gate], @config.n_embd, @q_gate_width if output
        unless encode_kv_pair(encoder, weights, input, layout_views[:raw_key], layout_views[:raw_value], tokens)
          yield "attn_k.weight", input, layout_views[:raw_key], @config.n_embd, @kv_width
          yield "attn_v.weight", input, layout_views[:raw_value], @config.n_embd, @kv_width
        end
        if output && @count + tokens > dense_limit
          yield "indexer.q_proj.weight", input, layout_views[:raw_index_query], @config.n_embd, @index_width
        end
        yield "indexer.k_proj.weight", input, layout_views[:raw_index_key], @config.n_embd, @config.index_head_dim

        prepared_rows = if output.nil?
                          tokens
                        elsif flash_shape?
                          Math.min(tokens, Math.max(0, dense_limit - @count))
                        else
                          0
                        end
        if prepared_rows > 0
          encode_cache_rows(encoder, layout_views, q_norm, k_norm, index_q_norm, index_k_norm,
            position, prepared_rows, prepare_query: !output.nil?)
          if output
            scratch = View.new(workspace.buffer, workspace.offset + layout.dense_scratch)
            if mma_prefill?(tokens)
              encode_mma_context(encoder, layout_views, scratch, prepared_rows)
            elsif short_split_context?(prepared_rows)
              encode_short_split_context(encoder, layout_views, scratch, prepared_rows)
            else
              encode_dense_context(encoder, layout_views, prepared_rows)
            end
          end
          @count += prepared_rows
          @last_position = position + (prepared_rows - 1)
        end
        return unless output

        if prepared_rows < tokens && batched_sparse?
          scratch = View.new(workspace.buffer, workspace.offset + layout.dense_scratch)
          row = prepared_rows
          while row < tokens
            rows = sparse_context_rows(tokens - row)
            first_slot = @count
            # Reuse score scratch while keeping queries, gates and selections
            # from every tile available to the combined context dispatch.
            tile = 0
            while tile < rows
              tile_rows = Math.min(rows - tile, SPARSE_TILE_ROWS)
              views = sparse_tile_views(layout_views, row + tile, tile, tile_rows)
              encode_sparse_selection_rows(encoder, views, scratch, q_norm, k_norm, index_q_norm, index_k_norm,
                position + row + tile, tile_rows)
              tile += tile_rows
            end
            views = sparse_tile_views(layout_views, row, 0, rows)
            encode_short_split_context(encoder, views, scratch, rows, sparse: true, first_slot: first_slot)
            row += rows
          end
        else
          (prepared_rows...tokens).each do |row|
            encode_token(encoder, row_views(layout_views, row), q_norm, k_norm, index_q_norm, index_k_norm, position + row)
          end
        end
        yield "attn_output.weight", layout_views[:context], output, @q_width, @config.n_embd
      end

      private def sparse_context_rows(remaining : Int32) : Int32
        return SPARSE_CONTEXT_ROWS if remaining >= SPARSE_CONTEXT_ROWS
        return SPARSE_CONTEXT_TAIL_ROWS if remaining >= SPARSE_CONTEXT_TAIL_ROWS
        Math.min(remaining, SPARSE_TILE_ROWS)
      end

      private def sparse_tile_views(views, row : Int32, tile : Int32, rows : Int32)
        row_views(views, row, rows).merge({
          query:           row_view(views[:query], tile, @q_width, rows),
          gate:            row_view(views[:gate], tile, @q_width, rows),
          selected_tokens: row_view(views[:selected_tokens], tile, @max_selected_tokens, rows),
        })
      end

      private def row_views(views, row : Int32, rows : Int32 = 1)
        views.merge({
          q_and_gate:      row_view(views[:q_and_gate], row, @q_gate_width, rows),
          raw_key:         row_view(views[:raw_key], row, @kv_width, rows),
          raw_value:       row_view(views[:raw_value], row, @kv_width, rows),
          raw_index_query: row_view(views[:raw_index_query], row, @index_width, rows),
          raw_index_key:   row_view(views[:raw_index_key], row, @config.index_head_dim, rows),
          context:         row_view(views[:context], row, @q_width, rows),
        })
      end

      private def encode_kv_pair(encoder, weights, input : View, keys : View, values : View, tokens : Int32) : Bool
        return false unless tokens.in?(1..2) && @config.n_embd == 2048 && @kv_width == 512
        return false unless weights.responds_to?(:q8_projection_view?)
        key_weights = weights.q8_projection_view?("attn_k.weight", 2048, 512)
        value_weights = weights.q8_projection_view?("attn_v.weight", 2048, 512)
        return false unless key_weights && value_weights

        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_qsa_kv_q8_pair", KV_PAIR_SOURCE)
        return false unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 128

        weight_bytes = 512_i64 * (2048 // 32) * 34
        output_bytes = tokens.to_i64 * 512 * sizeof(Float32)
        key_weights.validate!(weight_bytes, "QSA key projection weights")
        value_weights.validate!(weight_bytes, "QSA value projection weights")
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(key_weights.buffer, 0, offset: key_weights.offset, length: weight_bytes)
        encoder.set_buffer(value_weights.buffer, 1, offset: value_weights.offset, length: weight_bytes)
        encoder.set_buffer(input.buffer, 2, offset: input.offset, length: tokens.to_i64 * 2048 * sizeof(Float32))
        encoder.set_buffer(keys.buffer, 3, ML::Metal::BufferAccess::Write, offset: keys.offset, length: output_bytes)
        encoder.set_buffer(values.buffer, 4, ML::Metal::BufferAccess::Write, offset: values.offset, length: output_bytes)
        encoder.set_value(tokens.to_u32, 5)
        encoder.dispatch_threadgroups({128, 1, 1}, {128, 1, 1})
        true
      end

      private def encode_token(encoder : ML::Metal::ComputeEncoder, layout_views, q_norm : View,
                               k_norm : View, index_q_norm : View, index_k_norm : View, position : Int32) : Nil
        new_count = @count + 1
        pool_count = new_count // @config.compress_ratio
        sparse = pool_count > @top_pool_count
        encode_cache_rows(encoder, layout_views, q_norm, k_norm, index_q_norm, index_k_norm, position, 1, sparse)

        selected_count = if sparse
                           @config.indexer_top_k + new_count - pool_count * @config.compress_ratio
                         else
                           new_count
                         end
        if sparse
          encode_sparse_selection(encoder, layout_views, pool_count, new_count)
        end
        encode_context(encoder, layout_views, selected_count, sparse)

        @count = new_count
        @last_position = position
      end

      private def encode_cache_rows(encoder : ML::Metal::ComputeEncoder, views, q_norm : View,
                                    k_norm : View, index_q_norm : View, index_k_norm : View,
                                    position : Int32, rows : Int32, prepare_index_query : Bool = false,
                                    *, prepare_query : Bool = true) : Nil
        next_count = @count + rows
        rows.times do |row|
          @positions[@count + row] = position + row
        end
        first_pool = @count // @config.compress_ratio
        pool_count = next_count // @config.compress_ratio - first_pool
        if rows > 1 && pool_count > 0
          # Finish pools directly from the projected batch and old tail before
          # prepare overwrites the tail with the newest rows.
          encode_pools_batch(encoder, views[:raw_index_key], index_k_norm, first_pool, pool_count, position)
        end
        encode_prepare(encoder, views, q_norm, k_norm, index_q_norm, position, rows, prepare_index_query,
          prepare_query: prepare_query)
        if rows == 1 && pool_count > 0
          first_slot = first_pool * @config.compress_ratio
          encode_pool(encoder, views, index_k_norm, first_pool, first_slot, @positions[first_slot])
        end
        @raw_index_history_floor = Math.max(@raw_index_history_floor, next_count - @raw_index_tail_slots)
      end

      private def mma_prefill?(tokens : Int32) : Bool
        @fast_prefill && tokens >= BatchProjection::FAST_PREFILL_MIN_TOKENS && @config.n_head_kv == 2 &&
          flash_shape? && @capacity <= 8192
      end

      private def flash_shape? : Bool
        @config.head_dim == 256 && @config.n_head == 8 * @config.n_head_kv
      end

      private def batched_sparse? : Bool
        @batched_sparse && @top_pool_count > 0 && @pool_capacity > @top_pool_count && short_split_shape_geometry?
      end

      private def short_split_shape_geometry? : Bool
        flash_shape? && @config.n_head_kv == 2
      end

      private def short_split_shape? : Bool
        short_split_shape_geometry? && @capacity > SHORT_SPLIT_MIN_PREFIX
      end

      private def short_split_context?(rows : Int32) : Bool
        rows < FLASH_ROWS && @count >= SHORT_SPLIT_MIN_PREFIX && short_split_shape?
      end

      private def short_split_bytes(rows : Int32, parts : Int32 = SHORT_SPLIT_PARTS) : Int64
        checked_bytes(rows * @config.n_head, parts * SHORT_SPLIT_PART_WIDTH,
          "Qwen4 split attention scratch")
      end

      private def validate_config! : Nil
        unless @config.n_embd.in?(1..MAX_EMBEDDING_WIDTH) &&
               @config.n_head.in?(1..MAX_HEADS) && @config.n_head_kv.in?(1..MAX_KV_HEADS) &&
               @config.head_dim.in?(1..MAX_HEAD_DIM) &&
               @config.index_n_head.in?(1..MAX_INDEX_HEADS) &&
               @config.index_head_dim.in?(1..MAX_INDEX_HEAD_DIM) &&
               @config.indexer_top_k.in?(1..MAX_TOP_K) &&
               @config.compress_ratio.in?(2..MAX_COMPRESS_RATIO)
          raise ArgumentError.new("Qwen4 Metal attention dimensions exceed checkpoint bounds")
        end
      end

      private def validate_position!(position : Int32) : Nil
        raise ArgumentError.new("Qwen4 Metal attention position must be non-negative") if position < 0
        if previous = @last_position
          raise ArgumentError.new("Qwen4 Metal attention positions must increase") if position <= previous
        end
        raise ArgumentError.new("Qwen4 Metal attention cache exceeded capacity #{@capacity}") if @count >= @capacity
      end

      private def workspace_layout(tokens : Int32 = 1) : WorkspaceLayout
        offset = 0_i64
        q_and_gate, offset = workspace_slot(offset, @q_gate_width, "Q and gate projection", tokens)
        raw_key, offset = workspace_slot(offset, @kv_width, "K projection", tokens)
        raw_value, offset = workspace_slot(offset, @kv_width, "V projection", tokens)
        raw_index_query, offset = workspace_slot(offset, @index_width, "index Q projection", tokens)
        raw_index_key, offset = workspace_slot(offset, @config.index_head_dim, "index K projection", tokens)
        query_rows = flash_shape? ? tokens : 1
        query, offset = workspace_slot(offset, @q_width, "query", query_rows)
        gate, offset = workspace_slot(offset, @q_width, "gate", query_rows)
        sparse_rows = batched_sparse? ? Math.min(tokens, SPARSE_TILE_ROWS) : 1
        index_query, offset = workspace_slot(offset, @index_width, "index query", sparse_rows)
        context, offset = workspace_slot(offset, @q_width, "attention context", tokens)
        pool_mean, offset = workspace_slot(offset, @config.index_head_dim, "pooled index mean")
        scores, offset = workspace_slot(offset, @pool_capacity, "pool scores", sparse_rows)
        ranked_pools, offset = workspace_slot(offset, batched_sparse? ? 0 : @pool_capacity, "pool ranks")
        sparse_context = batched_sparse? ? sparse_context_rows(tokens) : 1
        selected_tokens, offset = workspace_slot(offset, @max_selected_tokens, "selected tokens", sparse_context)
        dense_scratch = offset
        split_bytes = short_split_shape? ? short_split_bytes(Math.min(tokens, FLASH_ROWS - 1)) : 0_i64
        # Two F16 arrays use the same byte count as one F32 array.
        packed_bytes = mma_prefill?(tokens) && !@kv_f16 ?
          checked_bytes(@capacity, @kv_width, "Qwen4 half K/V scratch") : 0_i64
        sparse_bytes = if batched_sparse?
                         {short_split_bytes(sparse_context, SPARSE_PREFILL_PARTS),
                          short_split_bytes(Math.min(sparse_rows, FLASH_ROWS - 1)),
                          SparsePoolSelector.workspace_bytes(@pool_capacity),
                          BatchedSparsePoolSelector.workspace_bytes(@pool_capacity, sparse_rows)}.max
                       else
                         0_i64
                       end
        offset = checked_add(offset, {split_bytes, packed_bytes, sparse_bytes}.max, "Qwen4 attention workspace")
        WorkspaceLayout.new(q_and_gate, raw_key, raw_value, raw_index_query, raw_index_key,
          query, gate, index_query, context, pool_mean, scores, ranked_pools, selected_tokens, dense_scratch, offset)
      end

      private def workspace_slot(offset : Int64, elements : Int32, label : String, tokens : Int32 = 1) : {Int64, Int64}
        bytes = checked_bytes(tokens, elements, "Qwen4 #{label}")
        {offset, checked_add(offset, bytes, "Qwen4 attention workspace")}
      end

      private def workspace_views(workspace : View, layout : WorkspaceLayout) : NamedTuple(
        q_and_gate: View, raw_key: View, raw_value: View, raw_index_query: View, raw_index_key: View,
        query: View, gate: View, index_query: View, context: View, pool_mean: View, scores: View,
        ranked_pools: View, selected_tokens: View,
      )
        {
          q_and_gate: View.new(workspace.buffer, workspace.offset + layout.q_and_gate),
          raw_key: View.new(workspace.buffer, workspace.offset + layout.raw_key),
          raw_value: View.new(workspace.buffer, workspace.offset + layout.raw_value),
          raw_index_query: View.new(workspace.buffer, workspace.offset + layout.raw_index_query),
          raw_index_key: View.new(workspace.buffer, workspace.offset + layout.raw_index_key),
          query: View.new(workspace.buffer, workspace.offset + layout.query),
          gate: View.new(workspace.buffer, workspace.offset + layout.gate),
          index_query: View.new(workspace.buffer, workspace.offset + layout.index_query),
          context: View.new(workspace.buffer, workspace.offset + layout.context),
          pool_mean: View.new(workspace.buffer, workspace.offset + layout.pool_mean),
          scores: View.new(workspace.buffer, workspace.offset + layout.scores),
          ranked_pools: View.new(workspace.buffer, workspace.offset + layout.ranked_pools),
          selected_tokens: View.new(workspace.buffer, workspace.offset + layout.selected_tokens),
        }
      end

      private def validate_io_views!(input : View, output : View?, workspace : View,
                                     row_bytes : Int64, workspace_bytes : Int64) : Nil
        if input.buffer == @cache || output.try(&.buffer) == @cache || workspace.buffer == @cache
          raise ArgumentError.new("Qwen4 Metal attention cache must be disjoint from caller views")
        end
        if input.overlaps?(row_bytes, workspace, workspace_bytes) ||
           (output && (input.overlaps?(row_bytes, output, row_bytes) ||
                       output.overlaps?(row_bytes, workspace, workspace_bytes)))
          raise ArgumentError.new("Qwen4 Metal attention input, output and workspace must be disjoint")
        end
      end

      private def validate_vector!(view : View, width : Int32, label : String,
                                   workspace : View, output : View?, output_bytes : Int64, workspace_bytes : Int64) : Nil
        bytes = checked_bytes(1, width, "Qwen4 #{label}")
        view.validate!(bytes, label)
        if view.buffer == @cache || view.overlaps?(bytes, workspace, workspace_bytes) ||
           (output && view.overlaps?(bytes, output, output_bytes))
          raise ArgumentError.new("Qwen4 Metal attention writable views overlap #{label}")
        end
      end

      private def row_view(view : View, row : Int32, width : Int32, rows : Int32) : View
        stride = width.to_i64 * sizeof(Float32)
        View.new(view.buffer, view.offset + stride * row, stride * rows)
      end

      private def encode_prepare(
        encoder : ML::Metal::ComputeEncoder,
        views,
        q_norm : View,
        k_norm : View,
        index_q_norm : View,
        position : Int32,
        tokens : Int32,
        prepare_index_query : Bool,
        *,
        prepare_query : Bool = true,
      ) : Nil
        prepare = parallel_prepare_pipeline if tokens <= 2 || (prepare_index_query && tokens == SPARSE_TILE_ROWS)
        parallel = !prepare.nil?
        prepare ||= @kv_f16 ? ML::Metal::PipelineCache.get_or_compile("qwen4_qsa_prepare_f16", SOURCE_F16) : pipeline("qwen4_qsa_prepare")
        encoder.set_pipeline(prepare)
        encoder.set_buffer(views[:q_and_gate].buffer, 0, offset: views[:q_and_gate].offset)
        encoder.set_buffer(views[:raw_key].buffer, 1, offset: views[:raw_key].offset)
        encoder.set_buffer(views[:raw_value].buffer, 2, offset: views[:raw_value].offset)
        encoder.set_buffer(views[:raw_index_query].buffer, 3, offset: views[:raw_index_query].offset)
        encoder.set_buffer(views[:raw_index_key].buffer, 4, offset: views[:raw_index_key].offset)
        encoder.set_buffer(q_norm.buffer, 5, offset: q_norm.offset)
        encoder.set_buffer(k_norm.buffer, 6, offset: k_norm.offset)
        encoder.set_buffer(index_q_norm.buffer, 7, offset: index_q_norm.offset)
        encoder.set_buffer(views[:query].buffer, 8, ML::Metal::BufferAccess::Write, offset: views[:query].offset)
        encoder.set_buffer(views[:gate].buffer, 9, ML::Metal::BufferAccess::Write, offset: views[:gate].offset)
        encoder.set_buffer(views[:index_query].buffer, 10, ML::Metal::BufferAccess::Write, offset: views[:index_query].offset)
        encoder.set_buffer(@cache, 11, ML::Metal::BufferAccess::Write, offset: @key_offset + @kv_row_bytes * @count)
        encoder.set_buffer(@cache, 12, ML::Metal::BufferAccess::Write, offset: @value_offset + @kv_row_bytes * @count)
        encoder.set_buffer(@cache, 13, ML::Metal::BufferAccess::Write, offset: @raw_index_tail_offset)
        query_heads = prepare_query ? @config.n_head : 0
        encoder.set_value(query_heads.to_u32, 14)
        encoder.set_value(@config.n_head_kv.to_u32, 15)
        index_heads = prepare_index_query ? @config.index_n_head : 0
        encoder.set_value(index_heads.to_u32, 16)
        encoder.set_value(@config.head_dim.to_u32, 17)
        encoder.set_value(@config.index_head_dim.to_u32, 18)
        encoder.set_value(@config.rope_dim.to_u32, 19)
        encoder.set_value(position.to_u32, 20)
        encoder.set_value(@config.rope_freq_base, 21)
        encoder.set_value(@config.rms_eps, 22)
        encoder.set_value(@kv_width.to_u32, 23)
        encoder.set_value(@count.to_u32, 24)
        encoder.set_value(@raw_index_tail_slots.to_u32, 25)
        encoder.set_value(Math.max(0, tokens - @raw_index_tail_slots).to_u32, 26)
        vectors = query_heads + @config.n_head_kv + index_heads
        copies = @kv_width + @config.index_head_dim
        if parallel
          groups = vectors + (copies + PREPARE_SIMD_WIDTH - 1) // PREPARE_SIMD_WIDTH
          encoder.dispatch_threadgroups({groups, tokens, 1}, {PREPARE_SIMD_WIDTH, 1, 1})
        else
          encoder.dispatch_threadgroups({(vectors + copies - 1) // SCALAR_THREADS + 1, tokens, 1}, {SCALAR_THREADS, 1, 1})
        end
      end

      private def parallel_prepare_pipeline : ML::Metal::ComputePipeline?
        prepare = if @kv_f16
                    ML::Metal::PipelineCache.get_or_compile("qwen4_qsa_prepare_parallel_f16", SOURCE_F16)
                  else
                    pipeline("qwen4_qsa_prepare_parallel")
                  end
        if prepare.thread_execution_width == PREPARE_SIMD_WIDTH &&
           prepare.max_total_threads_per_threadgroup >= PREPARE_SIMD_WIDTH
          prepare
        end
      end

      private def encode_pool(
        encoder : ML::Metal::ComputeEncoder,
        views,
        index_k_norm : View,
        pool_index : Int32,
        first_slot : Int32,
        first_position : Int32,
      ) : Nil
        encoder.set_pipeline(pipeline("qwen4_qsa_pool_mean"))
        encoder.set_buffer(@cache, 0, offset: @raw_index_tail_offset)
        encoder.set_buffer(views[:pool_mean].buffer, 1, ML::Metal::BufferAccess::Write, offset: views[:pool_mean].offset)
        encoder.set_value((first_slot % @raw_index_tail_slots).to_u32, 2)
        encoder.set_value(@config.index_head_dim.to_u32, 3)
        encoder.set_value(@config.compress_ratio.to_u32, 4)
        encoder.set_value(@raw_index_tail_slots.to_u32, 5)
        encoder.dispatch_1d(@config.index_head_dim, SCALAR_THREADS)

        pooled_offset = @pooled_key_offset + pool_index.to_i64 * @config.index_head_dim * sizeof(Float32)
        encoder.set_pipeline(pipeline("qwen4_qsa_pool_norm_rope"))
        encoder.set_buffer(views[:pool_mean].buffer, 0, offset: views[:pool_mean].offset)
        encoder.set_buffer(index_k_norm.buffer, 1, offset: index_k_norm.offset)
        encoder.set_buffer(@cache, 2, ML::Metal::BufferAccess::Write, offset: pooled_offset)
        encoder.set_value(@config.index_head_dim.to_u32, 3)
        encoder.set_value(@config.rope_dim.to_u32, 4)
        encoder.set_value(first_position.to_u32, 5)
        encoder.set_value(@config.rope_freq_base, 6)
        encoder.set_value(@config.rms_eps, 7)
        encoder.dispatch_1d(1, 1)
      end

      private def encode_pools_batch(encoder : ML::Metal::ComputeEncoder, raw_index_key : View, index_k_norm : View,
                                     first_pool : Int32, pool_count : Int32, position : Int32) : Nil
        first_slot = first_pool * @config.compress_ratio
        pooled_offset = @pooled_key_offset + first_pool.to_i64 * @config.index_head_dim * sizeof(Float32)
        encoder.set_pipeline(pipeline("qwen4_qsa_pool_batch"))
        encoder.set_buffer(@cache, 0, offset: @raw_index_tail_offset)
        encoder.set_buffer(index_k_norm.buffer, 1, offset: index_k_norm.offset)
        encoder.set_buffer(@cache, 2, ML::Metal::BufferAccess::Write, offset: pooled_offset)
        encoder.set_value(first_slot.to_u32, 3)
        encoder.set_value(@count.to_u32, 4)
        encoder.set_value(pool_count.to_u32, 5)
        encoder.set_value(@config.index_head_dim.to_u32, 6)
        encoder.set_value(@config.compress_ratio.to_u32, 7)
        encoder.set_value(@config.rope_dim.to_u32, 8)
        # Only the first newly completed pool may start before the batch.
        encoder.set_value(@positions[first_slot].to_u32, 9)
        encoder.set_value(position.to_u32, 10)
        encoder.set_value(@config.rope_freq_base, 11)
        encoder.set_value(@config.rms_eps, 12)
        encoder.set_buffer(raw_index_key.buffer, 13, offset: raw_index_key.offset)
        encoder.set_value(@raw_index_tail_slots.to_u32, 14)
        scratch_bytes = (@config.index_head_dim + 1) * sizeof(Float32)
        encoder.set_threadgroup_memory((scratch_bytes + 15) // 16 * 16, 0)
        encoder.dispatch_threadgroups({pool_count, 1, 1}, {SCALAR_THREADS, 1, 1})
      end

      private def encode_sparse_selection_rows(encoder : ML::Metal::ComputeEncoder, views, scratch : View,
                                               q_norm : View, k_norm : View, index_q_norm : View, index_k_norm : View,
                                               position : Int32, rows : Int32) : Nil
        first_count = @count + 1
        next_count = @count + rows
        max_pools = next_count // @config.compress_ratio
        if rows == 1 && max_pools > @top_pool_count && SparsePoolSelector.supports?(max_pools)
          wide_selector = SparsePoolSelector.new
        elsif rows == SPARSE_TILE_ROWS && first_count // @config.compress_ratio > @top_pool_count &&
              BatchedSparsePoolSelector.supports?(max_pools, rows)
          batched_selector = BatchedSparsePoolSelector.new
        else
          selector = ML::Metal::PipelineCache.get_or_compile("qwen4_qsa_select_sparse_batch", SPARSE_SELECT_SOURCE)
          unless selector.thread_execution_width == 32 && selector.max_total_threads_per_threadgroup >= SCALAR_THREADS
            raise "Unsupported Metal SIMD layout for Qwen4 sparse pool selection"
          end
        end
        encode_cache_rows(encoder, views, q_norm, k_norm, index_q_norm, index_k_norm, position, rows, true)

        tiled_score = @config.index_n_head == 4 && @config.index_head_dim == 128
        two_pool_score = tiled_score && rows == SPARSE_TILE_ROWS && max_pools >= TWO_POOL_SCORE_MIN_POOLS
        score_name = if two_pool_score
                       "qwen4_qsa_score_sparse_tiled_2p_4x128"
                     elsif tiled_score
                       "qwen4_qsa_score_sparse_tiled_4x128"
                     else
                       "qwen4_qsa_score_sparse_batch"
                     end
        scorer = ML::Metal::PipelineCache.get_or_compile(score_name, SPARSE_SELECT_SOURCE)
        encoder.set_pipeline(scorer)
        encoder.set_buffer(views[:index_query].buffer, 0, offset: views[:index_query].offset)
        encoder.set_buffer(@cache, 1, offset: @pooled_key_offset)
        encoder.set_buffer(views[:scores].buffer, 2, ML::Metal::BufferAccess::Write, offset: views[:scores].offset)
        encoder.set_value(first_count.to_u32, 3)
        encoder.set_value(max_pools.to_u32, 4)
        encoder.set_value(@config.compress_ratio.to_u32, 7)
        if tiled_score
          encoder.set_value(rows.to_u32, 5)
          threads = two_pool_score ? TWO_POOL_SCORE_THREADS : SCORE_THREADS
          encoder.dispatch_threadgroups({(max_pools + SCORE_TILE - 1) // SCORE_TILE, (rows + SCORE_TILE - 1) // SCORE_TILE, 1}, {threads, 1, 1})
        else
          encoder.set_value(@config.index_n_head.to_u32, 5)
          encoder.set_value(@config.index_head_dim.to_u32, 6)
          encoder.dispatch_threadgroups({(max_pools + SCALAR_THREADS - 1) // SCALAR_THREADS, rows, 1}, {SCALAR_THREADS, 1, 1})
        end

        if wide_selector
          wide_selector.encode(encoder, views[:scores], views[:selected_tokens], scratch,
            next_count, @top_pool_count, @config.compress_ratio)
        elsif batched_selector
          batched_selector.encode(encoder, views[:scores], views[:selected_tokens], scratch,
            first_count, max_pools, @top_pool_count, @config.compress_ratio, rows)
        elsif selector
          encoder.set_pipeline(selector)
          encoder.set_buffer(views[:scores].buffer, 0, offset: views[:scores].offset)
          encoder.set_buffer(views[:selected_tokens].buffer, 1, ML::Metal::BufferAccess::Write, offset: views[:selected_tokens].offset)
          encoder.set_value(first_count.to_u32, 2)
          encoder.set_value(max_pools.to_u32, 3)
          encoder.set_value(@top_pool_count.to_u32, 4)
          encoder.set_value(@config.compress_ratio.to_u32, 5)
          encoder.dispatch_threadgroups({rows, 1, 1}, {SCALAR_THREADS, 1, 1})
        end

        @count = next_count
        @last_position = position + (rows - 1)
      end

      private def encode_sparse_selection(encoder : ML::Metal::ComputeEncoder, views,
                                           pool_count : Int32, token_count : Int32) : Nil
        encoder.set_pipeline(pipeline("qwen4_qsa_score_pools"))
        encoder.set_buffer(views[:index_query].buffer, 0, offset: views[:index_query].offset)
        encoder.set_buffer(@cache, 1, offset: @pooled_key_offset)
        encoder.set_buffer(views[:scores].buffer, 2, ML::Metal::BufferAccess::Write, offset: views[:scores].offset)
        encoder.set_value(pool_count.to_u32, 3)
        encoder.set_value(@config.index_n_head.to_u32, 4)
        encoder.set_value(@config.index_head_dim.to_u32, 5)
        encoder.dispatch_1d(pool_count, SCALAR_THREADS)

        encoder.set_pipeline(pipeline("qwen4_qsa_rank_pools"))
        encoder.set_buffer(views[:scores].buffer, 0, offset: views[:scores].offset)
        encoder.set_buffer(views[:ranked_pools].buffer, 1, ML::Metal::BufferAccess::Write, offset: views[:ranked_pools].offset)
        encoder.set_value(pool_count.to_u32, 2)
        encoder.dispatch_1d(pool_count, SCALAR_THREADS)

        encoder.set_pipeline(pipeline("qwen4_qsa_select_pools"))
        encoder.set_buffer(views[:ranked_pools].buffer, 0, offset: views[:ranked_pools].offset)
        encoder.set_buffer(views[:selected_tokens].buffer, 1, ML::Metal::BufferAccess::Write, offset: views[:selected_tokens].offset)
        encoder.set_value(pool_count.to_u32, 2)
        encoder.set_value(@top_pool_count.to_u32, 3)
        encoder.set_value(@config.compress_ratio.to_u32, 4)
        encoder.set_value(token_count.to_u32, 5)
        encoder.dispatch_1d(1, 1)
      end

      private def encode_context(encoder : ML::Metal::ComputeEncoder, views,
                                 selected_count : Int32, sparse : Bool) : Nil
        if sparse && @config.head_dim == 256
          name = @kv_f16 ? "qwen4_qsa_sparse_context_d256_f16" : "qwen4_qsa_sparse_context_d256"
          narrow = ML::Metal::PipelineCache.get_or_compile(name, @kv_f16 ? SOURCE_F16 : SOURCE)
          if narrow.thread_execution_width == 32 && narrow.max_total_threads_per_threadgroup >= SPARSE_D256_THREADS
            bind_context_buffers(encoder, narrow, views, selected_count)
            encoder.set_value(@config.n_head_kv.to_u32, 7)
            encoder.set_value((@config.n_head // @config.n_head_kv).to_u32, 8)
            encoder.dispatch_threadgroups({1, @config.n_head, 1}, {SPARSE_D256_THREADS, 1, 1})
            return
          end
        end
        context = @kv_f16 ? ML::Metal::PipelineCache.get_or_compile("qwen4_qsa_context_f16", SOURCE_F16) : pipeline("qwen4_qsa_context")
        unless context.max_total_threads_per_threadgroup >= CONTEXT_THREADS
          raise "Qwen4 QSA requires a 512-thread context group"
        end
        bind_context_buffers(encoder, context, views, selected_count)
        encoder.set_value(sparse ? 1_u32 : 0_u32, 7)
        encoder.set_value(@config.n_head.to_u32, 8)
        encoder.set_value(@config.n_head_kv.to_u32, 9)
        encoder.set_value(@config.head_dim.to_u32, 10)
        encoder.set_value((@config.n_head // @config.n_head_kv).to_u32, 11)
        encoder.dispatch_threadgroups({1, @config.n_head, 1}, {CONTEXT_THREADS, 1, 1})
      end

      private def bind_context_buffers(encoder : ML::Metal::ComputeEncoder, context : ML::Metal::ComputePipeline, views,
                                       selected_count : Int32) : Nil
        encoder.set_pipeline(context)
        encoder.set_buffer(views[:query].buffer, 0, offset: views[:query].offset)
        encoder.set_buffer(views[:gate].buffer, 1, offset: views[:gate].offset)
        encoder.set_buffer(@cache, 2, offset: @key_offset)
        encoder.set_buffer(@cache, 3, offset: @value_offset)
        encoder.set_buffer(views[:selected_tokens].buffer, 4, offset: views[:selected_tokens].offset)
        encoder.set_buffer(views[:context].buffer, 5, ML::Metal::BufferAccess::Write, offset: views[:context].offset)
        encoder.set_value(selected_count.to_u32, 6)
      end

      private def encode_short_split_context(encoder : ML::Metal::ComputeEncoder, views,
                                             scratch : View, rows : Int32, *, sparse : Bool = false,
                                             first_slot : Int32 = @count) : Nil
        name, source = if sparse
                         @kv_f16 ? {"qwen4_qsa_sparse_split_gqa8_d256_f16", SPARSE_SPLIT_SOURCE_F16} :
                                   {"qwen4_qsa_sparse_split_gqa8_d256", SPARSE_SPLIT_SOURCE}
                       else
                         @kv_f16 ? {"qwen4_qsa_dense_split_gqa8_d256_f16", SHORT_SPLIT_SOURCE_F16} :
                                   {"qwen4_qsa_dense_split_gqa8_d256", SHORT_SPLIT_SOURCE}
                       end
        parts = sparse && rows >= FLASH_ROWS ? SPARSE_PREFILL_PARTS : SHORT_SPLIT_PARTS
        context = ML::Metal::PipelineCache.get_or_compile(name, source)
        merge = ML::Metal::PipelineCache.get_or_compile("qwen4_qsa_dense_split_merge", SHORT_SPLIT_SOURCE)
        unless {context, merge}.all? { |pipeline| pipeline.thread_execution_width == 32 &&
                                                  pipeline.max_total_threads_per_threadgroup >= FLASH_THREADS }
          raise "Unsupported Metal SIMD layout for Qwen4 split attention"
        end

        bytes = short_split_bytes(rows, parts)
        encoder.set_pipeline(context)
        encoder.set_buffer(views[:query].buffer, 0, offset: views[:query].offset)
        encoder.set_buffer(@cache, 1, offset: @key_offset)
        encoder.set_buffer(@cache, 2, offset: @value_offset)
        encoder.set_buffer(scratch.buffer, 3, ML::Metal::BufferAccess::Write, offset: scratch.offset, length: bytes)
        encoder.set_value(first_slot.to_u32, 4)
        encoder.set_value(@config.n_head_kv.to_u32, 5)
        encoder.set_value(parts.to_u32, 6)
        if sparse
          encoder.set_buffer(views[:selected_tokens].buffer, 7, offset: views[:selected_tokens].offset)
          encoder.set_value((@top_pool_count * @config.compress_ratio).to_u32, 8)
          encoder.set_value(@config.compress_ratio.to_u32, 9)
        end
        encoder.dispatch_threadgroups({rows, @config.n_head_kv, parts}, {FLASH_THREADS, 1, 1})

        encoder.set_pipeline(merge)
        encoder.set_buffer(scratch.buffer, 0, offset: scratch.offset, length: bytes)
        encoder.set_buffer(views[:gate].buffer, 1, offset: views[:gate].offset)
        encoder.set_buffer(views[:context].buffer, 2, ML::Metal::BufferAccess::Write, offset: views[:context].offset)
        encoder.set_value(@config.n_head.to_u32, 3)
        encoder.set_value(parts.to_u32, 4)
        encoder.dispatch_threadgroups({rows, @config.n_head, 1}, {FLASH_THREADS, 1, 1})
      end

      private def encode_dense_context(encoder : ML::Metal::ComputeEncoder, views, rows : Int32) : Nil
        name, source, groups = if rows < FLASH_ROWS
                                 name, source = @kv_f16 ? {"qwen4_qsa_dense_short_gqa8_d256_f16", SHORT_SOURCE_F16} : {"qwen4_qsa_dense_short_gqa8_d256", SHORT_SOURCE}
                                 {name, source, {rows, @config.n_head, 1}}
                               else
                                 name, source = @kv_f16 ? {"qwen4_qsa_dense_flash_gqa8_d256_f16", FLASH_SOURCE_F16} : {"qwen4_qsa_dense_flash_gqa8_d256", FLASH_SOURCE}
                                 {name, source, {(rows - 1) // FLASH_ROWS + 1, @config.n_head_kv, 1}}
                               end
        context = ML::Metal::PipelineCache.get_or_compile(name, source)
        unless context.thread_execution_width == 32 && context.max_total_threads_per_threadgroup >= FLASH_THREADS
          raise "Unsupported Metal SIMD layout for Qwen4 QSA flash"
        end
        encoder.set_pipeline(context)
        encoder.set_buffer(views[:query].buffer, 0, offset: views[:query].offset)
        encoder.set_buffer(views[:gate].buffer, 1, offset: views[:gate].offset)
        encoder.set_buffer(@cache, 2, offset: @key_offset)
        encoder.set_buffer(@cache, 3, offset: @value_offset)
        encoder.set_buffer(views[:context].buffer, 4, ML::Metal::BufferAccess::Write, offset: views[:context].offset)
        encoder.set_value(@count.to_u32, 5)
        encoder.set_value(rows.to_u32, 6)
        encoder.set_value(@config.n_head_kv.to_u32, 7)
        encoder.dispatch_threadgroups(groups, {FLASH_THREADS, 1, 1})
      end

      private def encode_mma_context(encoder : ML::Metal::ComputeEncoder, views, packed_kv : View,
                                     rows : Int32) : Nil
        cache_elements = (@count + rows) * @kv_width
        half_bytes = cache_elements.to_i64 * sizeof(UInt16)
        key, value = if @kv_f16
                       {View.new(@cache, @key_offset), View.new(@cache, @value_offset)}
                     else
                       encode_pack_half_kv(encoder, packed_kv, cache_elements)
                     end

        context = ML::Metal::PipelineCache.get_or_compile("qwen35_attn_flash_d256", MMA_SOURCE)
        unless context.thread_execution_width == 32 && context.max_total_threads_per_threadgroup >= MMA_THREADS
          raise "Unsupported Metal SIMD layout for Qwen4 QSA matrix attention"
        end
        encoder.set_pipeline(context)
        encoder.set_buffer(views[:query].buffer, 0, offset: views[:query].offset)
        encoder.set_buffer(views[:gate].buffer, 1, offset: views[:gate].offset)
        encoder.set_buffer(key.buffer, 2, offset: key.offset, length: half_bytes)
        encoder.set_buffer(value.buffer, 3, offset: value.offset, length: half_bytes)
        encoder.set_buffer(views[:context].buffer, 4, ML::Metal::BufferAccess::Write, offset: views[:context].offset)
        encoder.set_value(@count.to_u32, 5)
        encoder.set_value(rows.to_u32, 6)
        encoder.set_value(@config.n_head.to_u32, 7)
        encoder.set_value(@config.n_head_kv.to_u32, 8)
        encoder.set_value(@config.head_dim.to_u32, 9)
        encoder.set_value((@config.n_head // @config.n_head_kv).to_u32, 10)
        encoder.set_value(0.0625_f32, 11)
        encoder.set_threadgroup_memory(MMA_THREADGROUP_BYTES, 0)
        encoder.dispatch_threadgroups({(rows + MMA_ROWS - 1) // MMA_ROWS, @config.n_head, 1}, {MMA_THREADS, 1, 1})
      end

      private def encode_pack_half_kv(encoder : ML::Metal::ComputeEncoder, packed_kv : View, cache_elements : Int32) : {View, View}
        float_bytes = cache_elements.to_i64 * sizeof(Float32)
        half_bytes = cache_elements.to_i64 * sizeof(UInt16)
        half_key = packed_kv.offset
        half_value = packed_kv.offset + half_bytes
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_qsa_pack_half_kv", PACK_SOURCE))
        encoder.set_buffer(@cache, 0, offset: @key_offset, length: float_bytes)
        encoder.set_buffer(@cache, 1, offset: @value_offset, length: float_bytes)
        encoder.set_buffer(packed_kv.buffer, 2, ML::Metal::BufferAccess::Write, offset: half_key, length: half_bytes)
        encoder.set_buffer(packed_kv.buffer, 3, ML::Metal::BufferAccess::Write, offset: half_value, length: half_bytes)
        encoder.set_value(cache_elements.to_u32, 4)
        encoder.dispatch_1d(cache_elements, 256)
        {View.new(packed_kv.buffer, half_key), View.new(packed_kv.buffer, half_value)}
      end

      private def pipeline(name : String) : ML::Metal::ComputePipeline
        ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
      end

      private def checked_int32_product(left : Int32, right : Int32, label : String) : Int32
        product = left.to_i64 * right
        unless product.in?(1_i64..Int32::MAX)
          raise ArgumentError.new("Qwen4 Metal #{label} exceeds the dispatch bound")
        end
        product.to_i32
      end

      private def checked_bytes(left : Int32 | Int64, right : Int32 | Int64, label : String) : Int64
        elements = left.to_i64 * right.to_i64
        if elements < 0 || elements > Int64::MAX // sizeof(Float32)
          raise ArgumentError.new("#{label} size exceeds Int64")
        end
        elements * sizeof(Float32)
      end

      private def checked_add(left : Int64, right : Int64, label : String) : Int64
        if right < 0 || left > Int64::MAX - right
          raise ArgumentError.new("#{label} size exceeds Int64")
        end
        left + right
      end

      private def ensure_open! : Nil
        raise IO::Error.new("Qwen4 Metal attention is closed") if @closed
      end
    end
  end
{% end %}
