require "./resident"

module ML::GGUF
  class Inkling2ResidentConvolution
    # Return existing history for a sealed prefix, or allocate a staged ring
    # during restore. The boolean marks ownership by the restore transaction.
    def offline_prefix_history(position : Int32, *, restore : Bool) : {ML::MetalBuffer, Bool}
      ensure_open!
      unless @history_slots > 0 && position >= @history_slots && @speculation_start_position.nil?
        raise ArgumentError.new("Inkling 2 offline snapshots require a complete idle convolution history")
      end
      unless restore || @last_end_position == position
        raise ArgumentError.new("Inkling 2 convolution history is not sealed at the requested position")
      end

      elements = @history_slots.to_i64 * @channels
      raise ArgumentError.new("Inkling 2 offline convolution history exceeds Bytes size") if elements > Int32::MAX // sizeof(Float32)
      bytes = elements * sizeof(Float32)
      raise ArgumentError.new("Inkling 2 offline convolution history exceeds Bytes size") if bytes > Int32::MAX
      if history = @history
        if history.valid? && history.storage_mode.shared? && history.size == bytes
          return {history, false}
        end
      end
      raise ArgumentError.new("Inkling 2 sealed convolution history is unavailable") unless restore

      {ML::MetalBuffer.new(bytes, ML::StorageMode::Shared), true}
    end

    def install_offline_prefix_history(history : ML::MetalBuffer) : Nil
      ensure_open!
      unless @history_slots > 0 && history.valid? && history.storage_mode.shared? &&
             history.size == @history_slots.to_i64 * @channels * sizeof(Float32)
        raise ArgumentError.new("Inkling 2 offline convolution history has the wrong shape")
      end
      previous = @history
      @history = history
      previous.try(&.release) unless previous.try(&.same?(history))
    end
  end

  class Inkling2ResidentAttention
    def offline_prefix_convolutions : {Inkling2ResidentConvolution, Inkling2ResidentConvolution}
      {@key_convolution, @value_convolution}
    end

    def offline_prefix_cache_for_snapshot(position : Int32) : Inkling2ColdP4Cache
      validate_offline_prefix_attention!(position, restore: false)
      raise ArgumentError.new("Inkling 2 sliding visit cannot own a packed global cache") if @sliding
      cache = @cold_p4 || raise ArgumentError.new("Inkling 2 global visit has no sealed packed cache")
      committed_bytes = cache.committed_bytes
      expected_cold_bytes = (position - Inkling2ColdP4Cache::HOT_ROWS).to_i64 *
                            @config.n_head_kv * Inkling2ColdP4Codec::ROW_BYTES
      unless cache.attached? && cache.gqa3? && !cache.reconstructed_f32? && !cache.bitplane_keys? && cache.prefix_end == position &&
             cache.cold_rows == position - Inkling2ColdP4Cache::HOT_ROWS && cache.cold_bytes == expected_cold_bytes &&
             cache.limit > position && @last_end_position == position && @pending_cold_p4.nil? &&
             @k_cache.try(&.same?(cache.keys)) && @v_cache.try(&.same?(cache.values)) &&
             cache.keys.valid? && cache.values.valid? && cache.keys.storage_mode.shared? &&
             cache.values.storage_mode.shared? && committed_bytes <= cache.keys.size && committed_bytes <= cache.values.size
        raise ArgumentError.new("Inkling 2 global visit is not at its idle sealed packed prefix")
      end
      cache
    end

    def prepare_offline_prefix_cache(position : Int32, limit : Int32) : Inkling2ColdP4Cache
      validate_offline_prefix_attention!(position, restore: true)
      unless !@sliding && limit > position && limit <= @max_seq && @pending_cold_p4.nil?
        raise ArgumentError.new("Inkling 2 offline packed cache limit must include a continuation row")
      end
      Inkling2ColdP4Cache.new(position, limit, @config.n_head_kv, @kv_width)
    end

    def install_offline_prefix_cache(cache : Inkling2ColdP4Cache, position : Int32, limit : Int32) : Nil
      validate_offline_prefix_attention!(position, restore: true)
      unless cache.prefix_end == position && cache.limit == limit && !cache.attached? &&
             cache.keys.valid? && cache.values.valid? && cache.keys.storage_mode.shared? &&
             cache.values.storage_mode.shared? && @pending_cold_p4.nil?
        raise ArgumentError.new("Inkling 2 offline packed cache staging does not match its restore target")
      end
      install_prepared_cold_global_kv(limit, {cache.keys, cache.values})
      @cold_p4 = cache
      cache.attach(true)
    end

    def grow_offline_prefix_cache(position : Int32, limit : Int32) : Nil
      validate_offline_prefix_attention!(position, restore: false)
      cache = @cold_p4 || raise ArgumentError.new("Inkling 2 global visit has no retained packed cache")
      unless !@sliding && cache.attached? && cache.gqa3? && !cache.reconstructed_f32? &&
             cache.prefix_end <= position <= cache.limit && cache.limit < limit &&
             @k_cache.try(&.same?(cache.keys)) && @v_cache.try(&.same?(cache.values)) &&
             cache.keys.valid? && cache.values.valid?
        raise ArgumentError.new("Inkling 2 global visit has no growable retained packed cache")
      end

      committed = cache.committed_bytes(position)
      unless committed.in?(1_i64..Math.min(cache.keys.size, cache.values.size)) && committed <= Int32::MAX
        raise ArgumentError.new("Inkling 2 packed cache growth exceeds the Metal blit size limit")
      end
      replacement = prepare_offline_prefix_cache(cache.prefix_end, limit)
      bytes = committed.to_i32
      ML::Metal::Dispatch.execute_blit do |encoder|
        encoder.copy_buffer(cache.keys, 0, replacement.keys, 0, bytes)
        encoder.copy_buffer(cache.values, 0, replacement.values, 0, bytes)
      end
      replacement.copy_key_layout_from(cache)
      install_offline_prefix_cache(replacement, cache.prefix_end, limit)
    ensure
      replacement.try(&.close)
    end

    # Sliding rings are mutable snapshot state. Reuse a correctly sized ring
    # when possible; otherwise return a fresh pair owned by the restore stage.
    def offline_prefix_sliding_pair(position : Int32, *, restore : Bool) : { {ML::MetalBuffer, ML::MetalBuffer}, Bool }
      validate_offline_prefix_attention!(position, restore: restore)
      unless @sliding && position >= @physical_cache_capacity && @cold_p4.nil?
        raise ArgumentError.new("Inkling 2 sliding ring is not fully initialized at the requested position")
      end
      expected = checked_bytes(@physical_cache_capacity, @kv_width, "offline sliding cache")
      keys = @k_cache
      values = @v_cache
      if keys && values && @cache_capacity == @physical_cache_capacity &&
         keys.valid? && values.valid? && keys.storage_mode.shared? && values.storage_mode.shared? &&
         keys.size == expected && values.size == expected
        return { {keys, values}, false }
      end
      raise ArgumentError.new("Inkling 2 sealed sliding ring is unavailable") unless restore

      {allocate_empty_cache_pair(@physical_cache_capacity), true}
    end

    def install_offline_prefix_sliding_pair(pair : {ML::MetalBuffer, ML::MetalBuffer}) : Nil
      unless @sliding && pair[0].valid? && pair[1].valid? && pair[0].storage_mode.shared? &&
             pair[1].storage_mode.shared? &&
             pair[0].size == checked_bytes(@physical_cache_capacity, @kv_width, "offline sliding cache") &&
             pair[1].size == checked_bytes(@physical_cache_capacity, @kv_width, "offline sliding cache")
        raise ArgumentError.new("Inkling 2 staged sliding ring has the wrong shape")
      end
      install_prepared_cold_global_kv(@physical_cache_capacity, pair)
    end

    private def validate_offline_prefix_attention!(position : Int32, *, restore : Bool) : Nil
      ensure_open!
      unless position > Inkling2ColdP4Cache::HOT_ROWS && position <= @max_seq &&
             @kv_storage.f16? && @prefill_mode.fast? && @rollback_rows == 0 &&
             @config.head_dim == 128 && @config.rel_dim == 16 &&
             @config.n_head == 3 * @config.n_head_kv && @retired_caches.empty? &&
             @speculation_start_position.nil?
        raise ArgumentError.new("Inkling 2 offline packed prefix requires idle fast GQA3 FP16 attention")
      end
      unless restore || @last_end_position == position
        raise ArgumentError.new("Inkling 2 attention cache is not sealed at the requested position")
      end
    end
  end

  class Inkling2Resident
    private OFFLINE_PREFIX_PART_COUNT = 288_i32

    def offline_prefix_tile : Int32
      @prefill_rows
    end

    # Both portions of the sealed global cache stay at fixed offsets. Only
    # sliding KV and convolution histories must be restored after appends.
    def retain_offline_prefix(position : Int32, logits : Array(Float32)) : Nil
      validate_offline_prefix_profile!(position)
      buffers = [] of ML::MetalBuffer
      @visits.each(&.append_prefix_buffers(buffers))
      @retained_offline_prefix = copy_prefix_snapshot(position, logits, buffers)
    end

    def restore_retained_offline_prefix : Array(Float32)
      snapshot = @retained_offline_prefix.not_nil!
      restore_offline_image(snapshot)
      snapshot.logits.not_nil!.dup
    end

    def checkpoint_offline_suffix(position : Int32) : Nil
      return if @offline_suffix.try(&.position) == position
      clear_offline_suffix
      @offline_suffix = copy_prefix_snapshot(position, nil, @retained_offline_prefix.not_nil!.buffers)
    end

    def restore_offline_suffix(through : Int32) : Int32?
      return unless snapshot = @offline_suffix
      if snapshot.position <= through
        restore_offline_image(snapshot)
        snapshot.position
      else
        # A divergent write can overwrite the global KV backing this image.
        clear_offline_suffix
        nil
      end
    end

    def grow_offline_prefix(position : Int32, limit : Int32) : Nil
      validate_offline_prefix_profile!(position)
      # The saved images refer only to the sliding rings and convolution state.
      # Replacing one global visit at a time bounds peak allocation. A failed
      # request resets all visits before the engine can use them again.
      @visits.each do |visit|
        attention = visit.attention
        attention.grow_offline_prefix_cache(position, limit) unless attention.sliding
      end
    end

    private def restore_offline_image(snapshot : PrefixSnapshot) : Nil
      snapshot.copy(restore: true)
      @visits.each(&.reset(snapshot.position))
    end

    # Save exposes the live committed state. Restore writes into staged packed
    # pairs and any missing mutable rings, then installs them after the block
    # has validated and filled every component.
    def with_offline_prefix_buffers(position : Int32, *, restore_limit : Int32? = nil, progressive_p4 : Bool = false,
                                    &block : Array({String, Bytes}) -> T) : T forall T
      validate_offline_prefix_profile!(position)
      empty_caches = [] of {Inkling2ResidentAttention, Inkling2ColdP4Cache}
      empty_pairs = [] of {Inkling2ResidentAttention, {ML::MetalBuffer, ML::MetalBuffer}}
      empty_histories = [] of {Inkling2ResidentConvolution, ML::MetalBuffer}
      empty_buffers = [] of ML::MetalBuffer
      unless limit = restore_limit
        parts = offline_prefix_component_views(position, nil, false, empty_caches, empty_pairs,
          empty_histories, empty_buffers)
        return yield parts
      end

      unless limit > position && limit <= @max_seq
        raise ArgumentError.new("Inkling 2 offline restore limit must be an absolute position after the prefix")
      end

      staged_caches = [] of {Inkling2ResidentAttention, Inkling2ColdP4Cache}
      staged_pairs = [] of {Inkling2ResidentAttention, {ML::MetalBuffer, ML::MetalBuffer}}
      staged_histories = [] of {Inkling2ResidentConvolution, ML::MetalBuffer}
      staged_buffers = [] of ML::MetalBuffer
      begin
        parts = offline_prefix_component_views(position, limit, true, staged_caches, staged_pairs,
          staged_histories, staged_buffers)
        result = yield parts

        if progressive_p4 && (workspace = Inkling2P4Bitplanes.calibration_workspace(position - Inkling2ColdP4Cache::HOT_ROWS))
          staged_caches.each { |_, cache| cache.prepare_bitplane_keys!(workspace) }
        end
        staged_caches.each do |attention, cache|
          attention.install_offline_prefix_cache(cache, position, limit)
        end
        staged_pairs.each do |attention, pair|
          attention.install_offline_prefix_sliding_pair(pair)
          staged_buffers.delete(pair[0])
          staged_buffers.delete(pair[1])
        end
        staged_histories.each do |convolution, history|
          convolution.install_offline_prefix_history(history)
          staged_buffers.delete(history)
        end
        @visits.each(&.reset(position))
        result
      ensure
        staged_caches.each { |_, cache| cache.close }
        staged_buffers.each(&.release)
      end
    end

    private def validate_offline_prefix_profile!(position : Int32) : Nil
      unless @fast_prefill && @passes == 3 && !@depth_speculation && @loopcd.nil? && @dspark.nil? &&
             @reference_epilogue_visits.empty? && @visits.size == 48 &&
             position > Inkling2ColdP4Cache::HOT_ROWS && position <= @max_seq
        raise ArgumentError.new("Inkling 2 offline snapshots require the idle three-pass fast Metal profile")
      end
      globals = 0_i32
      sliding = 0_i32
      @visits.each do |visit|
        attention = visit.attention
        if attention.sliding
          sliding += 1
        else
          globals += 1
        end
        unless attention.rollback_rows == 0 && visit.post_conv.rollback_rows == 0 &&
               visit.ffn_conv.rollback_rows == 0
          raise ArgumentError.new("Inkling 2 offline snapshots do not include rollback rows")
        end
      end
      unless globals == 8 && sliding == 40
        raise ArgumentError.new("Inkling 2 offline snapshots require eight global and forty sliding visits")
      end
    end

    private def offline_prefix_component_views(
      position : Int32,
      limit : Int32?,
      restore : Bool,
      staged_caches : Array({Inkling2ResidentAttention, Inkling2ColdP4Cache}),
      staged_pairs : Array({Inkling2ResidentAttention, {ML::MetalBuffer, ML::MetalBuffer}}),
      staged_histories : Array({Inkling2ResidentConvolution, ML::MetalBuffer}),
      staged_buffers : Array(ML::MetalBuffer),
    ) : Array({String, Bytes})
      parts = [] of {String, Bytes}
      @visits.each_with_index do |visit, index|
        attention = visit.attention
        next if attention.sliding

        cache = if restore
                  prepared = attention.prepare_offline_prefix_cache(position, limit.not_nil!)
                  staged_caches << {attention, prepared}
                  prepared
                else
                  attention.offline_prefix_cache_for_snapshot(position)
                end
        committed = cache.committed_bytes
        parts << {"visit_#{index}.packed_k", offline_prefix_byte_view(cache.keys, committed)}
        parts << {"visit_#{index}.packed_v", offline_prefix_byte_view(cache.values, committed)}
      end

      @visits.each_with_index do |visit, index|
        attention = visit.attention
        if attention.sliding
          pair, staged = attention.offline_prefix_sliding_pair(position, restore: restore)
          if staged
            staged_pairs << {attention, pair}
            staged_buffers << pair[0] << pair[1]
          end
          parts << {"visit_#{index}.sliding_k", offline_prefix_byte_view(pair[0])}
          parts << {"visit_#{index}.sliding_v", offline_prefix_byte_view(pair[1])}
        end

        key_convolution, value_convolution = attention.offline_prefix_convolutions
        append_offline_prefix_history(parts, index, "k_conv", key_convolution, position, restore,
          staged_histories, staged_buffers)
        append_offline_prefix_history(parts, index, "v_conv", value_convolution, position, restore,
          staged_histories, staged_buffers)
        append_offline_prefix_history(parts, index, "post_conv", visit.post_conv, position, restore,
          staged_histories, staged_buffers)
        append_offline_prefix_history(parts, index, "ffn_conv", visit.ffn_conv, position, restore,
          staged_histories, staged_buffers)
      end
      raise ArgumentError.new("Inkling 2 offline snapshot component count mismatch") unless parts.size == OFFLINE_PREFIX_PART_COUNT
      parts
    end

    private def append_offline_prefix_history(
      parts : Array({String, Bytes}),
      index : Int32,
      name : String,
      convolution : Inkling2ResidentConvolution,
      position : Int32,
      restore : Bool,
      staged_histories : Array({Inkling2ResidentConvolution, ML::MetalBuffer}),
      staged_buffers : Array(ML::MetalBuffer),
    ) : Nil
      history, staged = convolution.offline_prefix_history(position, restore: restore)
      if staged
        staged_histories << {convolution, history}
        staged_buffers << history
      end
      parts << {"visit_#{index}.#{name}", offline_prefix_byte_view(history)}
    end

    private def offline_prefix_byte_view(buffer : ML::MetalBuffer, size : Int64 = buffer.size) : Bytes
      unless buffer.valid? && buffer.storage_mode.shared? && size.in?(1_i64..buffer.size) && size <= Int32::MAX
        raise ArgumentError.new("Inkling 2 offline snapshot requires a valid shared Metal buffer view")
      end
      buffer.sync
      Bytes.new(buffer.contents.as(UInt8*), size.to_i32)
    end
  end
end
