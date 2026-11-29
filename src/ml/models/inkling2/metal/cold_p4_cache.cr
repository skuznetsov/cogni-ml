require "./cold_p4_codec"

module ML::GGUF
  # Each side stores packed cold heads followed by contiguous FP16 rows.
  # A prepared pair owns its buffers until the attention visit adopts them.
  class Inkling2ColdP4Cache
    HOT_ROWS = 1_024_i32

    getter keys : ML::MetalBuffer
    getter values : ML::MetalBuffer
    getter prefix_end : Int32
    getter cold_rows : Int32
    getter cold_bytes : Int64
    getter limit : Int32

    @attached = false

    def initialize(source_keys : ML::MetalBuffer, source_values : ML::MetalBuffer,
                   @prefix_end : Int32, @limit : Int32, heads : Int32, kv_width : Int32)
      @cold_rows = @prefix_end - HOT_ROWS
      cold_heads = (@cold_rows.to_i64 * heads).to_i32
      @cold_bytes = cold_heads.to_i64 * Inkling2ColdP4Codec::ROW_BYTES
      row_bytes = kv_width.to_i64 * sizeof(UInt16)
      size = @cold_bytes + (@limit - @cold_rows) * row_bytes
      keys = ML::MetalBuffer.new(size)
      values = nil.as(ML::MetalBuffer?)
      begin
        values = ML::MetalBuffer.new(size)
        {source_keys, source_values}.zip({keys, values}).each do |source, destination|
          source_half = source.contents.as(UInt16*)
          destination_bytes = destination.contents.as(UInt8*)
          Inkling2ColdP4Codec.encode(source_half, destination_bytes.as(UInt32*), cold_heads)
          (destination_bytes + @cold_bytes).copy_from(source_half.as(UInt8*) + @cold_rows * row_bytes, HOT_ROWS * row_bytes)
        end
      rescue ex
        keys.release
        values.try(&.release)
        raise ex
      end
      @keys = keys
      @values = values.not_nil!
    end

    def attach : Nil
      @attached = true
    end

    def close : Nil
      return if @attached
      @keys.release
      @values.release
    end
  end

  class Inkling2ResidentAttention
    @pending_cold_p4 : Inkling2ColdP4Cache? = nil
    @cold_p4 : Inkling2ColdP4Cache? = nil

    # These experiment hooks require a completed command and exclusive engine
    # ownership. The frozen prefix remains shared across scalar continuations.
    def prepare_cold_p4(prefix_end : Int32, append_rows : Int32) : Inkling2ColdP4Cache
      ensure_open!
      unless !@sliding && @kv_storage.f16? && @prefill_mode.fast? && @config.head_dim == 128 && @config.rel_dim == 16
        raise ArgumentError.new("Cold P4 requires fast global FP16 attention with 128/16 channels")
      end
      limit = prefix_end.to_i64 + append_rows
      unless prefix_end > Inkling2ColdP4Cache::HOT_ROWS && append_rows > 0 && limit <= @max_seq &&
             @last_end_position == prefix_end && @retired_caches.empty? && @speculation_start_position.nil? &&
             @pending_cold_p4.nil? && @cold_p4.nil?
        raise ArgumentError.new("Cold P4 requires an idle committed prefix and space for its continuation")
      end
      @pending_cold_p4 = Inkling2ColdP4Cache.new(@k_cache.not_nil!, @v_cache.not_nil!, prefix_end,
        limit.to_i32, @config.n_head_kv, @kv_width)
    end

    # Materialize exactly the packed representation in the original FP16
    # buffers so the ordinary attention kernel can serve as an oracle.
    def reconstruct_cold_p4(cache : Inkling2ColdP4Cache) : Nil
      validate_pending_cold_p4!(cache)
      cold_heads = (cache.cold_rows.to_i64 * @config.n_head_kv).to_i32
      Inkling2ColdP4Codec.decode(cache.keys.contents.as(UInt32*), @k_cache.not_nil!.contents.as(UInt16*), cold_heads)
      Inkling2ColdP4Codec.decode(cache.values.contents.as(UInt32*), @v_cache.not_nil!.contents.as(UInt16*), cold_heads)
    end

    def install_cold_p4(cache : Inkling2ColdP4Cache) : Nil
      validate_pending_cold_p4!(cache)
      @k_cache.not_nil!.release
      @v_cache.not_nil!.release
      @k_cache = cache.keys
      @v_cache = cache.values
      @cache_capacity = cache.limit
      @cold_p4 = cache
      @pending_cold_p4 = nil
      cache.attach
    end

    private def validate_pending_cold_p4!(cache : Inkling2ColdP4Cache) : Nil
      ensure_open!
      unless @pending_cold_p4.try(&.same?(cache)) && @last_end_position == cache.prefix_end &&
             @retired_caches.empty? && @speculation_start_position.nil? && cache.keys.valid? && cache.values.valid?
        raise ArgumentError.new("Cold P4 pair does not belong to the current committed prefix")
      end
    end

    private def discard_pending_cold_p4 : Nil
      @pending_cold_p4.try(&.close)
      @pending_cold_p4 = nil
    end

    private def reset_cold_p4(end_position : Int32?) : Nil
      if cache = @cold_p4
        if end_position.nil?
          @k_cache.not_nil!.release
          @v_cache.not_nil!.release
          @k_cache = nil
          @v_cache = nil
          @cache_capacity = 0
          @cold_p4 = nil
        elsif end_position != cache.prefix_end
          raise ArgumentError.new("Cold P4 can restore only its sealed prefix")
        end
      end
      discard_pending_cold_p4 if @pending_cold_p4.try(&.prefix_end) != end_position
    end

    private def read_cold_p4_row(buffer : ML::MetalBuffer, row : Int32) : Array(Float32)
      values = buffer.contents.as(UInt32*)
      Array(Float32).new(@kv_width) do |index|
        head = row.to_i64 * @config.n_head_kv + index // 128
        ptr = values + head * Inkling2ColdP4Codec::ROW_WORDS
        Dequant.fp16_to_f32(Inkling2ColdP4Codec.decode_f16_bits(ptr, index % 128))
      end
    end
  end
end
