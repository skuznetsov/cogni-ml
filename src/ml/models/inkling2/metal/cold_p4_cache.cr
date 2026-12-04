require "./cold_p4_codec"
require "./cold_p4_pack"
require "./cold_p4_bitplanes"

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
    getter? gqa3 : Bool = false
    getter? bitplane_keys : Bool = false
    getter progressive_p4_affine : Inkling2P4Bitplanes::Affine? = nil
    property progressive_p4_decode_start : Int32? = nil
    property progressive_p4_calls : Int64 = 0_i64

    @cold_heads : Int32
    @kv_width : Int32
    @reconstructed_f32 = false
    @attached = false

    # Allocate an empty packed prefix pair for an offline restore. The archive
    # fills the committed packed prefix; the suffix reserve remains available
    # for appends through @limit.
    def initialize(@prefix_end : Int32, @limit : Int32, heads : Int32, @kv_width : Int32)
      unless @prefix_end > HOT_ROWS && @limit > @prefix_end && heads > 0 && @kv_width > 0
        raise ArgumentError.new("Invalid offline Cold P4 allocation shape")
      end
      @cold_rows = @prefix_end - HOT_ROWS
      cold_heads = @cold_rows.to_i64 * heads
      raise ArgumentError.new("Offline Cold P4 head count exceeds Int32") if cold_heads > Int32::MAX
      @cold_heads = cold_heads.to_i32
      @cold_bytes = cold_heads * Inkling2ColdP4Codec::ROW_BYTES
      suffix_rows = @limit.to_i64 - @cold_rows
      row_bytes = @kv_width.to_i64 * sizeof(UInt16)
      raise ArgumentError.new("Offline Cold P4 allocation exceeds Int64") if suffix_rows > Int64::MAX // row_bytes
      suffix_bytes = suffix_rows * row_bytes
      raise ArgumentError.new("Offline Cold P4 allocation exceeds Int64") if @cold_bytes > Int64::MAX - suffix_bytes
      size = @cold_bytes + suffix_bytes

      keys = ML::MetalBuffer.new(size, ML::StorageMode::Shared)
      values = begin
        ML::MetalBuffer.new(size, ML::StorageMode::Shared)
      rescue ex
        keys.release
        raise ex
      end
      @keys = keys
      @values = values
    end

    def initialize(source_keys : ML::MetalBuffer, source_values : ML::MetalBuffer,
                   @prefix_end : Int32, @limit : Int32, heads : Int32, kv_width : Int32,
                   *, gpu_packer : Inkling2ColdP4Pack? = nil)
      @cold_rows = @prefix_end - HOT_ROWS
      cold_heads = (@cold_rows.to_i64 * heads).to_i32
      @cold_heads = cold_heads
      @kv_width = kv_width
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
          if gpu_packer
            gpu_packer.pack(source, destination, cold_heads)
          else
            Inkling2ColdP4Codec.encode(source_half, destination_bytes.as(UInt32*), cold_heads)
          end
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

    def attach(gqa3 : Bool) : Nil
      @gqa3 = gqa3
      @attached = true
    end

    def attached? : Bool
      @attached
    end

    def prepare_bitplane_keys!(workspace : Slice(Float32)) : Nil
      unless !@attached && !@bitplane_keys && !@reconstructed_f32 &&
             @cold_heads == @cold_rows * Inkling2P4Bitplanes::HEADS &&
             @kv_width == Inkling2P4Bitplanes::HEADS * Inkling2ColdP4Codec::VALUES
        raise ArgumentError.new("Progressive P4 requires an uninstalled nibble cache with eight KV heads")
      end

      affine = Inkling2P4Bitplanes.calibrate(@keys, workspace)
      Inkling2P4Bitplanes.transpose(@keys, @cold_rows)
      @progressive_p4_affine = affine
      @bitplane_keys = true
    end

    # A blit of the committed prefix preserves the cold layout and all
    # selector state owned by that prefix.
    def copy_key_layout_from(cache : self) : Nil
      @bitplane_keys = cache.bitplane_keys?
      @progressive_p4_affine = cache.progressive_p4_affine
      @progressive_p4_decode_start = cache.progressive_p4_decode_start
      @progressive_p4_calls = cache.progressive_p4_calls
    end

    def committed_bytes(position : Int32 = @prefix_end) : Int64
      @cold_bytes + (position - @cold_rows).to_i64 * @kv_width * sizeof(UInt16)
    end

    def reconstructed_f32? : Bool
      @reconstructed_f32
    end

    # Replace both packed buffers only after both FP32 buffers have been
    # allocated and populated. The committed FP16 suffix remains byte-identical
    # at its new offset, while the continuation reserve keeps the same capacity.
    def reconstruct_f32! : Nil
      return if @reconstructed_f32
      raise ArgumentError.new("Cold P4 reconstruction requires nibble-ordered keys") if @bitplane_keys
      raise ArgumentError.new("Cold P4 buffers are invalid") unless @keys.valid? && @values.valid?

      packed_keys = @keys
      packed_values = @values
      packed_cold_bytes = @cold_bytes
      float_cold_bytes = @cold_heads.to_i64 * Inkling2ColdP4Codec::VALUES * sizeof(Float32)
      row_bytes = @kv_width.to_i64 * sizeof(UInt16)
      suffix_rows = @limit - @cold_rows
      size = float_cold_bytes + suffix_rows.to_i64 * row_bytes
      committed_suffix_bytes = (@prefix_end - @cold_rows).to_i64 * row_bytes
      new_keys = nil.as(ML::MetalBuffer?)
      new_values = nil.as(ML::MetalBuffer?)

      begin
        new_keys = ML::MetalBuffer.new(size, packed_keys.storage_mode)
        new_values = ML::MetalBuffer.new(size, packed_values.storage_mode)
        Inkling2ColdP4Codec.decode_f32(packed_keys.contents.as(UInt32*),
          new_keys.not_nil!.contents.as(Float32*), @cold_heads)
        Inkling2ColdP4Codec.decode_f32(packed_values.contents.as(UInt32*),
          new_values.not_nil!.contents.as(Float32*), @cold_heads)

        key_suffix = new_keys.not_nil!.contents.as(UInt8*) + float_cold_bytes
        value_suffix = new_values.not_nil!.contents.as(UInt8*) + float_cold_bytes
        key_suffix.copy_from(packed_keys.contents.as(UInt8*) + packed_cold_bytes, committed_suffix_bytes)
        value_suffix.copy_from(packed_values.contents.as(UInt8*) + packed_cold_bytes, committed_suffix_bytes)
      rescue ex
        new_keys.try(&.release)
        new_values.try(&.release)
        raise ex
      end

      @keys = new_keys.not_nil!
      @values = new_values.not_nil!
      @cold_bytes = float_cold_bytes
      @reconstructed_f32 = true
      packed_keys.release
      packed_values.release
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

    # Pack only a committed prefix, between commands. Scalar continuations
    # append to the FP16 suffix without replacing the frozen cold rows.
    def prepare_cold_p4(prefix_end : Int32, append_rows : Int32, *,
                        gpu_packer : Inkling2ColdP4Pack? = nil) : Inkling2ColdP4Cache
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
        limit.to_i32, @config.n_head_kv, @kv_width, gpu_packer: gpu_packer)
    end

    # Materialize exactly the packed representation in the original FP16
    # buffers so the ordinary attention kernel can serve as an oracle.
    def reconstruct_cold_p4(cache : Inkling2ColdP4Cache) : Nil
      validate_pending_cold_p4!(cache)
      cold_heads = (cache.cold_rows.to_i64 * @config.n_head_kv).to_i32
      Inkling2ColdP4Codec.decode(cache.keys.contents.as(UInt32*), @k_cache.not_nil!.contents.as(UInt16*), cold_heads)
      Inkling2ColdP4Codec.decode(cache.values.contents.as(UInt32*), @v_cache.not_nil!.contents.as(UInt16*), cold_heads)
    end

    def install_cold_p4(cache : Inkling2ColdP4Cache, *, gqa3 : Bool = false) : Nil
      validate_pending_cold_p4!(cache)
      if gqa3 && @config.n_head != 3 * @config.n_head_kv
        raise ArgumentError.new("Cold P4 GQA3 requires three query heads per KV head")
      end
      @k_cache.not_nil!.release
      @v_cache.not_nil!.release
      @k_cache = cache.keys
      @v_cache = cache.values
      @cache_capacity = cache.limit
      @cold_p4 = cache
      @pending_cold_p4 = nil
      cache.attach(gqa3)
    end

    # Rebuild an installed packed prefix as contiguous FP32 cold rows while
    # preserving the committed FP16 suffix and its reserved continuation.
    # The caller must invoke this between completed commands.
    def reconstruct_installed_cold_p4_f32 : Nil
      ensure_open!
      cache = @cold_p4 || raise ArgumentError.new("Cold P4 is not installed")
      unless cache.attached? && @pending_cold_p4.nil? && @last_end_position == cache.prefix_end &&
             @retired_caches.empty? && @speculation_start_position.nil? &&
             @k_cache.try(&.same?(cache.keys)) && @v_cache.try(&.same?(cache.values)) &&
             cache.keys.valid? && cache.values.valid?
        raise ArgumentError.new("Cold P4 reconstruction requires an idle attached cache at its sealed prefix")
      end

      cache.reconstruct_f32!
      @k_cache = cache.keys
      @v_cache = cache.values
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
          # A retained suffix checkpoint restores the rings separately.
          # The global rows already exist up to the current committed end.
          committed = @last_end_position
          unless committed && cache.prefix_end < end_position <= committed
            raise ArgumentError.new("Cold P4 can restore only within its committed prefix")
          end
        end
      end
      discard_pending_cold_p4 if @pending_cold_p4.try(&.prefix_end) != end_position
    end

    private def read_cold_p4_row(buffer : ML::MetalBuffer, row : Int32, *, affine : Bool = false) : Array(Float32)
      if cache = @cold_p4
        if cache.bitplane_keys? && buffer.same?(cache.keys) &&
           row // Inkling2P4Bitplanes::TILE_ROWS < cache.cold_rows // Inkling2P4Bitplanes::TILE_ROWS
          return Inkling2P4Bitplanes.decode_row(buffer, row)
        end
        if cache.reconstructed_f32?
          values = buffer.contents.as(Float32*)
          return Array(Float32).new(@kv_width) do |index|
            head = row.to_i64 * @config.n_head_kv + index // Inkling2ColdP4Codec::VALUES
            values[head * Inkling2ColdP4Codec::VALUES + index % Inkling2ColdP4Codec::VALUES]
          end
        end
      end

      values = buffer.contents.as(UInt32*)
      Array(Float32).new(@kv_width) do |index|
        head = row.to_i64 * @config.n_head_kv + index // Inkling2ColdP4Codec::VALUES
        ptr = values + head * Inkling2ColdP4Codec::ROW_WORDS
        if affine
          Inkling2ColdP4Codec.decode_channel(ptr, index % Inkling2ColdP4Codec::VALUES)
        else
          Dequant.fp16_to_f32(Inkling2ColdP4Codec.decode_f16_bits(ptr, index % Inkling2ColdP4Codec::VALUES))
        end
      end
    end
  end
end
