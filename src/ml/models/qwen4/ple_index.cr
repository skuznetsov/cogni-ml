require "../../formats/gguf/reader"

module ML::GGUF::Qwen4
  # Host-side row selection for the qwen4exp per-layer embedding table.
  # This API carries at most two predecessors, so it admits only 2- and 3-grams.
  class PleIndex
    MAX_NGRAM_SIZE =  3
    MAX_HEADS      = 64

    getter head_dim : Int32
    getter heads : Int32
    getter minimum_rows : Int64
    getter eos_token_id : Int32

    @ngram_size : Int32
    @heads_per_ngram : Int32
    @layer_multipliers : Array(UInt64)
    @head_offsets : Array(Int64)
    @head_vocab_sizes : Array(Int64)

    private def initialize(
      @head_dim : Int32,
      @heads : Int32,
      @minimum_rows : Int64,
      @eos_token_id : Int32,
      @ngram_size : Int32,
      @heads_per_ngram : Int32,
      @layer_multipliers : Array(UInt64),
      @head_offsets : Array(Int64),
      @head_vocab_sizes : Array(Int64),
    )
    end

    def self.from_gguf(gguf : GGUFFile) : self
      unless gguf.get_string("general.architecture") == "qwen4exp"
        raise ArgumentError.new("Expected a qwen4exp GGUF for PLE indexing")
      end

      block_count = required_positive_int(gguf, "qwen4exp.block_count")
      head_dim = positive_int32(gguf, "qwen4exp.embedding_length_per_layer_input")

      layers = unsigned_array(gguf, "qwen4exp.ple.layers")
      unless layers.size == 1
        raise ArgumentError.new("qwen4exp.ple.layers must list exactly one PLE layer")
      end
      if layers[0] >= block_count.to_u64
        raise ArgumentError.new("qwen4exp.ple.layers contains an out-of-range layer")
      end

      ngram_size = required_positive_int(gguf, "qwen4exp.ple.ngram_size")
      unless ngram_size.in?(2_i64..MAX_NGRAM_SIZE.to_i64)
        raise ArgumentError.new("qwen4exp.ple.ngram_size must be 2 or 3 for this row_ids API")
      end
      heads_per_ngram = positive_int32(gguf, "qwen4exp.ple.heads_per_ngram")
      total_heads = (ngram_size - 1) * heads_per_ngram
      if total_heads > MAX_HEADS
        raise ArgumentError.new("qwen4exp PLE head count exceeds the upstream limit of #{MAX_HEADS}")
      end

      # The upstream loader requires a nonzero convolution kernel even though
      # address selection itself does not consume the convolution parameters.
      required_positive_int(gguf, "qwen4exp.ple.conv_kernel")
      eos_token_id = nonnegative_int32(gguf, "qwen4exp.ple.eos_token_id")

      multipliers = unsigned_array(gguf, "qwen4exp.ple.layer_multipliers", ngram_size.to_i32)
      raw_offsets = unsigned_array(gguf, "qwen4exp.ple.head_offsets", total_heads.to_i32)
      raw_vocab_sizes = unsigned_array(gguf, "qwen4exp.ple.head_vocab_sizes", total_heads.to_i32)

      offsets = Array(Int64).new(total_heads.to_i32)
      vocab_sizes = Array(Int64).new(total_heads.to_i32)
      minimum_rows = 0_i64
      total_heads.to_i32.times do |head|
        offset = raw_offsets[head]
        vocab_size = raw_vocab_sizes[head]
        if offset > Int32::MAX.to_u64 || vocab_size == 0 || vocab_size > Int32::MAX.to_u64 ||
           offset + vocab_size > Int32::MAX.to_u64
          raise ArgumentError.new("qwen4exp PLE head #{head} row range does not fit the Int32 gather index")
        end
        end_row = (offset + vocab_size).to_i64
        offsets << offset.to_i64
        vocab_sizes << vocab_size.to_i64
        minimum_rows = end_row if end_row > minimum_rows
      end

      new(
        head_dim,
        total_heads.to_i32,
        minimum_rows,
        eos_token_id,
        ngram_size.to_i32,
        heads_per_ngram,
        multipliers,
        offsets,
        vocab_sizes,
      )
    end

    # Return one flat row index per PLE head, ordered by increasing ngram size.
    # Callers pass the nearest predecessor first. A missing, negative, or EOS
    # predecessor resets it and all older context to the PLE EOS token.
    def row_ids(token : Int32, prev : Int32? = nil, prev_prev : Int32? = nil) : Array(Int64)
      rows = Array(Int64).new(@heads)
      each_row_id(token, prev, prev_prev) { |row| rows << row }
      rows
    end

    def each_row_id(token : Int32, prev : Int32?, prev_prev : Int32?, &) : Nil
      if token < 0
        raise ArgumentError.new("PLE current token must be nonnegative")
      end

      reset_context = prev.nil? || prev < 0 || prev == @eos_token_id
      previous = reset_context ? @eos_token_id.to_u64 : prev.not_nil!.to_u64
      previous_previous = if reset_context
                            @eos_token_id.to_u64
                          else
                            normalized_predecessor(prev_prev)
                          end

      context = {token.to_u64, previous, previous_previous}
      (2..@ngram_size).each do |gram_size|
        mixed = context[0] &* @layer_multipliers[0]
        (1...gram_size).each do |position|
          mixed ^= context[position] &* @layer_multipliers[position]
        end

        head_base = (gram_size - 2) * @heads_per_ngram
        @heads_per_ngram.times do |group_head|
          head = head_base + group_head
          yield @head_offsets[head] + (mixed % @head_vocab_sizes[head].to_u64).to_i64
        end
      end
    end

    private def self.required_positive_int(gguf : GGUFFile, key : String) : Int64
      value = gguf.get_int(key)
      unless value && value > 0
        raise ArgumentError.new("#{key} must be a positive integer")
      end
      value
    end

    private def self.positive_int32(gguf : GGUFFile, key : String) : Int32
      value = required_positive_int(gguf, key)
      if value > Int32::MAX
        raise ArgumentError.new("#{key} must fit Int32")
      end
      value.to_i32
    end

    private def self.nonnegative_int32(gguf : GGUFFile, key : String) : Int32
      value = gguf.get_int(key)
      unless value && value >= 0 && value <= Int32::MAX
        raise ArgumentError.new("#{key} must be a nonnegative Int32")
      end
      value.to_i32
    end

    private def self.unsigned_array(gguf : GGUFFile, key : String, minimum_size : Int32 = 0) : Array(UInt64)
      values = gguf.metadata[key]?.as?(Array(ML::GGUF::Value))
      unless values
        raise ArgumentError.new("#{key} must be an integer array")
      end
      if values.size < minimum_size
        raise ArgumentError.new("#{key} has #{values.size} entries; at least #{minimum_size} are required")
      end

      result = Array(UInt64).new(values.size)
      values.each_with_index do |value, index|
        case value
        when UInt8, UInt16, UInt32, UInt64
          result << value.to_u64
        when Int8, Int16, Int32, Int64
          if value < 0
            raise ArgumentError.new("#{key}[#{index}] must be nonnegative")
          end
          result << value.to_u64
        else
          raise ArgumentError.new("#{key}[#{index}] must be an integer")
        end
      end
      result
    end

    private def normalized_predecessor(token : Int32?) : UInt64
      if token.nil? || token < 0 || token == @eos_token_id
        @eos_token_id.to_u64
      else
        token.to_u64
      end
    end
  end
end
