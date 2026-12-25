require "../../formats/gguf/reader"

module ML::Dory2
  enum CacheMode
    PerLoop
    LastLoop

    def self.parse(value : String) : self
      case value
      when "per_loop"  then PerLoop
      when "last_loop" then LastLoop
      else                  raise ArgumentError.new("Unsupported Dory 2.0 cache mode #{value.inspect}")
      end
    end
  end

  enum LayerKind
    Gdp
    Attention
    Mlp

    def self.from_pattern(value : Char) : self
      case value
      when 'M' then Gdp
      when '*' then Attention
      when '-' then Mlp
      else          raise ArgumentError.new("Invalid Dory 2.0 layer kind #{value.inspect}")
      end
    end
  end

  enum Section
    Input
    Recurrent
    Output
  end

  # All indices are zero-based. Weight indices are physical and may repeat.
  # State slots never repeat. Attention slots repeat only in LastLoop mode.
  struct Layer
    getter logical : Int32
    getter physical : Int32
    getter kind : LayerKind
    getter section : Section
    getter loop_index : Int32?
    getter condition_index : Int32?
    getter kv_slot : Int32?
    getter state_slot : Int32?

    def initialize(@logical, @physical, @kind, @section, @loop_index, @condition_index, @kv_slot, @state_slot)
    end
  end

  class Layout
    getter layers : Array(Layer)
    getter kv_slots : Int32
    getter state_slots : Int32
    getter loops : Int32
    getter cache_mode : CacheMode

    def initialize(config : Config, @loops : Int32, @cache_mode : CacheMode)
      unless 1 <= @loops <= config.max_loops
        raise ArgumentError.new("Dory 2.0 loops must be in 1..#{config.max_loops}, got #{@loops}")
      end
      @layers = [] of Layer
      @kv_slots = 0
      @state_slots = 0
      recurrent_kv = {} of Int32 => Int32

      append = ->(physical : Int32, section : Section, loop_index : Int32?, condition_index : Int32?) do
        kind = LayerKind.from_pattern(config.pattern[physical])
        kv_slot = nil.as(Int32?)
        state_slot = nil.as(Int32?)
        if kind.attention?
          if section.recurrent? && @cache_mode.last_loop?
            kv_slot = recurrent_kv[physical]? || begin
              slot = @kv_slots
              @kv_slots += 1
              recurrent_kv[physical] = slot
              slot
            end
          else
            kv_slot = @kv_slots
            @kv_slots += 1
          end
        elsif kind.gdp?
          state_slot = @state_slots
          @state_slots += 1
        end
        @layers << Layer.new(@layers.size, physical, kind, section, loop_index, condition_index, kv_slot, state_slot)
      end

      config.input_layers.times { |p| append.call(p, Section::Input, nil, nil) }
      @loops.times do |iteration|
        config.recurrent_layers.times do |i|
          append.call(config.input_layers + i, Section::Recurrent, iteration, iteration)
        end
      end
      config.output_layers.times do |i|
        append.call(config.input_layers + config.recurrent_layers + i, Section::Output, nil, @loops - 1)
      end
    end
  end

  # Dimensions are read from GGUF metadata and checked before allocating plans.
  class Config
    CONTEXT_4B = 262_144

    getter input_layers : Int32
    getter recurrent_layers : Int32
    getter output_layers : Int32
    getter default_loops : Int32
    getter max_loops : Int32
    getter pattern : String
    getter cache_mode : CacheMode
    getter condition_size : Int32
    getter adapter_rank : Int32
    getter input_mixing : Bool
    getter hidden_size : Int32
    getter vocab_size : Int32
    getter context_size : Int32
    getter ffn_size : Int32
    getter head_count : Int32
    getter kv_head_count : Int32
    getter head_dim : Int32
    getter rms_epsilon : Float32
    getter conv_kernel : Int32
    getter key_dim : Int32
    getter key_heads : Int32
    getter value_heads : Int32
    getter value_dim : Int32
    getter householder_count : Int32

    def initialize(metadata : Hash(String, GGUF::Value))
      unless metadata["general.architecture"]?.as?(String) == "dory2"
        raise ArgumentError.new("Expected general.architecture dory2")
      end
      integer = ->(key : String) do
        value = metadata["dory2.#{key}"]?.as?(UInt32)
        raise ArgumentError.new("Missing or non-u32 dory2.#{key}") unless value
        raise ArgumentError.new("Out-of-range dory2.#{key}: #{value}") unless 0 < value <= 1_048_576
        value.to_i32
      end
      @input_layers = integer.call("input_layer_count")
      @recurrent_layers = integer.call("recurrent_layer_count")
      @output_layers = integer.call("output_layer_count")
      physical_count = integer.call("block_count")
      @default_loops = integer.call("num_loops")
      @max_loops = integer.call("loop_conditioning.max_loops")
      @condition_size = integer.call("loop_conditioning.hidden_size")
      @adapter_rank = integer.call("loop_adapter_rank")
      mixing = metadata["dory2.loop_input_mixing"]?.as?(Bool)
      raise ArgumentError.new("Missing or non-bool dory2.loop_input_mixing") if mixing.nil?
      @input_mixing = mixing
      @pattern = metadata["dory2.layer_pattern"]?.as?(String) || raise ArgumentError.new("Missing dory2.layer_pattern")
      mode = metadata["dory2.recurrent_kv_cache_mode"]?.as?(String) || raise ArgumentError.new("Missing dory2.recurrent_kv_cache_mode")
      @cache_mode = CacheMode.parse(mode)
      @hidden_size = integer.call("embedding_length")
      tokens = metadata["tokenizer.ggml.tokens"]?.as?(Array(GGUF::Value))
      unless tokens && 0 < tokens.size <= 1_048_576 && tokens.all? { |token| token.is_a?(String) }
        raise ArgumentError.new("Invalid tokenizer.ggml.tokens")
      end
      @vocab_size = tokens.size
      @context_size = integer.call("context_length")
      @ffn_size = integer.call("feed_forward_length")
      @head_count = integer.call("attention.head_count")
      @kv_head_count = integer.call("attention.head_count_kv")
      @head_dim = integer.call("attention.key_length")
      value_head_dim = integer.call("attention.value_length")
      epsilon = metadata["dory2.attention.layer_norm_rms_epsilon"]?.as?(Float32)
      unless epsilon && epsilon.finite? && epsilon > 0
        raise ArgumentError.new("Invalid dory2 attention RMS epsilon")
      end
      @rms_epsilon = epsilon
      @conv_kernel = integer.call("ssm.conv_kernel")
      @key_dim = integer.call("ssm.state_size")
      @key_heads = integer.call("ssm.group_count")
      @value_heads = integer.call("ssm.time_step_rank")
      inner = integer.call("ssm.inner_size")
      @householder_count = integer.call("ssm.householder_count")

      unless physical_count <= 4096 && @input_layers + @recurrent_layers + @output_layers == physical_count &&
             @pattern.bytesize == physical_count && @pattern.each_char.all? { |c| c == 'M' || c == '*' || c == '-' }
        raise ArgumentError.new("Invalid Dory 2.0 layer counts or pattern")
      end
      unless @default_loops <= @max_loops && @max_loops <= 4 &&
             @condition_size.even? && @condition_size <= @hidden_size && @adapter_rank <= @hidden_size
        raise ArgumentError.new("Invalid Dory 2.0 loop conditioning dimensions")
      end
      unless @head_count % @kv_head_count == 0 && @head_dim == value_head_dim &&
             @head_count.to_i64 * @head_dim == @hidden_size &&
             @value_heads % @key_heads == 0 && inner % @value_heads == 0 &&
             @conv_kernel >= 2 && @householder_count <= 16
        raise ArgumentError.new("Invalid Dory 2.0 attention dimensions")
      end
      @value_dim = inner // @value_heads
    end

    def value_size : Int64
      @value_heads.to_i64 * @value_dim
    end

    def key_size : Int64
      @key_heads.to_i64 * @key_dim
    end

    def conv_size : Int64
      @householder_count.to_i64 * value_size + (@householder_count + 1).to_i64 * key_size
    end

    def layout(loops : Int32) : Layout
      layout(loops, @cache_mode)
    end

    def layout(loops : Int32, cache_mode : CacheMode) : Layout
      Layout.new(self, loops, cache_mode)
    end

    # The native kernels target the published 4B checkpoint. Reject other
    # profiles before binding any fixed-size kernel or buffer.
    def validate_4b! : Nil
      expected_pattern = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"
      unless @input_layers == 14 && @recurrent_layers == 24 && @output_layers == 14 &&
             @default_loops == 4 && @max_loops == 4 && @pattern == expected_pattern &&
             @cache_mode.per_loop? && @condition_size == 256 && @adapter_rank == 256 && @input_mixing &&
             @hidden_size == 3072 && @vocab_size == 131072 && @context_size == CONTEXT_4B &&
             @ffn_size == 12288 && @head_count == 24 && @kv_head_count == 8 && @head_dim == 128 &&
             @rms_epsilon == 1e-5_f32 && @conv_kernel == 4 && @key_dim == 64 &&
             @key_heads == 8 && @value_heads == 96 && @value_dim == 32 && @householder_count == 3
        raise ArgumentError.new("Unsupported Dory 2.0 profile, expected the published 4B architecture")
      end
    end
  end
end
