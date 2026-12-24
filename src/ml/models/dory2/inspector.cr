require "./layout"

module ML::Dory2
  struct TensorSpec
    getter dims : Array(Int64)
    getter type : GGUF::TensorType

    def initialize(@dims : Array(Int64), @type : GGUF::TensorType)
    end
  end

  # Bound the existing GGUF reader's allocations before it parses untrusted
  # counts. A fixed-size window may read ahead into the tensor data.
  private class HeaderGuard
    MAX_HEADER = 256_i64 * 1024 * 1024
    MAX_STRING = 16_u64 * 1024 * 1024
    MAX_ARRAY  = 2_000_000_u64

    # Keep file position in memory. Tokenizer vocabularies contain hundreds of
    # thousands of strings, so seeking for each skipped string is expensive.
    private class Cursor
      getter pos = 0_i64
      @limit : Int64

      def initialize(@io : File)
        @limit = Math.min(@io.size.to_i64, MAX_HEADER)
        @buffer = Bytes.new(64 * 1024)
        @buffer_start = 0_i64
        @buffer_length = 0_i32
      end

      def skip(length : UInt64) : Nil
        if length > (@limit - @pos).to_u64
          raise ArgumentError.new("Invalid or oversized GGUF header")
        end
        @pos += length.to_i64
      end

      def read_u32 : UInt32
        IO::ByteFormat::LittleEndian.decode(UInt32, take(4))
      end

      def read_u64 : UInt64
        IO::ByteFormat::LittleEndian.decode(UInt64, take(8))
      end

      def read_name(length : Int32) : String
        String.new(take(length))
      end

      private def take(length : Int32) : Bytes
        raise IO::EOFError.new if length > @limit - @pos
        offset = @pos - @buffer_start
        if offset < 0 || offset + length > @buffer_length
          @io.seek(@pos)
          @buffer_start = @pos
          @buffer_length = Math.min(@buffer.size.to_i64, @limit - @pos).to_i32
          @io.read_fully(@buffer[0, @buffer_length])
          offset = 0_i64
        end
        @pos += length
        @buffer[offset.to_i32, length]
      end
    end

    def self.check(path : String) : Nil
      File.open(path, "rb") do |io|
        cursor = Cursor.new(io)
        read_u32 = -> { cursor.read_u32 }
        read_u64 = -> { cursor.read_u64 }
        skip = ->(length : UInt64) { cursor.skip(length) }
        read_string = ->(name : Bool) do
          length = read_u64.call
          max = name ? 4096_u64 : MAX_STRING
          raise ArgumentError.new("Oversized GGUF string") if length > max
          if name
            raise ArgumentError.new("Empty GGUF name") if length == 0
            value = cursor.read_name(length.to_i32)
            raise ArgumentError.new("Invalid GGUF name") unless value.valid_encoding?
            value
          else
            skip.call(length)
            ""
          end
        end
        widths = {0_u32 => 1_u64, 1_u32 => 1_u64, 2_u32 => 2_u64, 3_u32 => 2_u64,
                  4_u32 => 4_u64, 5_u32 => 4_u64, 6_u32 => 4_u64, 7_u32 => 1_u64,
                  10_u32 => 8_u64, 11_u32 => 8_u64, 12_u32 => 8_u64}
        skip_value = ->(type : UInt32) do
          if width = widths[type]?
            skip.call(width)
          elsif type == 8
            read_string.call(false)
          else
            raise ArgumentError.new("Invalid GGUF value type #{type}")
          end
          nil
        end
        raise ArgumentError.new("Not a GGUF file") unless read_u32.call == 0x46554747_u32
        version = read_u32.call
        raise ArgumentError.new("Unsupported Dory GGUF version #{version}") unless version == 3
        tensor_count = read_u64.call
        metadata_count = read_u64.call
        unless 0 < tensor_count <= 8192 && 0 < metadata_count <= 4096
          raise ArgumentError.new("Invalid GGUF header counts")
        end
        keys = Set(String).new
        metadata_count.times do
          key = read_string.call(true)
          raise ArgumentError.new("Duplicate GGUF metadata #{key}") unless keys.add?(key)
          type = read_u32.call
          if key == "general.alignment"
            raise ArgumentError.new("Invalid GGUF alignment type") unless type == 4
            alignment = read_u32.call
            unless 1 <= alignment <= 1_048_576 && (alignment & (alignment - 1)) == 0
              raise ArgumentError.new("Invalid GGUF alignment")
            end
          elsif type == 9
            element_type = read_u32.call
            count = read_u64.call
            raise ArgumentError.new("Oversized GGUF array") if count > MAX_ARRAY
            unless element_type == 8 || widths.has_key?(element_type)
              raise ArgumentError.new("Invalid GGUF array element type #{element_type}")
            end
            if width = widths[element_type]?
              skip.call(count * width)
            else
              count.times { skip_value.call(element_type) }
            end
          else
            skip_value.call(type)
          end
          raise ArgumentError.new("Oversized GGUF header") if cursor.pos > MAX_HEADER
        end
        names = Set(String).new
        tensor_count.times do
          name = read_string.call(true)
          raise ArgumentError.new("Duplicate GGUF tensor #{name}") unless names.add?(name)
          rank = read_u32.call
          raise ArgumentError.new("Invalid tensor rank for #{name}") unless 1 <= rank <= 4
          elements = 1_u64
          rank.times do
            dim = read_u64.call
            if dim == 0 || dim > 1_048_576 || elements > UInt64::MAX // dim
              raise ArgumentError.new("Invalid tensor dimensions for #{name}")
            end
            elements *= dim
          end
          type = read_u32.call
          raise ArgumentError.new("Unsupported Dory tensor type #{type} for #{name}") unless type == 0 || type == 30
          offset = read_u64.call
          raise ArgumentError.new("Invalid tensor offset for #{name}") if offset > Int64::MAX.to_u64
          raise ArgumentError.new("Oversized GGUF header") if cursor.pos > MAX_HEADER
        end
      end
    rescue ex : IO::EOFError
      raise ArgumentError.new("Truncated GGUF header")
    end
  end

  # Shapes use GGUF order, with the contiguous dimension first.
  class Inspector
    getter gguf : GGUF::GGUFFile
    getter config : Config
    getter tensors : Hash(String, GGUF::TensorInfo)

    def initialize(path : String, *, mmap_tensors : Bool = false)
      HeaderGuard.check(path)
      @gguf = GGUF::GGUFFile.new(path, mmap_tensors: mmap_tensors)
      @config = self.class.config_for(@gguf)
      @tensors = {} of String => GGUF::TensorInfo
      begin
        expected = self.class.expected_tensors(@config)
        ranges = [] of {Int64, Int64, String}
        @gguf.tensors.each do |info|
          if @tensors.has_key?(info.name)
            raise ArgumentError.new("Duplicate GGUF tensor #{info.name}")
          end
          spec = expected[info.name]? || raise ArgumentError.new("Unexpected Dory tensor #{info.name}")
          unless info.dims == spec.dims
            raise ArgumentError.new("Wrong shape for #{info.name}: #{info.dims}, expected #{spec.dims}")
          end
          unless info.type == spec.type
            raise ArgumentError.new("Wrong dtype for #{info.name}: #{info.type.name}, expected #{spec.type.name}")
          end
          alignment = @gguf.metadata["general.alignment"]?.as?(UInt32) || GGUF::ALIGNMENT.to_u32
          offset = info.offset.to_i64
          raise ArgumentError.new("Unaligned tensor #{info.name}") unless offset % alignment == 0
          @gguf.validate_tensor_storage!(info)
          start = @gguf.data_offset + offset
          ranges << {start, start + info.data_bytes, info.name}
          @tensors[info.name] = info
        end
        if @tensors.size != expected.size
          missing = expected.keys.find { |name| !@tensors.has_key?(name) }
          raise ArgumentError.new("Missing Dory tensor #{missing}")
        end
        ranges.sort_by!(&.[0])
        ranges.each_cons(2) do |pair|
          if pair[0][1] > pair[1][0]
            raise ArgumentError.new("Overlapping tensors #{pair[0][2]} and #{pair[1][2]}")
          end
        end
      rescue ex
        @gguf.close
        raise ex
      end
    end

    def self.config_for(gguf : GGUF::GGUFFile) : Config
      Config.new(gguf.metadata)
    rescue ex
      gguf.close
      raise ex
    end

    def close : Nil
      @gguf.close
    end

    def tensor(name : String) : GGUF::TensorInfo
      @tensors[name]
    end

    def self.expected_tensors(c : Config) : Hash(String, TensorSpec)
      specs = {} of String => TensorSpec
      vector = ->(name : String, size : Int64) do
        specs[name] = TensorSpec.new([size], GGUF::TensorType::F32)
        nil
      end
      matrix = ->(name : String, input : Int64, output : Int64) do
        specs[name] = TensorSpec.new([input, output], GGUF::TensorType::BF16)
        nil
      end
      linear = ->(name : String, input : Int64, output : Int64) do
        matrix.call("#{name}.weight", input, output)
        vector.call("#{name}.bias", output)
      end
      h = c.hidden_size.to_i64
      cond = c.condition_size.to_i64
      rank = c.adapter_rank.to_i64
      q = c.head_count.to_i64 * c.head_dim
      kv = c.kv_head_count.to_i64 * c.head_dim
      m = c.householder_count.to_i64
      kd = c.key_size
      vd = c.value_size
      hv = c.value_heads.to_i64

      matrix.call("token_embd.weight", h, c.vocab_size.to_i64)
      matrix.call("output.weight", h, c.vocab_size.to_i64)
      vector.call("output_norm.weight", h)
      linear.call("loop_cond_up", cond * 2, cond)
      linear.call("loop_cond_down", cond, cond)
      linear.call("loop_entry_gamma", cond, h)
      linear.call("loop_entry_beta", cond, h)
      linear.call("loop_exit_gate", cond, h)
      linear.call("loop_input_mix", cond, h) if c.input_mixing
      linear.call("state_update", h, h)
      vector.call("loop_entry_norm.weight", h)
      vector.call("state_alpha.weight", h)

      c.pattern.each_char_with_index do |kind, p|
        prefix = "blk.#{p}"
        vector.call("#{prefix}.attn_norm.weight", h)
        if p >= c.input_layers
          ["loop_gamma", "loop_beta", "loop_gate"].each do |name|
            linear.call("#{prefix}.#{name}", cond, h)
          end
          linear.call("#{prefix}.loop_adapter_gate", cond, rank)
          matrix.call("#{prefix}.loop_adapter_up.weight", rank, h)
          matrix.call("#{prefix}.loop_adapter_down.weight", h, rank)
        end
        case kind
        when '-'
          matrix.call("#{prefix}.ffn_up.weight", h, c.ffn_size.to_i64)
          matrix.call("#{prefix}.ffn_down.weight", c.ffn_size.to_i64, h)
        when '*'
          matrix.call("#{prefix}.attn_q.weight", h, q)
          matrix.call("#{prefix}.attn_k.weight", h, kv)
          matrix.call("#{prefix}.attn_v.weight", h, kv)
          matrix.call("#{prefix}.attn_output.weight", q, h)
        when 'M'
          matrix.call("#{prefix}.attn_q.weight", h, kd)
          matrix.call("#{prefix}.attn_k.weight", h, m * kd)
          matrix.call("#{prefix}.attn_v.weight", h, m * vd)
          matrix.call("#{prefix}.attn_gate.weight", h, vd)
          matrix.call("#{prefix}.ssm_alpha.weight", h, hv)
          matrix.call("#{prefix}.ssm_beta.weight", h, m * hv)
          vector.call("#{prefix}.ssm_a", hv)
          vector.call("#{prefix}.ssm_dt.bias", hv)
          specs["#{prefix}.ssm_conv1d.weight"] = TensorSpec.new(
            [c.conv_kernel.to_i64, c.conv_size], GGUF::TensorType::F32
          )
          vector.call("#{prefix}.ssm_norm.weight", vd)
          matrix.call("#{prefix}.ssm_out.weight", vd, h)
        end
      end
      specs
    end
  end
end
