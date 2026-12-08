require "../../formats/gguf/reader"
require "./ple_index"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "fiber/execution_context/isolated"
{% end %}

module ML::GGUF::Qwen4
  # The two-shard Unsloth checkpoint with a standalone IQ4_NL PLE table.
  class Checkpoint
    PLE_TENSOR          = "per_layer_token_embd.weight"
    MAX_PREFILL_TOKENS  = 2048
    MAX_PLE_READ_TOKENS =  128

    private PARALLEL_PLE_MIN_TOKENS = 512
    private PLE_READERS             =   4

    getter backbone : GGUFFile
    getter ple_index : PleIndex
    getter ple_row_bytes : Int32

    @ple : GGUFFile
    @ple_tensor : TensorInfo
    @ple_file_offset : Int64
    @page_size : Int64

    def self.load(backbone_path : String, ple_path : String, *, ple_mmap : Bool = true) : self
      backbone = GGUFFile.new(backbone_path, mmap_tensors: false)
      ple = GGUFFile.new(ple_path, mmap_tensors: ple_mmap)
      new(backbone, ple)
    rescue ex
      ple.try &.close
      backbone.try &.close
      raise ex
    end

    def self.open(backbone_path : String, ple_path : String, *, ple_mmap : Bool = true, &)
      checkpoint = load(backbone_path, ple_path, ple_mmap: ple_mmap)
      begin
        yield checkpoint
      ensure
        checkpoint.close
      end
    end

    private def initialize(@backbone, @ple)
      if @backbone.get_int("split.no") != 0 || @ple.get_int("split.no") != 1 ||
         @backbone.get_int("split.count") != 2 || @ple.get_int("split.count") != 2
        raise ArgumentError.new("Expected Qwen4 split shards 0 and 1 of 2")
      end
      total = @backbone.tensors.size.to_i64 + @ple.tensors.size
      unless @backbone.get_int("split.tensors.count") == total && @ple.get_int("split.tensors.count") == total
        raise ArgumentError.new("Qwen4 split tensor counts disagree")
      end
      unless @backbone.get_string("general.architecture") == "qwen4exp"
        raise ArgumentError.new("Expected a qwen4exp backbone")
      end
      if @backbone.tensor(PLE_TENSOR) || @ple.tensors.size != 1
        raise ArgumentError.new("Expected a dedicated Qwen4 PLE tensor shard")
      end
      @ple_index = PleIndex.from_gguf(@backbone)
      @ple_tensor = @ple.tensor(PLE_TENSOR) || raise ArgumentError.new("Missing Qwen4 PLE tensor")
      type = @ple_tensor.type
      dims = @ple_tensor.dims
      unless type.iq4_nl? && @ple_index.head_dim == 128 && @ple_index.heads == 16 &&
             dims.size == 2 && dims[0] == @ple_index.head_dim && dims[1] >= @ple_index.minimum_rows
        raise ArgumentError.new("Unexpected Qwen4 PLE tensor type or shape")
      end
      @ple.validate_tensor_storage!(@ple_tensor)
      @backbone.tensors.each { |tensor| @backbone.validate_tensor_storage!(tensor) }
      @ple_file_offset = @ple.data_offset + @ple_tensor.offset.to_i64
      @ple_row_bytes = (@ple_index.head_dim // type.block_elements) * type.block_bytes
      @page_size = LibC.sysconf(LibC::SC_PAGESIZE).to_i64
      raise IO::Error.new("Unable to determine the system page size") unless @page_size > 0
    end

    def close : Nil
      @ple.close
    ensure
      @backbone.close
    end

    def shard_file_info : {File::Info, File::Info}
      {@backbone.file_info, @ple.file_info}
    end

    # Slices borrow the validated checkpoint mapping for the duration of an input write.
    struct MappedPle
      def initialize(@base : Pointer(UInt8), @row_bytes : Int32, @index : PleIndex)
      end

      delegate head_dim, heads, to: @index

      def each_row(token : Int32, previous : Int32?, previous_previous : Int32?, &) : Nil
        @index.each_row_id(token, previous, previous_previous) do |row|
          yield Bytes.new(@base + row * @row_bytes, @row_bytes, read_only: true)
        end
      end
    end

    def mapped_ple : MappedPle?
      if region = @ple.mmap_region
        MappedPle.new(region[0] + @ple_file_offset, @ple_row_bytes, @ple_index)
      end
    end

    # Output consists of one compressed row per token and head, in token-major order.
    # The returned predecessors can be passed to the next block after a successful read.
    def gather_ple(tokens : Indexable(Int32), destination : Bytes, previous : Int32? = nil,
                   previous_previous : Int32? = nil) : {Int32?, Int32?}
      if tokens.size > MAX_PREFILL_TOKENS
        raise ArgumentError.new("Qwen4 PLE token batch exceeds #{MAX_PREFILL_TOKENS}")
      end
      token_bytes = @ple_row_bytes * @ple_index.heads
      unless destination.size == tokens.size * token_bytes
        raise ArgumentError.new("Qwen4 PLE output buffer has the wrong size")
      end
      {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
        if tokens.size >= PARALLEL_PLE_MIN_TOKENS && (region = @ple.mmap_region)
          rows, previous, previous_previous = ple_rows(tokens, 0, tokens.size, previous, previous_previous)
          read_mapped_ple_batch(region[0] + @ple_file_offset, rows, destination)
          return {previous, previous_previous}
        end
      {% end %}
      offset = 0
      while offset < tokens.size
        count = Math.min(MAX_PLE_READ_TOKENS, tokens.size - offset)
        rows, previous, previous_previous = ple_rows(tokens, offset, count, previous, previous_previous)
        read_ple_rows(rows, destination[offset * token_bytes, count * token_bytes])
        offset += count
      end
      {previous, previous_previous}
    end

    # Preserve the caller's row order for both mapped and positional reads.
    def read_ple_rows(rows : Indexable(Int64), destination : Bytes) : Nil
      if rows.size > MAX_PLE_READ_TOKENS * @ple_index.heads
        raise ArgumentError.new("Qwen4 PLE row batch exceeds the read limit")
      end
      unless destination.size == rows.size * @ple_row_bytes
        raise ArgumentError.new("Qwen4 PLE output buffer has the wrong size")
      end
      unless rows.all? { |row| 0 <= row < @ple_tensor.dims[1] }
        raise ArgumentError.new("Qwen4 PLE row is outside the tensor")
      end
      return if rows.empty?

      if region = @ple.mmap_region
        base = region[0] + @ple_file_offset
        rows.each_with_index do |row, index|
          copy_mapped_ple_row(base, row, destination, index)
        end
        return
      end

      # Positional reads coalesce rows by starting page. A row can straddle
      # the page boundary, so the window can extend by up to one row.
      order = (0...rows.size).to_a.sort_by! { |i| rows[i] }
      scratch = Bytes.new((@page_size + @ple_row_bytes - 1).to_i32)
      group_start = 0
      while group_start < order.size
        first_byte = rows[order[group_start]] * @ple_row_bytes
        page = (@ple_file_offset + first_byte) // @page_size
        group_end = group_start + 1
        while group_end < order.size && (@ple_file_offset + rows[order[group_end]] * @ple_row_bytes) // @page_size == page
          group_end += 1
        end
        last_byte = rows[order[group_end - 1]] * @ple_row_bytes
        window = scratch[0, (last_byte - first_byte).to_i32 + @ple_row_bytes]
        @ple.read_tensor_range(@ple_tensor, first_byte, window)

        (group_start...group_end).each do |i|
          output_index = order[i]
          offset = (rows[output_index] * @ple_row_bytes - first_byte).to_i32
          destination[output_index * @ple_row_bytes, @ple_row_bytes].copy_from(window[offset, @ple_row_bytes])
        end
        group_start = group_end
      end
    end

    private def ple_rows(tokens : Indexable(Int32), offset : Int32, count : Int32,
                         previous : Int32?, previous_previous : Int32?) : {Array(Int64), Int32?, Int32?}
      rows = Array(Int64).new(count * @ple_index.heads)
      count.times do |index|
        token = tokens[offset + index]
        rows.concat(@ple_index.row_ids(token, previous, previous_previous))
        previous_previous = previous
        previous = token
      end
      {rows, previous, previous_previous}
    end

    private def copy_mapped_ple_row(base : Pointer(UInt8), row : Int64, destination : Bytes, index : Int32)
      source = Bytes.new(base + row * @ple_row_bytes, @ple_row_bytes, read_only: true)
      destination[index * @ple_row_bytes, @ple_row_bytes].copy_from(source)
    end

    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      # All rows here come from the validated PLE index. Sorting assigns each
      # reader a disjoint set of output rows while keeping source pages local.
      private def read_mapped_ple_batch(base : Pointer(UInt8), rows : Array(Int64), destination : Bytes) : Nil
        order = (0...rows.size).to_a.sort_by! { |index| rows[index] }
        groups = order.each_slice((order.size + PLE_READERS - 1) // PLE_READERS)
        workers = Array(Fiber::ExecutionContext::Isolated).new(PLE_READERS - 1)
        wait_error = nil.as(Exception?)
        begin
          first = groups.next.as(Array(Int32))
          groups.each do |group|
            workers << Fiber::ExecutionContext::Isolated.new("qwen4-ple-gather") do
              group.each { |index| copy_mapped_ple_row(base, rows[index], destination, index) }
            end
          end
          first.each { |index| copy_mapped_ple_row(base, rows[index], destination, index) }
        ensure
          workers.each do |worker|
            begin
              worker.wait
            rescue ex : Exception
              wait_error ||= ex
            end
          end
        end
        raise wait_error if wait_error
      end
    {% end %}
  end
end
