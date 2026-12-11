require "./moe"
require "./batch_projection"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    private lib WeightViewPlatform
      fun gs_max_buffer_length : Int64
    end

    # Matrices stay in one read-only file mapping. By default Metal borrows
    # only the current layer's contiguous file ranges.
    class MappedWeights
      alias View = ExpertProjection::View

      private DENSE_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/shared/gemm_q56k.metal") }}
      private BF16_SOURCE  = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen35/mtp_qwen35.metal") }}
      private MAX_LAYER_VIEW_BYTES = 640_i64 * 1024 * 1024
      private MAX_CACHED_DENSE_VIEW_BYTES = 2304_i64 * 1024 * 1024

      private record Window, start : Int64, length : Int64
      private record Location, owner : String, window : Window, offset : Int64

      getter gguf : GGUFFile

      @tensors : Hash(String, TensorInfo)
      @locations : Hash(String, Location)
      @input : ML::MetalBuffer
      @output : ML::MetalBuffer
      @workspace : ML::MetalBuffer
      getter moe : Moe
      @page : Int64
      @base : UInt8*
      @mapping_bytes : Int64
      @active_owner : String? = nil
      @views = {} of Window => ML::MetalBuffer
      @dense_views = {} of Window => ML::MetalBuffer
      @dense_view_bytes = 0_i64
      @resident_view : ML::MetalBuffer? = nil
      @closed = false
      @encoding = false
      @resident_command_pending = false
      @encoding_owner : String? = nil

      # The caller owns the GGUF reader and keeps the checkpoint immutable.
      def initialize(@gguf : GGUFFile, max_width : Int32, max_outputs : Int32, *, @resident : Bool = false, @staged : Bool = false,
                     fast_prefill : Bool = false, @cache_dense_weights : Bool = false)
        unless max_width > 0 && max_outputs > 0
          raise ArgumentError.new("Invalid Qwen4 projection limits")
        end
        if @cache_dense_weights && (@resident || !@staged)
          raise ArgumentError.new("Qwen4 dense weight caching requires staged windowed weights")
        end
        @page = LibC.sysconf(LibC::SC_PAGESIZE).to_i64
        raise IO::Error.new("Unable to determine the system page size") unless @page > 0
        @tensors = @gguf.tensors.to_h { |info| {info.name, info} }
        @vectors = {} of String => Array(Float32)
        @moe = Moe.from_gguf(@gguf, fast_prefill: fast_prefill)
        @locations = make_locations
        @base, @mapping_bytes = map_file(@gguf.path)
        @input, @output, @workspace = begin
          validate_resident_budget! if @resident
          open_buffers(max_width, max_outputs, @moe.workspace_bytes(1))
        rescue ex
          LibC.munmap(@base.as(Void*), @mapping_bytes.to_u64)
          raise ex
        end
      end

      def close : Nil
        return if @closed
        if @encoding || @resident_command_pending
          raise IO::Error.new("Cannot close Qwen4 weights during a Metal command")
        end
        @closed = true
        @resident_view.try &.release
        release_views
        @dense_views.each_value(&.release)
        @dense_views.clear
        @workspace.release
        @output.release
        @input.release
        LibC.munmap(@base.as(Void*), @mapping_bytes.to_u64)
      end

      # The vectors and convolution filters are small and immutable after loading.
      def vector(name : String) : Array(Float32)
        ensure_open!
        @vectors[name] ||= @gguf.read_tensor_f32(tensor(name))
      end

      def tensor?(name : String) : TensorInfo?
        @tensors[name]?
      end

      def tensor(name : String) : TensorInfo
        tensor?(name) || raise ArgumentError.new("Missing Qwen4 tensor #{name}")
      end

      def row(name : String, index : Int32, *, mapped : Bool = false) : Array(Float32)
        ensure_open!
        info = tensor(name)
        unless info.dims.size == 2 && 0 <= index < info.dims[1]
          raise ArgumentError.new("Qwen4 tensor row out of bounds for #{name}")
        end
        width = info.dims.first.to_i32
        unless width % info.type.block_elements == 0
          raise ArgumentError.new("Misaligned Qwen4 tensor row for #{name}")
        end
        row_bytes = width // info.type.block_elements * info.type.block_bytes
        row_offset = index.to_i64 * row_bytes
        packed = if mapped
                   mapped_row(info, row_offset, row_bytes)
                 else
                   data = Bytes.new(row_bytes)
                   @gguf.read_tensor_range(info, row_offset, data)
                   data
                 end
        Dequant.dequantize(packed, info.type, width)
      end

      def write_mapped_embedding(index : Int32, destination : Slice(Float32)) : Nil
        ensure_open!
        info = tensor("token_embd.weight")
        unless info.dims.size == 2 && info.type.q5_k? &&
               info.dims.first == destination.size && destination.size % info.type.block_elements == 0 &&
               0 <= index < info.dims[1]
          raise ArgumentError.new("Invalid Qwen4 mapped embedding row")
        end
        row_bytes = destination.size // info.type.block_elements * info.type.block_bytes
        packed = mapped_row(info, index.to_i64 * row_bytes, row_bytes)
        Dequant.dequantize_q5_k_into(packed, destination)
      end

      private def mapped_row(info : TensorInfo, offset : Int64, bytes : Int32) : Bytes
        # Tensor storage was validated when the read-only backbone was mapped.
        start = @gguf.data_offset + info.offset.to_i64 + offset
        Bytes.new(@base + start, bytes, read_only: true)
      end

      def project(name : String, x : Array(Float32)) : Array(Float32)
        ensure_open!
        info = tensor(name)
        dims = info.dims
        unless dims.size == 2 && dims[0] == x.size && x.size > 0 &&
               x.size % info.type.block_elements == 0 &&
               dims[1].in?(1_i64..(@output.size // sizeof(Float32)))
          raise ArgumentError.new("Invalid Qwen4 projection shape for #{name}")
        end
        out_dim = dims[1].to_i32
        write_input(x)
        encode { |encoder| encode_project(encoder, name, View.new(@input), View.new(@output), x.size, out_dim) }
        @output.read(out_dim)
      end

      def encode_project(encoder : ML::Metal::ComputeEncoder, name : String, input : View,
                         output : View, in_dim : Int32, out_dim : Int32, tokens : Int32 = 1) : Nil
        ensure_open!
        info = tensor(name)
        unless tokens.in?(1..ExpertProjection::MAX_TOKENS) && in_dim > 0 && out_dim > 0 && info.dims.size == 2 &&
               info.dims[0] == in_dim && info.dims[1] == out_dim && in_dim % info.type.block_elements == 0
          raise ArgumentError.new("Invalid Qwen4 projection shape for #{name}")
        end
        input_bytes = in_dim.to_i64 * sizeof(Float32)
        output_bytes = out_dim.to_i64 * sizeof(Float32)
        input.validate!(input_bytes * tokens, "projection input")
        output.validate!(output_bytes * tokens, "projection output")
        weights = tensor_view(info)
        if output.overlaps?(output_bytes * tokens, input, input_bytes * tokens) ||
           output.overlaps?(output_bytes * tokens, weights, info.data_bytes)
          raise ArgumentError.new("Qwen4 projection output overlaps an input")
        end

        return if BatchProjection.encode(encoder, info.type, weights, input, output, in_dim, out_dim, tokens)

        kernel, width, source = case info.type
                                when .f32?  then {"simd_mv_f32_f32", 4, DENSE_SOURCE}
                                when .q5_k?
                                  packed = tokens <= 2 && in_dim == 2048 && out_dim == 12_288 &&
                                           weights.offset % 8 == 0 && name.ends_with?(".attn_qkv_gate.weight")
                                  {packed ? "simd_mv_q5k_f32_packed" : "simd_mv_q5k_f32", 2, DENSE_SOURCE}
                                when .q6_k? then {"simd_mv_q6k_f32", 2, DENSE_SOURCE}
                                when .bf16? then {"qwen35_bf16_gemv_f32", 2, BF16_SOURCE}
                                else
                                  raise ArgumentError.new("Unsupported Qwen4 projection format #{info.type} for #{name}")
                                end
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(kernel, source))
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset)
        encoder.set_buffer(input.buffer, 1, offset: input.offset)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(in_dim.to_u32, 3)
        encoder.set_value(out_dim.to_u32, 4)
        encoder.set_value(tokens.to_u32, 5) unless info.type.bf16?
        encoder.dispatch_threadgroups({(out_dim - 1) // width + 1, tokens, 1}, {width * 32, 1, 1})
      end

      def vector_view(name : String) : View
        info = tensor(name)
        unless info.type.f32?
          raise ArgumentError.new("Expected an FP32 Qwen4 vector for #{name}")
        end
        tensor_view(info)
      end

      def copy_expert(info : TensorInfo, id : UInt32, bytes : Bytes, *, pread : Bool) : Nil
        ensure_open!
        unless @staged && !@locations.has_key?(info.name) && @tensors[info.name]? == info &&
               info.dims.size == 3 && id < info.dims[2] && info.data_bytes == bytes.size.to_i64 * info.dims[2]
          raise ArgumentError.new("Invalid Qwen4 expert copy")
        end
        offset = id.to_i64 * bytes.size
        if pread
          @gguf.read_tensor_range(info, offset, bytes)
        else
          bytes.copy_from(@base + @gguf.data_offset + info.offset.to_i64 + offset, bytes.size)
        end
      end

      def moe(layer : Int32, x : Array(Float32)) : Array(Float32)
        ensure_open!
        dim = @gguf.get_int("qwen4exp.embedding_length")
        raise ArgumentError.new("Invalid Qwen4 MoE input width") unless dim == x.size
        write_input(x)
        bound = @moe.bind_weights(@gguf, layer) { |info| tensor_view(info) }
        encode do |encoder|
          @moe.encode(encoder, bound, View.new(@input), View.new(@output), View.new(@workspace), 1)
        end
        @output.read(x.size)
      end

      private def open_buffers(max_width : Int32, max_outputs : Int32, workspace_bytes : Int64)
        input = ML::MetalBuffer.new(max_width.to_i64 * sizeof(Float32))
        output = ML::MetalBuffer.new(max_outputs.to_i64 * sizeof(Float32))
        workspace = ML::MetalBuffer.new(workspace_bytes, ML::StorageMode::Private)
        {input, output, workspace}
      rescue ex
        input.try &.release
        output.try &.release
        raise ex
      end

      private def map_file(path : String) : {UInt8*, Int64}
        File.open(path) do |file|
          file_size = file.size
          mapped_bytes = align_end(file_size)
          if @tensors.values.any? { |info| @gguf.data_offset + info.offset.to_i64 + info.data_bytes > file_size }
            raise IO::Error.new("Qwen4 backbone changed before mapping")
          end
          address = LibC.mmap(Pointer(Void).null, mapped_bytes.to_u64,
            LibC::PROT_READ, LibC::MAP_PRIVATE, file.fd, 0_i64)
          if address == LibC::MAP_FAILED
            raise IO::Error.from_errno("Could not map the Qwen4 backbone")
          end
          {address.as(UInt8*), mapped_bytes}
        end
      end

      # GGUF storage order is shared by format, so the tensors for one layer
      # can be separated by gigabytes. Coalesce only adjacent tensors owned by
      # the same layer; each layer may have several independent windows.
      private def make_locations : Hash(String, Location)
        runs = [] of {String, Array(TensorInfo)}
        previous = nil
        @tensors.values.sort_by(&.offset).each do |info|
          @gguf.validate_tensor_storage!(info)
          if @staged && staged_expert?(info)
            previous = nil
            next
          end
          owner = tensor_owner(info.name)
          if previous && previous[0] == owner
            previous[1] << info
          else
            previous = {owner, [info]}
            runs << previous
          end
        end
        locations = {} of String => Location
        bytes_per_owner = Hash(String, Int64).new(0_i64)
        runs.each do |owner, infos|
          start = (@gguf.data_offset + infos.first.offset.to_i64) // @page * @page
          finish = infos.max_of { |info| @gguf.data_offset + info.offset.to_i64 + info.data_bytes }
          length = align_end(finish) - start
          bytes_per_owner[owner] += length
          if bytes_per_owner[owner] > MAX_LAYER_VIEW_BYTES
            raise ArgumentError.new("Qwen4 Metal views exceed the layer budget for #{owner}")
          end
          window = Window.new(start, length)
          infos.each do |info|
            offset = @gguf.data_offset + info.offset.to_i64 - start
            locations[info.name] = Location.new(owner, window, offset)
          end
        end
        locations
      end

      private def staged_expert?(info : TensorInfo) : Bool
        /\Ablk\.\d+\.ffn_(gate|up|down)_exps\.weight\z/.matches?(info.name)
      end

      private def tensor_owner(name : String) : String
        if match = /\Ablk\.(\d+)\./.match(name)
          "blk.#{match[1]}"
        elsif name == "output.weight" || name.starts_with?("output_hc_")
          "output"
        else
          name
        end
      end

      private def align_end(offset : Int64) : Int64
        (offset + @page - 1) // @page * @page
      end

      private def validate_resident_budget! : Nil
        device = ML::Metal::Device.instance
        budget = device.recommended_working_set_size // 2 - device.current_allocated_size
        if @mapping_bytes > budget || @mapping_bytes > WeightViewPlatform.gs_max_buffer_length
          raise ArgumentError.new("Qwen4 resident backbone exceeds the Metal budget; use windowed weights")
        end
      end

      def tensor_view(info : TensorInfo) : View
        ensure_open!
        location = @locations[info.name]
        if @resident
          buffer = @resident_view ||= begin
            validate_resident_budget!
            ML::MetalBuffer.wrap_no_copy(@base.as(Void*), @mapping_bytes)
          end
          return View.new(buffer, location.window.start + location.offset, info.data_bytes)
        end
        if @encoding
          owner = @encoding_owner ||= location.owner
          unless owner == location.owner
            raise ArgumentError.new("One Qwen4 windowed command may bind only one weight owner")
          end
        end
        if @active_owner != location.owner
          release_views
          @active_owner = location.owner
        end
        window = location.window
        buffer = cached_dense_view(window) if @cache_dense_weights
        buffer ||= @views[window] ||= ML::MetalBuffer.wrap_no_copy((@base + window.start).as(Void*), window.length)
        View.new(buffer, location.offset, info.data_bytes)
      end

      private def cached_dense_view(window : Window) : ML::MetalBuffer?
        if buffer = @dense_views[window]?
          return buffer
        end
        return if window.length > MAX_CACHED_DENSE_VIEW_BYTES - @dense_view_bytes

        device = ML::Metal::Device.instance
        budget = device.recommended_working_set_size // 2 - device.current_allocated_size
        return if window.length > budget

        buffer = ML::MetalBuffer.wrap_no_copy((@base + window.start).as(Void*), window.length)
        @dense_views[window] = buffer
        @dense_view_bytes += window.length
        buffer
      end

      # Commands complete synchronously before the next layer can evict views.
      private def release_views : Nil
        @views.each_value(&.release)
        @views.clear
      end

      private def ensure_open! : Nil
        raise IO::Error.new("Qwen4 mapped weights are closed") if @closed
      end

      private def write_input(x : Array(Float32)) : Nil
        raise ArgumentError.new("Qwen4 projection input exceeds capacity") if x.size.to_i64 * sizeof(Float32) > @input.size
        @input.write(x)
      end

      def resident? : Bool
        @resident
      end

      def encode(*, after : Proc(ML::Metal::CommandBuffer, Nil)? = nil,
                 while_pending : Proc(ML::Metal::CommandBuffer, Nil)? = nil,
                 benchmark_stage : Symbol = :target, &) : Nil
        ensure_open!
        raise IO::Error.new("Nested Qwen4 Metal commands are unsupported") if @encoding
        if while_pending && (!@resident || @resident_command_pending)
          raise IO::Error.new("Overlapping Qwen4 commands require idle resident weights")
        end
        command = ML::Metal::CommandBuffer.new
        {% if flag?(:macos_benchmark) %}
          command.benchmark_stage = benchmark_stage
        {% end %}
        @encoding = true
        begin
          begin
            encoder = ML::Metal::ComputeEncoder.new(command)
            begin
              yield encoder
            ensure
              encoder.end_encoding
            end
            after.try &.call(command)
          rescue ex
            command.discard
            raise ex
          end
          if while_pending
            # The resident view stays valid while the callback encodes its command.
            @encoding = false
            @encoding_owner = nil
            overlap_resident_command(command, while_pending)
          else
            command.commit_and_wait
          end
        ensure
          @encoding = false
          @encoding_owner = nil
        end
      end

      private def overlap_resident_command(command : ML::Metal::CommandBuffer,
                                           work : Proc(ML::Metal::CommandBuffer, Nil)) : Nil
        @resident_command_pending = true
        begin
          command.commit
          begin
            work.call(command)
          rescue ex
            # Preserve the callback error after draining the in-flight GPU work.
            begin
              command.wait unless command.completed?
            rescue
            end
            raise ex
          end
          command.wait unless command.completed_successfully?
        ensure
          @resident_command_pending = false
        end
      end
    end
  end
{% end %}
