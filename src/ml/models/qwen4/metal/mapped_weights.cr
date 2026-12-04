require "./moe"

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

      private record Window, start : Int64, length : Int64
      private record Location, owner : String, window : Window, offset : Int64

      @tensors : Hash(String, TensorInfo)
      @locations : Hash(String, Location)
      @input : ML::MetalBuffer
      @output : ML::MetalBuffer
      @workspace : ML::MetalBuffer
      @moe : Moe
      @page : Int64
      @base : UInt8*
      @mapping_bytes : Int64
      @active_owner : String? = nil
      @views = {} of Window => ML::MetalBuffer
      @resident_view : ML::MetalBuffer? = nil
      @closed = false

      # The caller owns the GGUF reader and keeps the checkpoint immutable.
      def initialize(@gguf : GGUFFile, max_width : Int32, max_outputs : Int32, *, @resident : Bool = false)
        unless max_width > 0 && max_outputs > 0
          raise ArgumentError.new("Invalid Qwen4 projection limits")
        end
        @page = LibC.sysconf(LibC::SC_PAGESIZE).to_i64
        raise IO::Error.new("Unable to determine the system page size") unless @page > 0
        @tensors = @gguf.tensors.to_h { |info| {info.name, info} }
        @vectors = {} of String => Array(Float32)
        @moe = Moe.from_gguf(@gguf)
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
        @closed = true
        @resident_view.try &.release
        release_views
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

      def row(name : String, index : Int32) : Array(Float32)
        ensure_open!
        info = tensor(name)
        unless info.dims.size == 2 && 0 <= index < info.dims[1]
          raise ArgumentError.new("Qwen4 tensor row out of bounds for #{name}")
        end
        width = info.dims.first.to_i32
        unless width % info.type.block_elements == 0
          raise ArgumentError.new("Misaligned Qwen4 tensor row for #{name}")
        end
        packed = Bytes.new(width // info.type.block_elements * info.type.block_bytes)
        @gguf.read_tensor_range(info, index.to_i64 * packed.size, packed)
        Dequant.dequantize(packed, info.type, width)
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
        kernel, width, source = case info.type
                                when .f32?  then {"simd_mv_f32_f32", 4, DENSE_SOURCE}
                                when .q8_0? then {"simd_mv_q8_0_f32", 4, DENSE_SOURCE}
                                when .q5_k? then {"simd_mv_q5k_f32", 2, DENSE_SOURCE}
                                when .q6_k? then {"simd_mv_q6k_f32", 2, DENSE_SOURCE}
                                when .bf16? then {"qwen35_bf16_gemv_f32", 2, BF16_SOURCE}
                                else
                                  raise ArgumentError.new("Unsupported Qwen4 projection format #{info.type} for #{name}")
                                end
        write_input(x)
        weights = view(info)
        encode do |encoder|
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(kernel, source))
          encoder.set_buffer(weights.buffer, 0, offset: weights.offset)
          encoder.set_buffer(@input, 1)
          encoder.set_buffer(@output, 2, ML::Metal::BufferAccess::Write)
          encoder.set_value(x.size.to_u32, 3)
          encoder.set_value(out_dim.to_u32, 4)
          encoder.set_value(1_u32, 5) unless info.type.bf16?
          encoder.dispatch_threadgroups({(out_dim - 1) // width + 1, 1, 1}, {width * 32, 1, 1})
        end
        @output.read(out_dim)
      end

      def moe(layer : Int32, x : Array(Float32)) : Array(Float32)
        ensure_open!
        dim = @gguf.get_int("qwen4exp.embedding_length")
        raise ArgumentError.new("Invalid Qwen4 MoE input width") unless dim == x.size
        write_input(x)
        bound = @moe.bind_weights(@gguf, layer) { |info| view(info) }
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
          mapped_bytes = align_end(file.size)
          if @locations.values.any? { |location| location.window.start + location.window.length > mapped_bytes }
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
        @tensors.values.sort_by(&.offset).each do |info|
          @gguf.validate_tensor_storage!(info)
          owner = tensor_owner(info.name)
          previous = runs.last?
          if previous && previous[0] == owner
            previous[1] << info
          else
            runs << {owner, [info]}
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

      private def view(info : TensorInfo) : View
        location = @locations[info.name]
        if @resident
          buffer = @resident_view ||= ML::MetalBuffer.wrap_no_copy(@base.as(Void*), @mapping_bytes)
          return View.new(buffer, location.window.start + location.offset)
        end
        if @active_owner != location.owner
          release_views
          @active_owner = location.owner
        end
        window = location.window
        buffer = @views[window] ||= ML::MetalBuffer.wrap_no_copy((@base + window.start).as(Void*), window.length)
        View.new(buffer, location.offset)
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

      private def encode(&) : Nil
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          begin
            yield encoder
          ensure
            encoder.end_encoding
          end
        rescue ex
          command.discard
          raise ex
        end
        command.commit_and_wait
      end
    end
  end
{% end %}
