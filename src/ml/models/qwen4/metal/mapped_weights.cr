require "./moe"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # A single-session projection backend. Matrices stay in the original
    # quantized file format. Each GPU use borrows only the tensor windows
    # needed by that command buffer.
    class MappedWeights
      alias View = ExpertProjection::View

      private DENSE_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/shared/gemm_q56k.metal") }}
      private BF16_SOURCE  = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen35/mtp_qwen35.metal") }}

      private record Mapping, address : Void*, length : Int64, view : View do
        def close : Nil
          view.buffer.release
        ensure
          LibC.munmap(address, length.to_u64)
        end
      end

      @tensors : Hash(String, TensorInfo)
      @input : ML::MetalBuffer
      @output : ML::MetalBuffer
      @workspace : ML::MetalBuffer
      @moe : Moe
      @page : Int64
      @file : File

      # Supply independently readable GGUF metadata and a seek-free
      # descriptor for the Metal windows. The caller owns the GGUF reader.
      def initialize(@gguf : GGUFFile, max_width : Int32, max_outputs : Int32)
        unless max_width > 0 && max_outputs > 0
          raise ArgumentError.new("Invalid Qwen4 projection limits")
        end
        @page = LibC.sysconf(LibC::SC_PAGESIZE).to_i64
        raise IO::Error.new("Unable to determine the system page size") unless @page > 0
        @tensors = @gguf.tensors.to_h { |info| {info.name, info} }
        @vectors = {} of String => Array(Float32)
        @moe = Moe.from_gguf(@gguf)
        @file, @input, @output, @workspace =
          open_buffers(@gguf.path, max_width, max_outputs, @moe.workspace_bytes(1))
      end

      def close : Nil
        @workspace.release
        @output.release
        @input.release
        @file.close
      end

      # The vectors and convolution filters are small and immutable after loading.
      def vector(name : String) : Array(Float32)
        @vectors[name] ||= @gguf.read_tensor_f32(tensor(name))
      end

      def tensor?(name : String) : TensorInfo?
        @tensors[name]?
      end

      def tensor(name : String) : TensorInfo
        tensor?(name) || raise ArgumentError.new("Missing Qwen4 tensor #{name}")
      end

      def row(name : String, index : Int32) : Array(Float32)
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
        mapping = map(info)
        weights = mapping.view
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
      ensure
        mapping.try &.close
      end

      def moe(layer : Int32, x : Array(Float32)) : Array(Float32)
        mappings = [] of Mapping
        dim = @gguf.get_int("qwen4exp.embedding_length")
        raise ArgumentError.new("Invalid Qwen4 MoE input width") unless dim == x.size
        write_input(x)
        bound = @moe.bind_weights(@gguf, layer) do |info|
          mapping = map(info)
          mappings << mapping
          mapping.view
        end
        encode do |encoder|
          @moe.encode(encoder, bound, View.new(@input), View.new(@output), View.new(@workspace), 1)
        end
        @output.read(x.size)
      ensure
        mappings.try &.reverse_each(&.close)
      end

      private def open_buffers(path : String, max_width : Int32, max_outputs : Int32, workspace_bytes : Int64)
        file = File.open(path)
        input = ML::MetalBuffer.new(max_width.to_i64 * sizeof(Float32))
        output = ML::MetalBuffer.new(max_outputs.to_i64 * sizeof(Float32))
        workspace = ML::MetalBuffer.new(workspace_bytes, ML::StorageMode::Private)
        {file, input, output, workspace}
      rescue ex
        input.try &.release
        output.try &.release
        file.try &.close
        raise ex
      end

      private def map(info : TensorInfo) : Mapping
        @gguf.validate_tensor_storage!(info)
        absolute = @gguf.data_offset + info.offset.to_i64
        start = absolute // @page * @page
        offset = absolute - start
        mapped_bytes = (offset + info.data_bytes + @page - 1) // @page * @page
        address = LibC.mmap(Pointer(Void).null, mapped_bytes.to_u64,
          LibC::PROT_READ, LibC::MAP_PRIVATE, @file.fd, start)
        if address == LibC::MAP_FAILED
          raise IO::Error.from_errno("Could not map Qwen4 tensor #{info.name}")
        end
        begin
          buffer = ML::MetalBuffer.wrap_no_copy(address, mapped_bytes)
          Mapping.new(address, mapped_bytes, View.new(buffer, offset))
        rescue ex
          LibC.munmap(address, mapped_bytes.to_u64)
          raise ex
        end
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
