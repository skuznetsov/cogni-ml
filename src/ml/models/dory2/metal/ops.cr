require "./weights"

module ML::Dory2::Metal
  # A column range shared by every token in a bounded, row-major scratch
  # matrix. Packed GDP and attention projections write disjoint columns.
  struct Rows
    MAX_COUNT = 64
    getter storage : View
    getter count : Int32
    getter width : Int32
    getter stride : Int32

    def initialize(@storage, @count, @width, @stride)
      unless @count.in?(1..MAX_COUNT) && @storage.offset % 4 == 0 && @width > 0 && @width <= @stride &&
             @storage.size <= Int32::MAX.to_i64 * 4 &&
             ((@count - 1).to_i64 * @stride + @width) * 4 == @storage.size
        raise ArgumentError.new("Invalid Dory2 scratch rows")
      end
    end

    def [](index : Int32) : View
      raise IndexError.new unless 0 <= index < @count
      @storage.slice(index * @stride, @width)
    end

    def slice(first : Int32, width : Int32) : Rows
      raise ArgumentError.new("Columns outside Dory2 row") unless first >= 0 && width > 0 && first <= @width - width
      Rows.new(@storage.slice(first, (@count - 1) * @stride + width), @count, width, @stride)
    end
  end

  # All dispatches are serial within the caller's command buffer.
  struct Ops
    private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/decoder.metal") }}
    private BF16   = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/projection.metal") }}
    getter encoder : ML::Metal::ComputeEncoder

    def initialize(@encoder, @weights : Weights)
    end

    def kernel(name : String, *views : View) : Nil
      @encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(name, SOURCE))
      views.each_with_index { |view, i| view.bind(@encoder, i) }
    end

    def map(name : String, dst : View, *inputs) : Nil
      raise ArgumentError.new("Dory2 vector length mismatch") unless inputs.all? { |v| v.size == dst.size }
      kernel(name, dst, *inputs)
      @encoder.dispatch_1d((dst.size // 4).to_i32)
    end

    def map(name : String, dst : Rows, *inputs) : Nil
      raise ArgumentError.new("Expected packed Dory2 rows") unless dst.stride == dst.width
      args = inputs.map do |value|
        if value.is_a?(Rows)
          unless value.width == dst.width && value.stride == dst.width && value.count == dst.count
            raise ArgumentError.new("Dory2 vector shape mismatch")
          end
          value.storage
        else
          width = name == "dory2_mul" ? 256 : 3072
          unless name.in?({"dory2_mul", "dory2_add_bias", "dory2_modulate", "dory2_mix", "dory2_residual"}) &&
                 dst.width == width && value.size == width * 4
            raise ArgumentError.new("Dory2 broadcast shape mismatch")
          end
          value
        end
      end
      kernel(name, dst.storage, *args)
      @encoder.dispatch_1d(dst.count * dst.width)
    end

    def norm(x : Rows, weight : String, dst : Rows) : Nil
      unless x.count == dst.count && x.width == 3072 && x.stride == 3072 &&
             dst.width == 3072 && dst.stride == 3072 && @weights[weight].size == 3072 * 4
        raise ArgumentError.new("Invalid Dory2 RMSNorm rows")
      end
      kernel("dory2_rms", x.storage, @weights[weight], dst.storage)
      @encoder.dispatch_threadgroups({x.count, 1, 1}, {256, 1, 1})
    end

    def norm(x : View, weight : String, dst : View) : Nil
      unless x.size == 3072 * 4 && dst.size == x.size && @weights[weight].size == x.size
        raise ArgumentError.new("Invalid Dory2 RMSNorm shape")
      end
      kernel("dory2_rms", x, @weights[weight], dst)
      @encoder.dispatch_threadgroups({1, 1, 1}, {256, 1, 1})
    end

    def project(name : String, input : View, output : View) : Nil
      project_rows(name, input, output, 1, (output.size // 4).to_i32)
    end

    def project(name : String, input : Rows, output : Rows) : Nil
      unless input.count == output.count && input.stride == input.width
        raise ArgumentError.new("Expected contiguous Dory2 projection inputs")
      end
      project_rows(name, input.storage, output.storage, input.count, output.stride)
    end

    private def project_rows(name : String, input : View, output : View, count : Int32, stride : Int32) : Nil
      tensor = @weights.inspector.tensor(name)
      unless tensor.type.bf16? && tensor.dims.size == 2 &&
             tensor.dims[0] * count * 4 == input.size && tensor.dims[1] <= stride &&
             (tensor.dims[1] + (count - 1).to_i64 * stride) * 4 == output.size
        raise ArgumentError.new("Dory2 projection shape mismatch for #{name}")
      end
      width, rows = tensor.dims[0].to_i32, tensor.dims[1].to_i32
      weight = @weights[name]
      unless width % 128 == 0 && rows % 4 == 0 && weight.offset % 8 == 0 && input.offset % 16 == 0
        raise ArgumentError.new("Unaligned Dory2 projection #{name}")
      end
      pipeline = count == 1 ? "dory2_bf16_gemv" : "dory2_bf16_prefill"
      @encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(pipeline, BF16))
      weight.bind(@encoder, 0)
      input.bind(@encoder, 1)
      output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
      @encoder.set_value(width.to_u32, 3)
      @encoder.set_value(rows.to_u32, 4)
      if count == 1
        @encoder.dispatch_threadgroups({rows // 4, 1, 1}, {64, 1, 1})
      else
        @encoder.set_value(count.to_u32, 5)
        @encoder.set_value(stride.to_u32, 6)
        @encoder.dispatch_threadgroups({rows // 2, (count + 7) // 8, 1}, {64, 1, 1})
      end
    end

    def linear(name : String, input : View | Rows, output : View | Rows) : Nil
      project("#{name}.weight", input, output)
      map(output.is_a?(Rows) ? "dory2_add_bias" : "dory2_add", output, @weights["#{name}.bias"])
    end

    def attention(q : Rows, k : Rows, v : Rows, cache : View, pos : Int32, output : Rows) : Nil
      n = q.count
      unless k.count == n && v.count == n && output.count == n &&
             q.width == 3072 && k.width == 1024 && v.width == 1024 &&
             q.stride == 11264 && k.stride == 11264 && v.stride == 11264 &&
             output.width == 3072 && output.stride == 3072 &&
             q.storage.offset % 16 == 0 && output.storage.offset % 16 == 0 && cache.offset % 8 == 0
        raise ArgumentError.new("Invalid Dory2 attention views")
      end
      raise ArgumentError.new("KV position out of bounds") unless 0 <= pos <= cache.size // 4096 - n
      kernel("dory2_kv_append", k.storage, v.storage, cache)
      @encoder.set_value(pos.to_u32, 3)
      @encoder.dispatch_1d(1024 * n)
      kernel("dory2_attention", q.storage, cache, output.storage)
      @encoder.set_value(pos.to_u32, 3)
      @encoder.dispatch_threadgroups({24, n, 1}, {32, 1, 1})
    end
  end
end
