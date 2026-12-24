require "./weights"

module ML::Dory2::Metal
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

    def norm(x : View, weight : String, dst : View) : Nil
      kernel("dory2_rms", x, @weights[weight], dst)
      @encoder.dispatch_threadgroups({1, 1, 1}, {256, 1, 1})
    end

    # Each pair of SIMD groups produces four FP32 results.
    def project(name : String, input : View, output : View) : Nil
      tensor = @weights.inspector.tensor(name)
      unless tensor.type.bf16? && tensor.dims.size == 2 &&
             tensor.dims[0] * 4 == input.size && tensor.dims[1] * 4 == output.size
        raise ArgumentError.new("Dory2 projection shape mismatch for #{name}")
      end
      width, rows = tensor.dims[0].to_i32, tensor.dims[1].to_i32
      weight = @weights[name]
      unless width % 128 == 0 && rows % 4 == 0 && weight.offset % 8 == 0 && input.offset % 16 == 0
        raise ArgumentError.new("Unaligned Dory2 projection #{name}")
      end
      @encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("dory2_bf16_gemv", BF16))
      weight.bind(@encoder, 0)
      input.bind(@encoder, 1)
      output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
      @encoder.set_value(width.to_u32, 3)
      @encoder.set_value(rows.to_u32, 4)
      @encoder.dispatch_threadgroups({rows // 4, 1, 1}, {64, 1, 1})
    end

    def linear(name : String, input : View, output : View) : Nil
      project("#{name}.weight", input, output)
      map("dory2_add", output, @weights["#{name}.bias"])
    end

    def attention(q : View, k : View, v : View, cache : View, pos : Int32, output : View) : Nil
      raise ArgumentError.new("KV position out of bounds") unless 0 <= pos < cache.size // 4096
      kernel("dory2_kv_append", k, v, cache)
      @encoder.set_value(pos.to_u32, 3)
      @encoder.dispatch_1d(1024)
      kernel("dory2_attention", q, cache, output)
      @encoder.set_value(pos.to_u32, 3)
      @encoder.dispatch_threadgroups({24, 1, 1}, {32, 1, 1})
    end
  end
end
