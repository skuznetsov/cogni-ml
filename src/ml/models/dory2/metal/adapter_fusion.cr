module ML::Dory2::Metal
  struct Ops
    {% if flag?(:dory2_rms_adapter) %}
      private RMS_ADAPTER_SOURCE = GDP_MV + "\n#define DORY2_RMS_ADAPTER_ROWS #{DecodeUnpack::RMS_ADAPTER}\n" +
                                   {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/rms_adapter.metal") }}

      # Each threadgroup independently reads the original hidden row. Only
      # group zero publishes x for the adapter up projection in the next dispatch.
      def norm_adapter(prefix : String, hidden : Rows, x : Rows, down : Rows,
                       gamma : View, beta : View, gate : View, delta : Rows, *, trace : Bool = false) : Nil
        name = prefix + "attn_norm.weight"
        if trace || @strict_prefill || @decode_rows || hidden.count != 1 || !@weights.inspector.quantized?
          norm(hidden, name, x, {gamma, beta})
          adapter(prefix, x, down, gate, delta)
          return
        end

        wdn, wup = adapter_weights(prefix + "loop_adapter_down.weight", prefix + "loop_adapter_up.weight", x, down, gate)
        weight = @weights[name]
        unless hidden.width == 3072 && hidden.stride == 3072 &&
               {hidden.storage, weight, gamma, beta}.all? { |v| v.size == 3072 * 4 && v.offset % 4 == 0 &&
                                                            v.buffer != x.storage.buffer && v.buffer != down.storage.buffer }
          raise ArgumentError.new("Invalid Dory2 RMS adapter views")
        end
        set_simd_pipeline("dory2_rms_adapter_down", RMS_ADAPTER_SOURCE, 256)
        hidden.storage.bind(@encoder, 0)
        weight.bind(@encoder, 1)
        x.storage.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
        gamma.bind(@encoder, 3)
        beta.bind(@encoder, 4)
        wdn.bind(@encoder, 5)
        down.storage.bind(@encoder, 6, ML::Metal::BufferAccess::Write)
        gate.bind(@encoder, 7)
        @encoder.dispatch_threadgroups({32 // DecodeUnpack::RMS_ADAPTER, 1, 1}, {256, 1, 1})
        adapter_up(wup, down, x)
      end
    {% end %}

    {% if flag?(:dory2_residual_norm) %}
      private RESIDUAL_NORM_SOURCE = SOURCE + "\n" + {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/residual_norm.metal") }}

      def residual_norm(hidden : Rows, delta : Rows, gate : View, weight : String,
                        dst : Rows, modulation : Tuple(View, View)) : Nil
        if @strict_prefill || @decode_rows || hidden.count != 1 || !@weights.inspector.quantized?
          map("dory2_residual", hidden, delta, gate)
          norm(hidden, weight, dst, modulation)
          return
        end

        scale = @weights[weight]
        gamma, beta = modulation
        unless {hidden, delta, dst}.all? { |r| r.count == 1 && r.width == 3072 && r.stride == 3072 } &&
               hidden.storage.buffer != dst.storage.buffer &&
               {scale, gamma, beta, gate, delta.storage}.all? { |v| v.size == 3072 * 4 && v.offset % 4 == 0 &&
                                                                   v.buffer != hidden.storage.buffer && v.buffer != dst.storage.buffer }
          raise ArgumentError.new("Invalid Dory2 residual RMS views")
        end
        set_simd_pipeline("dory2_residual_norm", RESIDUAL_NORM_SOURCE, 256)
        hidden.storage.bind(@encoder, 0, ML::Metal::BufferAccess::ReadWrite)
        delta.storage.bind(@encoder, 1)
        gate.bind(@encoder, 2)
        scale.bind(@encoder, 3)
        dst.storage.bind(@encoder, 4, ML::Metal::BufferAccess::Write)
        gamma.bind(@encoder, 5)
        beta.bind(@encoder, 6)
        @encoder.dispatch_threadgroups({1, 1, 1}, {256, 1, 1})
      end
    {% end %}
  end
end
