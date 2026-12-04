require "./expert_projection"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # PLE transforms one disk-gathered embedding and maintains its causal history.
    class Ple
      alias View = ExpertProjection::View

      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/ple.metal") }}

      @history : ML::MetalBuffer
      @channels : Int32

      def initialize(@width : Int32, @streams : Int32, @embedding_size : Int32,
                     @taps : Int32, @dilation : Int32, @eps : Float32,
                     layout : TensorInfo)
        @channels = @width * @streams
        unless @taps.in?(1..32) && @dilation.in?(1..32) && layout.dims == [@taps.to_i64, @channels.to_i64] &&
               (layout.type.f16? || layout.type.f32?)
          raise ArgumentError.new("Invalid Qwen4 Metal PLE filter")
        end
        @filter_f16 = layout.type.f16? ? 1_u32 : 0_u32
        slots = (@taps - 1) * @dilation + 1
        @history = ML::MetalBuffer.new(slots.to_i64 * @channels * sizeof(Float32), ML::StorageMode::Private)
      end

      def close : Nil
        @history.release
      end

      def workspace_bytes : Int64
        (2_i64 * @channels + @width) * sizeof(Float32)
      end

      def encode(encoder : ML::Metal::ComputeEncoder, weights, embedding : View,
                 streams : View, output : View, workspace : View, position : Int32) : Nil
        keys = workspace
        values = View.new(workspace.buffer, workspace.offset + @channels.to_i64 * sizeof(Float32))
        gated = View.new(workspace.buffer, values.offset + @width.to_i64 * sizeof(Float32))
        weights.project("ple_key.weight", embedding, keys, @embedding_size, @channels)
        weights.project("ple_value.weight", embedding, values, @embedding_size, @width)
        params = StaticArray[@width.to_u32, @channels.to_u32, @taps.to_u32, @dilation.to_u32,
          position.to_u32, @eps.unsafe_as(UInt32)]
        key_gamma = weights.vector("ple_norm_key.weight")
        query_gamma = weights.vector("ple_norm_query.weight")
        conv_gamma = weights.vector("ple_norm_conv.weight")
        filter = weights.tensor("ple_conv1d.weight")
        history = View.new(@history)
        {key_gamma, query_gamma, conv_gamma}.each do |gamma|
          gamma.validate!(@channels.to_i64 * sizeof(Float32), "PLE norm")
        end

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_ple_gate", SOURCE))
        {streams, keys, values, key_gamma, query_gamma}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(gated.buffer, 5, ML::Metal::BufferAccess::Write, offset: gated.offset)
        encoder.set_bytes(params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 6)), 6)
        encoder.dispatch_threadgroups({@streams, 1, 1}, {32, 1, 1})

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_ple_normalize", SOURCE))
        encoder.set_buffer(gated.buffer, 0, offset: gated.offset)
        encoder.set_buffer(conv_gamma.buffer, 1, offset: conv_gamma.offset)
        encoder.set_buffer(history.buffer, 2, ML::Metal::BufferAccess::Write)
        encoder.set_bytes(params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 6)), 3)
        encoder.dispatch_threadgroups({@streams, 1, 1}, {32, 1, 1})

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_ple_convolve", SOURCE))
        {streams, gated, history, filter}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_bytes(params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 6)), 5)
        encoder.set_value(@filter_f16, 6)
        encoder.dispatch_1d(@channels)
      end
    end
  end
{% end %}
