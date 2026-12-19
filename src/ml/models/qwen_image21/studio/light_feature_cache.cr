require "../../../core/tensor"
require "../../../metal/dispatch"
require "./light_feature_residual"

module ML::QwenImage21::Studio
  # Three equally spaced anchors on a single light path. Create a new cache
  # for each source, lighting head and VAE. Serialize calls to the scratch buffer.
  class LightFeatureCache
    SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen_image21/preview_features.metal") }}
    @scratch : ML::MetalBuffer
    @weights : ML::MetalBuffer
    @output : ML::MetalBuffer
    @residual : LightFeatureResidual?

    def initialize(@anchors : Array(ML::Tensor), @channels : Int32, parameters : {Array(Float32), Array(Float32)}, residual_dir : String? = nil)
      unless {128, 144}.includes?(@channels) && @anchors.size == 3 &&
             @anchors.all? { |a| a.on_gpu? && a.dtype.f32? && a.buffer && a.shape == ML::Shape.new(1, 512, 512, @channels) }
        raise ArgumentError.new("invalid lighting feature anchors")
      end
      @anchors = @anchors.dup
      weights, bias = parameters
      outputs = @channels == 128 ? 3 : 4
      unless weights.size == 9 * @channels * outputs && bias.size == outputs &&
             weights.all?(&.finite?) && bias.all?(&.finite?)
        raise ArgumentError.new("invalid preview projection")
      end
      # Pack the frozen OIHW projection into nine channel-major float4 rows.
      packed = Array.new((9 * @channels + 1) * 4, 0_f32)
      outputs.times do |o|
        @channels.times do |c|
          9.times { |k| packed[(k * @channels + c) * 4 + o] = weights[(o * @channels + c) * 9 + k] }
        end
        packed[9 * @channels * 4 + o] = bias[o]
      end
      @weights = ML::MetalBuffer.new(packed.size.to_i64 * 4)
      @weights.write(packed)
      @scratch = ML::MetalBuffer.new(512_i64 * 512 * @channels * 4)
      @output = ML::MetalBuffer.new(512_i64 * 512 * 4)
      @residual = residual_dir.try { |dir| LightFeatureResidual.new(dir, @anchors, @channels) }
    end

    def preview(position : Float32) : Bytes
      raise ArgumentError.new("invalid light position") unless position.finite? && (0_f32..1_f32).includes?(position)
      index = position < 0.5_f32 ? 0 : 1
      fraction = position * 2 - index
      residual = @residual
      interpolate = ML::Metal::PipelineCache.get_or_compile(residual ? "studio_preview_features_residual" : "studio_preview_features", SOURCE)
      projection = ML::Metal::PipelineCache.get_or_compile("studio_preview_project", SOURCE)
      unless projection.thread_execution_width == 32 && projection.max_total_threads_per_threadgroup >= 256
        raise "unsupported preview SIMD geometry"
      end
      ML::Metal::Dispatch.execute(interpolate) do |encoder|
        encoder.set_buffer(@anchors[index].buffer.not_nil!, 0)
        encoder.set_buffer(@anchors[index + 1].buffer.not_nil!, 1)
        encoder.set_buffer(@scratch, 2, ML::Metal::BufferAccess::Write)
        encoder.set_value(fraction, 3)
        encoder.set_value(@channels.to_u32, 4)
        if residual
          encoder.set_buffer(residual.deltas, 5)
          encoder.set_value(index.to_u32, 6)
        end
        encoder.dispatch_1d(512 * 512 * @channels, 256)
      end
      ML::Metal::Dispatch.execute(projection) do |encoder|
        encoder.set_buffer(@scratch, 0)
        encoder.set_buffer(@weights, 1)
        encoder.set_buffer(@output, 2, ML::Metal::BufferAccess::Write)
        encoder.set_value(@channels.to_u32, 3)
        encoder.dispatch_1d(512 * 512 * 32, 256)
      end
      result = Bytes.new(512 * 512 * 4)
      @output.read_bytes(result.to_unsafe, result.size)
      result
    end
  end
end
