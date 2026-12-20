require "./scene_cutout"
require "../metal/vae_decode"
require "../../ideogram46/metal/vae_decode"
require "../../../metal/process_lease"

module ML::QwenImage21::Studio
  # A single decoder and a bounded per-layer cache. Slot hits require identical
  # source bytes. Moving or hiding a layer never writes back into its features.
  class SceneCutoutDecoder
    alias QD = ML::QwenImage21::Metal::VaeDecode
    alias ID = ML::Ideogram46::Metal::VaeDecode
    SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen_image21/scene_cutout.metal") }}
    getter codec : String
    @decoder : QD::Decoder | ID::Decoder
    @scratch : ML::Tensor
    @map : ML::MetalBuffer
    @weights : ML::Tensor
    @bias : ML::Tensor
    @outputs : Int32
    @cache = Hash(Int32, Tuple(Bytes, ML::Tensor)).new
    @channels : Int32
    @width : Int32

    def initialize(@codec : String, weights : String)
      raise ArgumentError.new("invalid cutout codec") unless {"qwen", "ideogram"}.includes?(@codec)
      @channels = @codec == "qwen" ? 64 : 128
      @width = @codec == "qwen" ? 144 : 128
      @decoder = @codec == "qwen" ? QD::Decoder.new(weights) : ID::Decoder.new(weights)
      weights_out, bias = @decoder.preview_parameters
      @outputs = @codec == "qwen" ? 4 : 3
      raise ArgumentError.new("invalid scene projection") unless weights_out.size == @outputs*@width*9 && bias.size == @outputs
      @weights = ML::Tensor.from_array(weights_out, ML::Shape.new(@outputs, @width, 3, 3)).to_gpu
      @bias = ML::Tensor.from_array(bias, ML::Shape.new([@outputs])).to_gpu
      @map = ML::MetalBuffer.new(512_i64*512*8)
      @scratch = ML::Tensor.new(ML::Shape.new(1, 512, 512, @width), device: ML::Tensor::Device::GPU)
    end

    private def features(slot, bytes)
      if cached = @cache[slot]?
        return cached[1] if cached[0] == bytes
      end
      values = Array.new(bytes.size//4, 0_f32)
      Bytes.new(values.to_unsafe.as(UInt8*), bytes.size).copy_from(bytes)
      raise ArgumentError.new("nonfinite layer") unless values.all?(&.finite?)
      grid = slot == 0 ? 32 : 12
      layer = @decoder.scene_activations(values, grid)
      unless layer.shape == ML::Shape.new(1, grid*16, grid*16, @width) && layer.dtype.f32? && layer.on_gpu?
        raise ArgumentError.new("invalid decoder feature map")
      end
      @cache[slot] = {bytes.dup, layer}
      GC.collect
      layer
    end

    private def project_affine(maps)
      output = ML::Tensor.new(1, 512, 512, @outputs, device: ML::Tensor::Device::GPU)
      pipeline = ML::Metal::PipelineCache.get_or_compile("studio_scene_project", SOURCE)
      ML::Metal::Dispatch.execute(pipeline) do |encoder|
        encoder.set_buffer(@scratch.buffer.not_nil!, 0)
        (1..3).each { |i| encoder.set_buffer(maps[i].buffer.not_nil!, i) }
        encoder.set_buffer(@map, 4)
        encoder.set_buffer(@weights.buffer.not_nil!, 5)
        encoder.set_buffer(@bias.buffer.not_nil!, 6)
        encoder.set_buffer(output.buffer.not_nil!, 7, ML::Metal::BufferAccess::Write)
        encoder.set_value(@width.to_u32, 8)
        encoder.set_value(@outputs.to_u32, 9)
        encoder.dispatch_3d(512, 512, @outputs, {8, 8, 4})
      end
      decoder = @decoder
      decoder.round_scene_projection!(output) if decoder.is_a?(ID::Decoder)
      output.to_cpu!
      output.cpu_data.not_nil!
    end

    # Caller serializes the decoder and holds the Metal process lease.
    def render(bytes : Bytes) : Array(UInt8)
      packet = SceneCutout::Packet.new(bytes, @channels)
      used = packet.used_slots
      plate = features(0, packet.layer(0))
      # Bind a valid dummy for invisible layers. No index can read that slot.
      maps = Array(ML::Tensor).new(4) { |i| i > 0 && used[i] ? features(i, packet.layer(i)) : plate }
      @map.write_bytes(packet.index.to_unsafe.as(UInt8*), packet.index.size*4)
      pipeline = ML::Metal::PipelineCache.get_or_compile(packet.affine? ? "studio_scene_affine" : "studio_scene_gather", SOURCE)
      ML::Metal::Dispatch.execute(pipeline) do |encoder|
        maps.each_with_index { |layer, i| encoder.set_buffer(layer.buffer.not_nil!, i) }
        encoder.set_buffer(@map, 4)
        encoder.set_buffer(@scratch.buffer.not_nil!, 5, ML::Metal::BufferAccess::Write)
        encoder.set_value((@width//4).to_u32, 6)
        encoder.dispatch_1d(512*512*(@width//4), 256)
      end
      raw = packet.affine? ? project_affine(maps) : @decoder.project_scene_activations(@scratch)
      return QD::Pixels.rgba8(raw, 512, 512) if @codec == "qwen"
      rgb = ID::Pixels.rgb8(raw, 512, 512)
      Array(UInt8).new(512*512*4) { |i| i % 4 == 3 ? 255_u8 : rgb[(i//4)*3 + i % 4] }
    end
  end
end
