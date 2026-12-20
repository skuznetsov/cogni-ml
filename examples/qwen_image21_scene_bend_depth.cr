# Offline decoder experiment. No model weights or input latents are modified.
require "../src/ml/models/qwen_image21/studio/scene_cutout_decoder"

module BendDepth
  extend self

  def read(path : String, count : Int32) : Array(Float32)
    raise "wrong byte count: #{path}" unless File.size(path) == count.to_i64 * 4
    values = Array.new(count, 0_f32)
    File.open(path, "rb") { |file| file.read_fully(Bytes.new(values.to_unsafe.as(UInt8*), count * 4)) }
    raise "nonfinite values: #{path}" unless values.all?(&.finite?)
    values
  end

  def map(run : String, side : Int32, id : String, angle : Int32) : Array(Float32)
    path = File.join(run, "maps", side.to_s, "#{id}-#{angle}.f32")
    coords = read(path, side * side * 2)
    (side * side).times do |p|
      x, y = coords[2*p], coords[2*p + 1]
      raise "out-of-bounds map: #{path} at #{p}" unless x >= 0 && y >= 0 && x <= side - 1 && y <= side - 1
      raise "nonidentity zero map: #{path}" if angle == 0 && (x != p % side || y != p // side)
    end
    coords
  end

  def warp(values : Array(Float32), coords : Array(Float32), side : Int32, channels : Int32) : Array(Float32)
    raise "invalid warp shape" unless values.size == side * side * channels && coords.size == side * side * 2
    raise "nonfinite source" unless values.all?(&.finite?)
    out = values.dup
    (side * side).times do |p|
      x, y = coords[2*p], coords[2*p + 1]
      next if x == p % side && y == p // side
      x0, y0 = x.to_i, y.to_i
      dx, dy = x - x0, y - y0
      a = (y0 * side + x0) * channels
      b = x0 == side - 1 ? a : a + channels
      step = y0 == side - 1 ? 0 : side * channels
      channels.times do |c|
        top = values[a + c]*(1_f32 - dx) + values[b + c]*dx
        bottom = values[a + c + step]*(1_f32 - dx) + values[b + c + step]*dx
        out[p*channels + c] = top*(1_f32 - dy) + bottom*dy
      end
    end
    out
  end

  def tensor_warp(input : ML::Tensor, coords : Array(Float32), side : Int32, channels : Int32) : ML::Tensor
    shape = ML::Shape.new(1, side, side, channels)
    raise "unexpected feature shape #{input.shape}" unless input.shape == shape && input.dtype.f32? && input.on_gpu?
    samples = warp(input.to_a, coords, side, channels)
    ML::Tensor.from_array(samples, shape).to_gpu
  end
end

module ML::QwenImage21::Metal::VaeDecode
  class Decoder
    def bend(z : Array(Float32), stage : String, coords : Array(Float32)) : Array(UInt8)
      side = 12
      normalized = ML::QwenImage21::Metal::VaeDecode::Latent.prepare(z, side, side, @latent_means, @latent_stds)
      a = ML::Tensor.from_array(normalized, ML::Shape.new(1, side, side, 64)).to_gpu
      a = BendDepth.tensor_warp(a, coords, 12, 64) if stage == "latent"
      a = @post_quant.forward(a)
      a = @conv_in.forward(a)
      a = @mid_block.forward(a)
      @up_blocks.each_with_index do |block, index|
        a = block.forward(a)
        a = BendDepth.tensor_warp(a, coords, 48, 1152) if stage == "mid" && index == 1
        GC.collect if index == 3
      end
      a = @norm_out.forward(a)
      Kernels.silu(a)
      a = BendDepth.tensor_warp(a, coords, 192, 144) if stage == "final"
      raw = project_activated(a, side, side)
      ML::QwenImage21::Metal::VaeDecode::Pixels.rgba8(raw, 192, 192)
    end
  end
end

module ML::Ideogram46::Metal::VaeDecode
  class Decoder
    def bend(z : Array(Float32), stage : String, coords : Array(Float32)) : Array(UInt8)
      unpacked = ML::Ideogram46::Metal::VaeDecode::Latent.unpack(z, 12, 12)
      a = ML::Tensor.from_array(unpacked, ML::Shape.new(1, 24, 24, LATENT_CHANNELS)).to_gpu
      a = BendDepth.tensor_warp(a, coords, 24, LATENT_CHANNELS) if stage == "latent"
      a = @post_quant.forward(a)
      a = @conv_in.forward(a)
      a = @mid_first.forward(a)
      a = @mid_attention.forward(a)
      a = @mid_second.forward(a)
      3.downto(0) do |level|
        @up_blocks[level].each do |block|
          a = block.forward(a)
          GC.collect if level == 0
        end
        if level > 0
          a = upsample(a, level, nil)
          a = BendDepth.tensor_warp(a, coords, 48, 512) if stage == "mid" && level == 3
          GC.collect if level == 1
        end
      end
      a = @norm_out.forward(a)
      Kernels.silu(a)
      a = BendDepth.tensor_warp(a, coords, 192, 128) if stage == "final"
      raw = project_activated(a, 24, 24)
      raise "nonfinite Ideogram output" unless raw.all?(&.finite?)
      ML::Ideogram46::Metal::VaeDecode::Pixels.rgb8(raw, 192, 192)
    end
  end
end

alias QD = ML::QwenImage21::Metal::VaeDecode
alias ID = ML::Ideogram46::Metal::VaeDecode

abort "usage: bend_depth qwen|ideogram WEIGHTS VIDEO RUN id..." if ARGV.size < 5
codec, weights, video, run = ARGV.shift, ARGV.shift, ARGV.shift, ARGV.shift
abort "invalid codec" unless codec.in?({"qwen", "ideogram"})
abort "invalid or duplicate id" unless ARGV.uniq.size == ARGV.size && ARGV.all? { |id| id.matches?(/\A[a-zA-Z0-9_-]+\z/) }
lease = ML::Metal::ProcessLease.acquire
begin
  qwen = codec == "qwen"
  decoder = qwen ? QD::Decoder.new(weights) : ID::Decoder.new(weights)
  output = File.join(run, codec)
  {"direct", "latent", "mid", "final"}.each { |stage| Dir.mkdir_p(File.join(output, stage)) }
  ARGV.each do |id|
    z = BendDepth.read(File.join(video, codec, "z", "#{id}.f32"), 12 * 12 * (qwen ? 64 : 128))
    if decoder.is_a?(QD::Decoder)
      raw = decoder.decode_rgba_f32(QD::LatentBundle.new(12, 12, z))
      pixels = QD::Pixels.rgba8(raw, 192, 192)
    else
      raw = decoder.decode_rgb_f32(z, 12, 12)
      raise "nonfinite direct output" unless raw.all?(&.finite?)
      pixels = ID::Pixels.rgb8(raw, 192, 192)
    end
    ML::PNG.write(File.join(output, "direct", "#{id}.png"), pixels, 192, 192, alpha: qwen)
    {"latent", "mid", "final"}.each do |stage|
      side = stage == "latent" ? (qwen ? 12 : 24) : (stage == "mid" ? 48 : 192)
      {0, 45, 90, 120}.each do |angle|
        coords = BendDepth.map(run, side, id, angle)
        pixels = decoder.bend(z, stage, coords)
        ML::PNG.write(File.join(output, stage, "#{id}-#{angle}.png"), pixels, 192, 192, alpha: qwen)
        puts "#{codec} #{id} #{stage} #{angle}"
      end
    end
    GC.collect
  end
ensure
  lease.close
end
