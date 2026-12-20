# Offline 192px arm experiment. Only this executable exposes the tile projection.
require "../src/ml/models/qwen_image21/studio/scene_cutout_decoder"

class ML::QwenImage21::Metal::VaeDecode::Decoder
  def project_arm_tile(features : ML::Tensor)
    ML::QwenImage21::Metal::VaeDecode::Pixels.rgba8(project_activated(features, 12, 12), 192, 192)
  end
end

class ML::Ideogram46::Metal::VaeDecode::Decoder
  def project_arm_tile(features : ML::Tensor)
    ML::Ideogram46::Metal::VaeDecode::Pixels.rgb8(project_activated(features, 24, 24), 192, 192)
  end
end

module ArmTiles
  extend self
  alias Scene = ML::QwenImage21::Studio::SceneCutoutDecoder
  SIZE = 192

  def bytes(values : Array(Float32))
    Bytes.new(values.to_unsafe.as(UInt8*), values.size * 4)
  end

  def read(path, n)
    raise ArgumentError.new("invalid size for #{path}") unless File.size(path) == n*4
    values = Array.new(n, 0_f32)
    File.open(path, "rb") { |f| f.read_fully(bytes(values)) }
    raise ArgumentError.new("nonfinite input #{path}") unless values.all?(&.finite?)
    values
  end

  # Inverse map shared by every channel. Identity samples bypass interpolation.
  def warp(source, coords, width)
    out = source.dup
    (SIZE*SIZE).times do |p|
      x, y = coords[2*p], coords[2*p + 1]
      raise ArgumentError.new("off-tile sample") unless x.in?(0..SIZE - 1) && y.in?(0..SIZE - 1)
      next if x == p % SIZE && y == p // SIZE
      x0, y0 = x.to_i, y.to_i
      dx, dy = x - x0, y - y0
      a = (y0*SIZE + x0)*width
      b = x0 == SIZE - 1 ? a : a + width
      step = y0 == SIZE - 1 ? 0 : SIZE*width
      width.times do |k|
        u, v = a + k, b + k
        top = source[u]*(1 - dx) + source[v]*dx
        bottom = source[u + step]*(1 - dx) + source[v + step]*dx
        out[p*width + k] = top*(1 - dy) + bottom*dy
      end
    end
    out
  end

  def run(mode, codec, model, dest, paths)
    qwen = codec == "qwen"
    decoder = qwen ? Scene::QD::Decoder.new(model) : Scene::ID::Decoder.new(model)
    width = qwen ? 144 : 128
    shape = ML::Shape.new(1, SIZE, SIZE, width)
    features = File.join(dest, "features", codec)
    output = mode.starts_with?("render-") ? File.join(dest, mode.lchop("render-"), codec) : File.join(dest, codec)
    Dir.mkdir_p(features)
    Dir.mkdir_p(output)
    paths.each do |path|
      id = File.basename(path, ".f32")
      stored = File.join(features, "#{id}.f32")
      if mode == "extract"
        z = read(path, 12*12*(qwen ? 64 : 128))
        tile = decoder.scene_activations(z, 12)
        raise "unexpected tile layout" unless tile.shape == shape && tile.dtype.f32?
        File.write(stored, bytes(tile.to_a))
      else
        values = read(stored, SIZE*SIZE*width)
        coords = read(path, SIZE*SIZE*2)
        {"rest", "bent"}.each do |key|
          samples = key == "rest" ? values : warp(values, coords, width)
          pixels = decoder.project_arm_tile(ML::Tensor.from_array(samples, shape).to_gpu)
          ML::PNG.write(File.join(output, "#{id}-#{key}.png"), pixels, SIZE, SIZE, alpha: qwen)
        end
      end
      GC.collect
      puts "#{mode} #{codec} #{id}"
    end
  end
end

STDOUT.sync = true
abort "usage: connectivity extract|render[-MODE] CODEC WEIGHTS RUN_DIR LATENT_OR_MAP.f32 [...]" if ARGV.size < 5
mode, codec, model, dest = ARGV.shift, ARGV.shift, ARGV.shift, ARGV.shift
abort "unknown mode or codec" unless mode.in?({"extract", "render", "render-flat", "render-shuffled", "render-feature-cut", "render-flat-cut", "render-shuffled-cut"}) && codec.in?({"qwen", "ideogram"})
abort "duplicate tile" unless ARGV.map { |p| File.basename(p) }.uniq.size == ARGV.size
lease = ML::Metal::ProcessLease.acquire
begin
  ArmTiles.run(mode, codec, model, dest, ARGV)
ensure
  lease.close
end
