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

  def indices(path)
    size = File.size(path)
    raise ArgumentError.new("invalid index size #{path}") unless size % 4 == 0
    count = (size // 4).to_i
    raise ArgumentError.new("too many indices") if count > SIZE*SIZE
    values = Array.new(count, 0)
    File.open(path, "rb") do |file|
      file.read_fully(Bytes.new(values.to_unsafe.as(UInt8*), count*4))
    end
    previous = -1
    values.each do |index|
      raise ArgumentError.new("indices must be sorted, unique and in bounds") unless index > previous && index < SIZE*SIZE
      previous = index
    end
    values
  end

  def residual(codec, model, cache, base, dest, delta, frames)
    qwen = codec == "qwen"
    decoder = qwen ? Scene::QD::Decoder.new(model) : Scene::ID::Decoder.new(model)
    width = qwen ? 144 : 128
    shape = ML::Shape.new(1, SIZE, SIZE, width)
    Dir.mkdir_p(dest)
    frames.each do |frame|
      id = frame.rpartition("-")[0]
      source = read(File.join(cache, "features", codec, "#{id}.f32"), SIZE*SIZE*width)
      coords = read(File.join(base, "maps", "192", "#{frame}.f32"), SIZE*SIZE*2)
      samples = warp(source, coords, width)
      positions = indices(File.join(delta, "#{frame}.idx"))
      rows = read(File.join(delta, "#{frame}.f32"), positions.size*width)
      temp = File.join(dest, ".baseline-#{Process.pid}.png")
      begin
        pixels = decoder.project_arm_tile(ML::Tensor.from_array(samples, shape).to_gpu)
        ML::PNG.write(temp, pixels, SIZE, SIZE, alpha: qwen)
        reference = File.join(base, codec, "final", "#{frame}.png")
        raise "baseline PNG mismatch: #{frame}" unless File.read(temp) == File.read(reference)
      ensure
        File.delete(temp) if File.exists?(temp)
      end
      positions.each_with_index do |position, row|
        width.times do |channel|
          offset = position*width + channel
          value = samples[offset] + rows[row*width + channel]
          raise ArgumentError.new("nonfinite corrected feature") unless value.finite?
          samples[offset] = value
        end
      end
      pixels = decoder.project_arm_tile(ML::Tensor.from_array(samples, shape).to_gpu)
      ML::PNG.write(File.join(dest, "#{frame}.png"), pixels, SIZE, SIZE, alpha: qwen)
      GC.collect
      puts "residual #{codec} #{frame} rows=#{positions.size} baseline=matched"
    end
  end
end

STDOUT.sync = true
abort "usage: residual qwen|ideogram WEIGHTS CACHE BASE OUT DELTA_DIR id-angle [...]" if ARGV.size < 7
codec, model, cache, base, dest, delta = ARGV.shift, ARGV.shift, ARGV.shift, ARGV.shift, ARGV.shift, ARGV.shift
abort "unknown codec" unless codec.in?({"qwen", "ideogram"})
abort "invalid or duplicate frame" unless ARGV.uniq.size == ARGV.size && ARGV.all? { |frame| /\A[a-zA-Z0-9_]+-[0-9]+\z/.matches?(frame) }
endian = 1_u32
abort "residual files require little endian host" unless pointerof(endian).as(UInt8*).value == 1
lease = ML::Metal::ProcessLease.acquire
begin
  ArmTiles.residual(codec, model, cache, base, dest, delta, ARGV)
ensure
  lease.close
end
