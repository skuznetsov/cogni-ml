# Cached Qwen feature rendering for interactive scene drafts.
require "json"
require "../src/ml/metal/autorelease_pool"
require "../src/ml/core/png"
require "../src/ml/models/qwen_image21/studio/scene_cutout_decoder"

class ML::QwenImage21::Metal::VaeDecode::Decoder
  def draft_pixels(features : ML::Tensor)
    ML::QwenImage21::Metal::VaeDecode::Pixels.rgba8(project_activated(features, 12, 12), 192, 192)
  end
end

module DraftRender
  extend self
  N     = 192
  C     = 144
  COUNT = N * N * C
  SHAPE = ML::Shape.new(1, N, N, C)

  def read_floats(path : String, count : Int32)
    raise "invalid size for #{path}" unless File.size(path) == count * 4
    values = Array.new(count, 0_f32)
    File.open(path, "rb") { |f| f.read_fully(Bytes.new(values.to_unsafe.as(UInt8*), count * 4)) }
    values
  end

  def warp(source : Array(Float32), coords : Array(Float32), output : Array(Float32), dirty : Array(Int32))
    src, dst, map = source.to_unsafe, output.to_unsafe, coords.to_unsafe
    # Restore every row modified by the previous map before applying this map.
    dirty.each do |p|
      (dst + p*C).copy_from(src + p*C, C)
    end
    dirty.clear
    (N*N).times do |p|
      x, y = map[2*p], map[2*p + 1]
      raise "off-tile sample" unless 0 <= x <= N - 1 && 0 <= y <= N - 1
      next if x == p % N && y == p // N
      dirty << p
      x0, y0 = x.to_i, y.to_i
      dx, dy = x - x0, y - y0
      a = (y0*N + x0)*C
      b = a + (x0 == N - 1 ? 0 : C)
      step = y0 == N - 1 ? 0 : N*C
      target = p*C
      C.times do |k|
        top = src[a + k]*(1_f32 - dx) + src[b + k]*dx
        bottom = src[a + step + k]*(1_f32 - dx) + src[b + step + k]*dx
        dst[target + k] = top*(1_f32 - dy) + bottom*dy
      end
    end
    output
  end

  def crop(pixels : Array(UInt8), pivot : JSON::Any)
    xy = pivot.as_a
    raise "invalid pivot" unless xy.size == 2
    cx, cy = xy[0].as_i, xy[1].as_i
    result = Array(UInt8).new(256*256*4, 0_u8)
    256.times do |y|
      256.times do |x|
        sx = (cx - 32 + (x + 0.5) / 4 - 0.5).clamp(0.0, 191.0)
        sy = (cy - 32 + (y + 0.5) / 4 - 0.5).clamp(0.0, 191.0)
        ix, iy = sx.to_i, sy.to_i
        dx, dy = sx - ix, sy - iy
        a = (iy*N + ix)*4
        b = (iy*N + Math.min(ix + 1, N - 1))*4
        step = iy == N - 1 ? 0 : N*4
        4.times do |k|
          top = pixels[a + k]*(1 - dx) + pixels[b + k]*dx
          bottom = pixels[a + step + k]*(1 - dx) + pixels[b + step + k]*dx
          result[(y*256 + x)*4 + k] = (top*(1 - dy) + bottom*dy).round.to_u8
        end
      end
    end
    result
  end

  def run(model : String, cache : String)
    decoder = ML::QwenImage21::Metal::VaeDecode::Decoder.new(model)
    current = ""
    source = Array(Float32).new
    scratch = Array(Float32).new(COUNT, 0_f32)
    dirty = [] of Int32
    STDIN.each_line do |line|
      begin
        req = JSON.parse(line)
        id = req["id"].as_s
        raise "invalid id" unless /\A[a-zA-Z0-9_]+\z/.matches?(id)
        load_ms = 0.0
        if current != id
          t = Time.monotonic
          loaded = read_floats(File.join(cache, "features", "qwen", "#{id}.f32"), COUNT)
          raise "nonfinite features" unless loaded.all?(&.finite?)
          source = loaded
          scratch = source.dup
          dirty.clear
          current = id
          load_ms = (Time.monotonic - t).total_milliseconds
        end
        coords = req["map"]?.try(&.as_s?).try { |path| read_floats(path, N*N*2) }
        pixels = [] of UInt8
        t = Time.monotonic
        ML::Metal::AutoreleasePool.with_pool do
          samples = coords ? warp(source, coords, scratch, dirty) : source
          pixels = decoder.draft_pixels(ML::Tensor.from_array(samples, SHAPE).to_gpu)
        end
        ms = (Time.monotonic - t).total_milliseconds
        if destination = req["out"]?.try(&.as_s?)
          ML::PNG.write(destination, pixels, N, N, alpha: true)
        end
        if destination = req["crop"]?.try(&.as_s?)
          ML::PNG.write(destination, crop(pixels, req["pivot"]), 256, 256, alpha: true)
        end
        puts({ok: true, ms: ms, load_ms: load_ms}.to_json)
      rescue ex
        puts({ok: false, error: ex.message}.to_json)
      end
    end
  end
end

STDOUT.sync = true
abort "usage: render WEIGHTS CACHE" unless ARGV.size == 2
endian = 1_u32
abort "little endian required" unless pointerof(endian).as(UInt8*).value == 1
lease = ML::Metal::ProcessLease.acquire
begin
  DraftRender.run(ARGV[0], ARGV[1])
ensure
  lease.close
end
