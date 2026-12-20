# Fixed, registered bent-arm crops for the offline Qwen refinement experiment.
require "json"
require "../src/ml/core/png_decode"
require "../src/ml/core/png"

abort "usage: wrist_inputs BEND_RESIDUAL_DIR OUT" unless ARGV.size == 2
base, dest = ARGV
view = "ninja21_048"
rig = JSON.parse(File.read(File.join(base, "baseline", "rigs.json")))[view]
ex, ey = rig["elbow"].as_a.map(&.as_i.to_f64)
[45, 90, 120].each do |angle|
  px, py = rig["targets"][angle.to_s].as_a.map(&.as_f)
  len = Math.hypot(px - ex, py - ey)
  dx, dy = (px - ex) / len, (py - ey) / len
  cx, cy = px - 20 * dx - 6, py - 20 * dy - 3
  input = ML::PNG.read_rgba(File.join(base, "corrected", "qwen", "#{view}-#{angle}.png"))
  raise "unexpected source geometry" unless input[:width] == 192 && input[:height] == 192
  src = input[:pixels]
  mask = Bytes.new(256 * 256)
  crop = Array(UInt8).new(256 * 256 * 4, 0_u8)
  # Each window covers 84 source pixels. No generated detail in this resampling.
  mask.size.times do |i|
    y, x = i.divmod(256)
    u, v = (x - 127.5) * (84.0 / 256), (y - 127.5) * (84.0 / 256)
    sx, sy = cx + u, cy + v
    raise "crop outside registered view" unless sx.in?(0.0...191.0) && sy.in?(0.0...191.0)
    ix, iy = sx.floor.to_i, sy.floor.to_i
    rx, ry = sx - ix, sy - iy
    4.times do |ch|
      k = (iy * 192 + ix) * 4 + ch
      a = src[k] * (1 - rx) + src[k + 4] * rx
      b = src[k + 768] * (1 - rx) + src[k + 772] * rx
      crop[i * 4 + ch] = (a * (1 - ry) + b * ry).round.to_u8
    end
    distance = Math.hypot((u * dx + v * dy) / 12.0, (u * dy - v * dx) / 16.0)
    t = ((1 - distance) / 0.30).clamp(0.0, 1.0)
    mask[i] = (255 * t * t * (3 - 2 * t)).round.to_u8
  end
  path = File.join(dest, angle.to_s)
  Dir.mkdir(path)
  ML::PNG.write(File.join(path, "source.png"), crop, 256, 256, alpha: true)
  ML::PNG.write_gray8(File.join(path, "mask.png"), mask, 256, 256)
end
