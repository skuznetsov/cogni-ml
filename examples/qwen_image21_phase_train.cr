# Independent procedural calibration. Each identity is rendered at several
# phases, so all within-axis ordered pairs can supervise one translation.
require "json"
require "../src/ml/models/ideogram46/metal/vae_decode"
require "../src/ml/core/png"

module PhaseCalibration
  extend self
  alias Color = Tuple(Int32, Int32, Int32)
  record Inlay, x : Float64, y : Float64, r : Float64, kind : Int32, color : Color
  record Tile, x : Int32, y : Int32, w : Int32, h : Int32, radius : Int32,
    base : Color, rim : Color, dots : Array(Inlay), frequency : Float64,
    vertical : Bool, offset : Float64

  def tile(rng, x, y)
    w, h = rng.rand(15..23), rng.rand(14..22)
    base = {rng.rand(10..68), rng.rand(24..90), rng.rand(30..108)}
    rim = {rng.rand(175..255), rng.rand(125..245), rng.rand(44..168)}
    dots = Array(Inlay).new(rng.rand(3..6)) do |i|
      color = case rng.rand(4)
              when 0 then {rng.rand(172..255), rng.rand(10..96), rng.rand(16..123)}
              when 1 then {rng.rand(16..98), rng.rand(164..255), rng.rand(20..120)}
              when 2 then {rng.rand(10..118), rng.rand(24..115), rng.rand(184..255)}
              else        {rng.rand(100..255), rng.rand(100..255), rng.rand(100..255)}
              end
      Inlay.new(rng.rand(-w + 6..w - 6).to_f, rng.rand(-h + 6..h - 6).to_f,
        rng.rand(2.0..7.3), rng.rand(0..3), color)
    end
    Tile.new(x, y, w, h, rng.rand(2..12), base, rim, dots, rng.rand(0.6..2.5),
      rng.next_bool, rng.rand(-3.0..3.0))
  end

  def render(tiles, background, dx, dy)
    pixels = Array(UInt8).new(192*192*3) { |i| background[i % 3].to_u8 }
    tiles.each do |t|
      (-t.h..t.h).each do |j|
        (-t.w..t.w).each do |i|
          x, y = t.x + dx + i, t.y + dy + j
          next unless 0 <= x < 192 && 0 <= y < 192
          u, v = i + 0.5, j + 0.5
          a, b = u.abs - t.w + t.radius, v.abs - t.h + t.radius
          d = Math.sqrt(Math.max(0.0, a)**2 + Math.max(0.0, b)**2) + Math.min(0.0, Math.max(a, b)) - t.radius
          next if d >= 0.5
          coverage = (0.5 - d).clamp(0.0, 1.0)
          along, across = t.vertical ? {v, u + t.w} : {u, v + t.h}
          hatch = (0.5 + 0.5*Math.cos(along*t.frequency + t.offset))*(1.6 - (across - 4.5).abs).clamp(0.0, 1.0)
          edge = Math.max((d + 2.25).clamp(0.0, 1.0), hatch)
          ink = StaticArray(Float64, 3).new { |c| t.rim[c]*edge + t.base[c]*(1 - edge) }
          t.dots.each do |spot|
            sx, sy = (u - spot.x).abs, (v - spot.y).abs
            dist = case spot.kind
                   when 0 then Math.max(sx, sy)
                   when 1 then (sx + sy)*0.82
                   when 2 then Math.sqrt(sx*sx + sy*sy*1.65)
                   else        Math.sqrt(sx*sx + sy*sy)
                   end
            weight = (spot.r + 0.5 - dist).clamp(0.0, 1.0)
            border = (spot.r + 1.8 - dist).clamp(0.0, 1.0)
            next if border <= 0
            3.times do |c|
              ink[c] = ink[c]*(1 - border) + border*(t.rim[c]*(1 - weight) + spot.color[c]*weight)
            end
          end
          3.times { |c| pixels[(y*192 + x)*3 + c] = (coverage*ink[c] + (1 - coverage)*background[c]).round.clamp(0, 255).to_u8 }
        end
      end
    end
    pixels
  end

  def generate(root)
    Dir.mkdir(root)
    rng = Random.new(817230)
    rows = [] of NamedTuple(key: String, split: String, identity: Int32, x: Int32, y: Int32)
    80.times do |i|
      split = i < 72 ? "train" : "val"
      tiles = [] of Tile
      3.times do |j|
        3.times do |k|
          next if rng.rand(5) == 0
          tiles << tile(rng, 29 + 58*k + rng.rand(-5..5), 29 + 58*j + rng.rand(-5..5))
        end
      end
      # Some identities contain fewer neighbors around a centered tile.
      if i % 5 == 0
        tiles = [tile(rng, rng.rand(67..103), rng.rand(66..105))]
      end
      bg = i.even? ? {178, 122, 83} : {rng.rand(128..201), rng.rand(100..173), rng.rand(64..154)}
      phases = [{0, 0}]
      2.times do |axis|
        # Four bands include tiny, middle and near-full-cell shifts.
        {1..3, 4..7, 8..11, 12..15}.each do |band|
          shift = rng.rand(band)
          phases << (axis == 0 ? {shift, 0} : {0, shift})
        end
      end
      phases.each_with_index do |phase, j|
        key = "c%03d_%d" % {i, j}
        dx, dy = phase
        rows << {key: key, split: split, identity: i, x: dx, y: dy}
        ML::PNG.write("#{root}/#{key}.png", render(tiles, bg, dx, dy), 192, 192)
      end
    end
    File.write("#{root}/calibration.json", rows.to_json)
  end
end

# Measure the pinned channel-specific transform at two means. This exposes
# the decoder's 8 px lattice without copying normalization tables to Python.
if ARGV == ["--ideogram-affine"]
  endpoints = [0_f32, 1_f32].map do |mean|
    moments = Array.new(24*24*64, mean)
    ML::Ideogram46::Metal::VaeDecode::Latent.pack_decoder(moments, 12, 12).first(128)
  end
  puts endpoints.to_json
else
  abort "usage: phase_train NEW_DIRECTORY|--ideogram-affine" unless ARGV.size == 1
  PhaseCalibration.generate(ARGV[0])
end
