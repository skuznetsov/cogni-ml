# Controlled opaque composition fixtures for VAE additivity measurements.
require "json"
require "../src/ml/core/png"

module CompositionPairs
  extend self
  SIDE = 192
  record ObjectImage, pixels : Array(UInt8), mask : Array(Bool)

  def byte(x)
    x.round.clamp(0, 255).to_u8
  end

  def background(setting : Int32)
    pixels = Array(UInt8).new(SIDE * SIDE * 4, 255_u8)
    SIDE.times do |y|
      SIDE.times do |x|
        i = 4 * (y * SIDE + x)
        grain = if setting < 3
                  0.0
                else
                  7.0 * Math.sin(x * 0.19 + y * 0.11 + setting) +
                    4.0 * Math.cos(y * 0.37 - x * 0.07)
                end
        {105.0, 111.0, 120.0}.each_with_index do |c, ch|
          pixels[i + ch] = byte(c + grain)
        end
      end
    end
    pixels
  end

  # Local x increases toward A's facing edge and away from B's facing edge.
  # Both silhouettes include a straight contact edge and a pierced aperture.
  def object(setting : Int32, a : Bool, left : Int32, cy : Int32)
    pixels = Array(UInt8).new(SIDE * SIDE * 4, 255_u8)
    mask = Array(Bool).new(SIDE * SIDE, false)
    face = a ? {25.0 + setting * 3, 85.0 + setting * 2, 125.0} : {143.0, 44.0 + setting * 3, 65.0 + setting * 2}
    metal = a ? {228.0, 180.0, 65.0} : {232.0, 190.0, 139.0}
    gem = a ? {54.0, 231.0, 156.0} : {91.0, 111.0, 246.0}
    (-34..34).each do |dy|
      (0..47).each do |dx|
        x, y = left + dx, cy + dy
        raise "Clipped object" unless 0 <= x < SIDE && 0 <= y < SIDE
        # Reflect the pendant so its long, straight side faces its partner.
        u = a ? dx : 47 - dx
        v = dy
        outer = ((u - 25.0) / 25.0)**2 + (v / 34.0)**2
        inside = outer <= 1.0 || (u >= 30 && v.abs <= 20)
        next unless inside
        hole = (u - 15)**2 + v**2
        next if hole < 25
        idx = y * SIDE + x
        mask[idx] = true
        i = idx * 4
        rim = outer > 0.84 || hole < 49 || u == 47
        phase = setting * 0.81 + (a ? 0.2 : 1.7)
        grain = 7 * Math.sin(u * 0.72 + v * 0.31 + phase) +
                4 * Math.cos(v * 0.91 - u * 0.23 + phase)
        mark = ((u - 33).abs + (v + 10).abs <= 5) ||
               ((u - 34)**2 + (v - 8)**2 <= 16) ||
               (u >= 25 && u <= 27 && v.abs <= 13 && (v + setting) % 5 < 2)
        3.times do |ch|
          color = mark ? gem[ch] : rim ? metal[ch] : face[ch] + grain
          pixels[i + ch] = byte(color)
        end
      end
    end
    ObjectImage.new(pixels, mask)
  end

  def composite(bg : Array(UInt8), back : ObjectImage?, front : ObjectImage?, exclude : ObjectImage? = nil)
    result = bg.dup
    [back, front].each do |obj|
      next unless obj
      obj.mask.each_with_index do |on, p|
        next unless on
        next if exclude && exclude.mask[p]
        3.times { |ch| result[p * 4 + ch] = obj.pixels[p * 4 + ch] }
      end
    end
    result
  end

  def mask_pixels(mask : Array(Bool))
    Array(UInt8).new(SIDE * SIDE * 4) do |i|
      i % 4 == 3 || mask[i // 4] ? 255_u8 : 0_u8
    end
  end

  def write(path : String, pixels : Array(UInt8))
    ML::PNG.write(path, pixels, SIDE, SIDE, alpha: true)
  end

  def generate(root : String, aligned : Bool)
    raise "Output already exists: #{root}" if File.exists?(root)
    Dir.mkdir_p(File.join(root, "frames"))
    Dir.mkdir_p(File.join(root, "masks"))
    rows = [] of NamedTuple(key: String, setting: Int32, regime: String, background: String, gap: Int32)
    6.times do |s|
      bg = background(s)
      ax = 20 + s % 3
      ay = 92 + (s * 7 % 13) - 6
      by = ay + (s * 3 % 9) - 4
      a = object(s, true, ax, ay)
      gaps = aligned ? [{"far", 48}, {"touch", 0}, {"overlap", -16}] : [{"far", 56}, {"touch", 0}, {"overlap", -22}]
      gaps.each do |(regime, gap)|
        key = "s#{s}_#{regime}"
        b = object(s, false, ax + 48 + gap, by)
        shared = a.mask.each_index.count { |p| a.mask[p] && b.mask[p] }
        raise "Unexpected intersection" unless gap < 0 ? shared > 0 : shared == 0
        frames = File.join(root, "frames")
        masks = File.join(root, "masks")
        write("#{frames}/#{key}_bg.png", bg)
        write("#{frames}/#{key}_a.png", composite(bg, nil, a))
        write("#{frames}/#{key}_b.png", composite(bg, nil, b))
        write("#{frames}/#{key}_ab.png", composite(bg, b, a))
        if gap < 0
          write("#{frames}/#{key}_ba.png", composite(bg, a, b))
          write("#{frames}/#{key}_bcut.png", composite(bg, nil, b, a))
          write("#{frames}/#{key}_acut.png", composite(bg, nil, a, b))
        end
        write("#{masks}/#{key}_a.png", mask_pixels(a.mask))
        write("#{masks}/#{key}_b.png", mask_pixels(b.mask))
        rows << {key: key, setting: s, regime: regime, background: s < 3 ? "flat" : "texture", gap: gap}
      end
    end
    File.write(File.join(root, "rows.json"), rows.to_pretty_json)
  end
end

abort "usage: composition_pairs fixture|aligned NEW_DIRECTORY" unless ARGV.size == 2 && ARGV[0].in?("fixture", "aligned")
CompositionPairs.generate(File.expand_path(ARGV[1]), ARGV[0] == "aligned")
