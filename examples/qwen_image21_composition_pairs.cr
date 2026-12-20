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

  def background(setting : Int32, family : String = "legacy")
    pixels = Array(UInt8).new(SIDE * SIDE * 4, 255_u8)
    flat = family == "legacy" ? setting < 3 : setting % 2 == 0
    SIDE.times do |y|
      SIDE.times do |x|
        i = 4 * (y * SIDE + x)
        grain = if flat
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
  def object(setting : Int32, a : Bool, left : Int32, cy : Int32, family : String = "legacy", move_b : Bool = false, plain : Bool = false, aperture : Bool = false)
    pixels = Array(UInt8).new(SIDE * SIDE * 4, 255_u8)
    mask = Array(Bool).new(SIDE * SIDE, false)
    face = a ? {25.0 + setting * 3, 85.0 + setting * 2, 125.0} : {143.0, 44.0 + setting * 3, 65.0 + setting * 2}
    if family != "legacy"
      tint = setting % 7
      face = a ? {25.0 + tint * 3, 85.0 + tint * 2, 115.0 + (setting % 4) * 5} : {138.0 + (setting % 4) * 4, 44.0 + tint * 3, 65.0 + tint * 2}
    end
    metal = a ? {228.0, 180.0, 65.0} : {232.0, 190.0, 139.0}
    metal = {228.0 + setting % 4, 187.0 + setting % 5, 136.0 + setting % 3} if move_b
    gem = a ? {54.0, 231.0, 156.0} : {91.0, 111.0, 246.0}
    (-34..34).each do |dy|
      (0..47).each do |dx|
        x, y = left + dx, cy + dy
        raise "Clipped object" unless 0 <= x < SIDE && 0 <= y < SIDE
        # Reflect the pendant so its long, straight side faces its partner.
        u = a ? dx : 47 - dx
        v = dy
        outer = if family == "novel"
                  ((u - 24.0) / 24.0).abs**3 + (v / 33.0).abs**3
                elsif family == "fit"
                  ((u - 25.0) / (25.0 + (setting % 3) * 0.35))**2 + (v / 34.0)**2
                else
                  ((u - 25.0) / 25.0)**2 + (v / 34.0)**2
                end
        inside = outer <= 1.0 || (u >= 30 && v.abs <= 20)
        next unless inside
        hole = if family == "novel"
                 (u - 13)**2 + (v - 6)**2
               else
                 (u - 15)**2 + v**2
               end
        next if hole < 25
        idx = y * SIDE + x
        mask[idx] = true
        i = idx * 4
        rim = outer > 0.84 || hole < 49 || u == 47
        phase = setting * 0.81 + (a ? 0.2 : 1.7)
        phase += 0.37 * (setting % 7) if family != "legacy"
        grain = 7 * Math.sin(u * 0.72 + v * 0.31 + phase) +
                4 * Math.cos(v * 0.91 - u * 0.23 + phase)
        mark = ((u - 33).abs + (v + 10).abs <= 5) ||
               ((u - 34)**2 + (v - 8)**2 <= 16) ||
               (u >= 25 && u <= 27 && v.abs <= 13 && (v + setting) % 5 < 2)
        if family == "novel"
          mark = ((u - 32).abs + (v - 3).abs <= 6) ||
                 (u >= 24 && u <= 27 && v.abs <= 17 && (v + setting) % 4 == 0)
        elsif family == "fit"
          mark = ((u - 32 - setting % 3).abs + (v + 10 - setting % 5).abs <= 5) ||
                 ((u - 34)**2 + (v - 8 + setting % 4)**2 <= 16) ||
                 (u >= 25 && u <= 27 && v.abs <= 13 && (v + setting) % 5 < 2)
        end
        if move_b
          diamond = (u - 31 - setting % 3).abs + (v - setting % 6).abs <= 5
          stripe = u >= 25 && u <= 27 && v.abs <= 13 && (v + setting) % 5 < 2
          mark = plain ? (stripe && !diamond) : (diamond || stripe)
        elsif plain && !a && family == "novel"
          diamond = (u - 32).abs + (v - 3).abs <= 6
          mark = !diamond && u >= 24 && u <= 27 && v.abs <= 17 && (v + setting) % 4 == 0
        end
        if aperture && !a
          diamond = (u - 32).abs + (v - 3).abs <= 6
          stripe = u >= 25 && u <= 27 && v.abs <= 13 && (v + setting) % 5 < 2
          mark = plain ? (stripe && !diamond) : (diamond || stripe)
        end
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

  def generate_move(root : String, train : Bool)
    raise "Output already exists: #{root}" if File.exists?(root)
    frames = File.join(root, "frames")
    masks = File.join(root, "masks")
    Dir.mkdir_p(frames)
    Dir.mkdir_p(masks)
    rows = [] of NamedTuple(key: String, ax: Int32, ay: Int32, bx: Int32, by: Int32, dx: Int32, background: String)
    (train ? 64 : 8).times do |i|
      s = train ? i % 32 : i % 4
      shifted = i >= (train ? 32 : 4)
      family = train ? "fit" : "novel"
      key = train ? "f%02d" % i : (shifted ? "t%02d" : "n%02d") % s
      ax = 12 + s * 7 % 19
      ay = 91 + s * 11 % 25 - 12 + (shifted ? (train ? 32 : 48) : 0)
      by = ay + s * 5 % 15 - 7
      bx = ax + 26
      dx = -64
      start_x = bx - dx
      bg = background(s, family)
      a = object(s, true, ax, ay, family)
      b = object(s, false, bx, by, family, train)
      bp = object(s, false, bx, by, family, train, true)
      b0 = object(s, false, start_x, by, family, train)
      b0p = object(s, false, start_x, by, family, train, true)
      mark = Array(Bool).new(SIDE * SIDE, false)
      (-34..34).each do |v|
        (0..47).each do |local_x|
          u = 47 - local_x
          diamond = train ? (u - 31 - s % 3).abs + (v - s % 6).abs <= 5 : (u - 32).abs + (v - 3).abs <= 6
          next unless diamond
          p = (by + v) * SIDE + bx + local_x
          raise "Diamond outside B" unless b.mask[p]
          mark[p] = true
          raise "Diamond exposed in A-front" unless a.mask[p]
        end
      end
      raise "Unexpected diamond size" unless mark.count(true) == (train ? 61 : 85)
      differences = 0
      b.mask.each_index do |p|
        different = (0...3).any? { |ch| b.pixels[p * 4 + ch] != bp.pixels[p * 4 + ch] }
        raise "Unexpected plain difference at #{p % SIDE},#{p // SIDE}: #{different} != #{mark[p]}" unless different == mark[p]
        differences += 1 if different
        next unless b.mask[p]
        q = p + 64
        raise "Translation clipped" unless p % SIDE + 64 < SIDE && b0.mask[q]
        3.times { |ch| raise "Translation changed material" unless b.pixels[p * 4 + ch] == b0.pixels[q * 4 + ch] }
      end
      raise "Unexpected difference count" unless differences == mark.count(true)
      ab = composite(bg, b, a)
      raise "A-front changed" unless ab == composite(bg, bp, a)
      images = {
        "bg" => bg, "a" => composite(bg, nil, a),
        "b0" => composite(bg, nil, b0), "b0plain" => composite(bg, nil, b0p),
        "ab" => ab, "ba" => composite(bg, a, b),
        "baplain" => composite(bg, a, bp), "start" => composite(bg, a, b0),
      }
      images.each { |name, pixels| write("#{frames}/#{key}_#{name}.png", pixels) }
      {"a" => a.mask, "b0" => b0.mask, "mark" => mark}.each do |name, mask|
        write("#{masks}/#{key}_#{name}.png", mask_pixels(mask))
      end
      rows << {key: key, ax: ax, ay: ay, bx: bx, by: by, dx: dx, background: s % 2 == 0 ? "flat" : "texture"}
    end
    File.write(File.join(root, "rows.json"), rows.to_pretty_json)
  end

  def mixed_images(frames : String, masks : String, key : String, s : Int32,
                   ax : Int32, ay : Int32, bx : Int32, by : Int32,
                   dx : Int32, dy : Int32, bg : Array(UInt8), family : String, aperture : Bool)
    start_x, start_y = bx - dx, by - dy
    raise "Insufficient source gap" unless start_x - (ax + 48) >= 15
    a = object(s, true, ax, ay, family)
    b = object(s, false, bx, by, family, false, false, aperture)
    bp = object(s, false, bx, by, family, false, true, aperture)
    b0 = object(s, false, start_x, start_y, family, false, false, aperture)
    b0p = object(s, false, start_x, start_y, family, false, true, aperture)
    if aperture
      # Both pierced holes must remain visible in either stacking order.
      [{ax, ay, true, b.mask}, {bx, by, false, a.mask}].each do |(left, center, is_a, other)|
        count = 0
        (-5..5).each do |v|
          (-5..5).each do |du|
            next unless du * du + v * v < 25
            u = (family == "novel" ? 13 : 15) + du
            x = left + (is_a ? u : 47 - u)
            y = center + v + (family == "novel" ? 6 : 0)
            raise "Hole covered by partner" if other[y * SIDE + x]
            count += 1
          end
        end
        raise "Unexpected hole size" unless count == 69
      end
    end
    mark = Array(Bool).new(SIDE * SIDE, false)
    (-34..34).each do |v|
      (0..47).each do |local_x|
        u = 47 - local_x
        next unless (u - 32).abs + (v - 3).abs <= 6
        p = (by + v) * SIDE + bx + local_x
        raise "Diamond outside B or exposed in A-front" unless b.mask[p] && a.mask[p]
        mark[p] = true
      end
    end
    raise "Unexpected diamond size" unless mark.count(true) == 85
    b.mask.each_index do |p|
      different = (0...3).any? { |ch| b.pixels[p * 4 + ch] != bp.pixels[p * 4 + ch] }
      raise "Unexpected plain difference" unless different == mark[p]
      next unless b.mask[p]
      x, y = p % SIDE - dx, p // SIDE - dy
      raise "Translation clipped" unless 0 <= x < SIDE && 0 <= y < SIDE
      q = y * SIDE + x
      raise "Source overlaps A or lacks translated B" unless !a.mask[q] && b0.mask[q] && b0p.mask[q]
      3.times do |ch|
        raise "Translation changed material" unless b.pixels[p * 4 + ch] == b0.pixels[q * 4 + ch] &&
                                                    bp.pixels[p * 4 + ch] == b0p.pixels[q * 4 + ch]
      end
    end
    ab = composite(bg, b, a)
    raise "A-front changed" unless ab == composite(bg, bp, a)
    images = {
      "bg" => bg, "a" => composite(bg, nil, a),
      "b0" => composite(bg, nil, b0), "b0plain" => composite(bg, nil, b0p),
      "ab" => ab, "ba" => composite(bg, a, b),
      "baplain" => composite(bg, a, bp), "start" => composite(bg, a, b0),
    }
    images.each { |name, pixels| write("#{frames}/#{key}_#{name}.png", pixels) }
    {"a" => a.mask, "b0" => b0.mask, "mark" => mark}.each do |name, mask|
      write("#{masks}/#{key}_#{name}.png", mask_pixels(mask))
    end
  end

  def generate_mixed_test(root : String)
    raise "Output already exists: #{root}" if File.exists?(root)
    frames = File.join(root, "frames")
    masks = File.join(root, "masks")
    Dir.mkdir_p(frames)
    Dir.mkdir_p(masks)
    rows = [] of NamedTuple(key: String, ax: Int32, ay: Int32, bx: Int32, by: Int32, background: String, dx: Int32, dy: Int32)
    8.times do |i|
      s = 40 + i
      key = "m%02d" % i
      ax = 12 + i * 7 % 16
      ay = 76 + i * 13 % 45
      bx = ax + 20 + i * 3 % 6
      by = ay + (i % 2 == 0 ? -1 : 1) * (4 + i % 3)
      dx = i < 4 ? -48 : -80
      dy = i % 4 < 2 ? -16 : 16
      mixed_images(frames, masks, key, s, ax, ay, bx, by, dx, dy, background(s, "novel"), "novel", false)
      rows << {key: key, ax: ax, ay: ay, bx: bx, by: by, background: i % 2 == 0 ? "flat" : "texture", dx: dx, dy: dy}
    end
    File.write(File.join(root, "rows.json"), rows.to_pretty_json)
  end

  def aperture_background(setting : Int32, kind : String)
    pixels = Array(UInt8).new(SIDE * SIDE * 4, 255_u8)
    base = case kind
           when "dark"  then {34.0 + setting % 9, 43.0 + setting % 7, 56.0 + setting % 8}
           when "light" then {201.0 + setting % 8, 211.0 + setting % 7, 222.0 + setting % 6}
           else              {99.0 + setting % 13, 114.0 + setting % 9, 127.0 + setting % 11}
           end
    SIDE.times do |y|
      SIDE.times do |x|
        texture = if kind == "pattern"
                    20.0 * Math.sin(x * 0.13 + y * 0.21 + setting * 0.71) +
                      12.0 * Math.cos(x * 0.31 - y * 0.09 + setting)
                  else
                    2.0 * Math.sin(x * 0.09 + y * 0.12 + setting)
                  end
        3.times do |ch|
          pixels[(y * SIDE + x) * 4 + ch] = byte(base[ch] + texture)
        end
      end
    end
    pixels
  end

  def generate_aperture(root : String, train : Bool)
    raise "Output already exists: #{root}" if File.exists?(root)
    frames = File.join(root, "frames")
    masks = File.join(root, "masks")
    Dir.mkdir_p(frames)
    Dir.mkdir_p(masks)
    rows = [] of NamedTuple(key: String, ax: Int32, ay: Int32, bx: Int32, by: Int32, background: String, dx: Int32, dy: Int32)
    (train ? 32 : 4).times do |design|
      s = train ? 100 + design : 200 + design
      family = train && design % 2 == 0 ? "fit" : "novel"
      ax = train ? 8 + design % 8 * 2 : 27 + design
      ay = train ? 75 + design * 11 % 43 : 83 + design * 7
      bx = ax + 20 + design * 3 % 6
      by = ay + (design % 2 == 0 ? -1 : 1) * (3 + design % 4)
      dx = design % 4 < 2 ? -48 : -80
      dy = design % 2 == 0 ? (train ? -16 : -32) : (train ? 16 : 32)
      kinds = if train
                design % 3 == 0 ? ["dark", "light"] : design % 3 == 1 ? ["dark", "pattern"] : ["light", "pattern"]
              else
                ["dark", "light", "pattern"]
              end
      kinds.each_with_index do |kind, j|
        index = design * kinds.size + j
        key = train ? "r%02d" % index : "h%02d" % index
        bg = aperture_background(s + j * 17, kind)
        mixed_images(frames, masks, key, s, ax, ay, bx, by, dx, dy, bg, family, true)
        rows << {key: key, ax: ax, ay: ay, bx: bx, by: by, background: kind, dx: dx, dy: dy}
      end
    end
    File.write(File.join(root, "rows.json"), rows.to_pretty_json)
  end

  def generate(root : String, mode : String)
    raise "Output already exists: #{root}" if File.exists?(root)
    Dir.mkdir_p(File.join(root, "frames"))
    Dir.mkdir_p(File.join(root, "masks"))
    rows = [] of NamedTuple(key: String, setting: Int32, regime: String, background: String, gap: Int32)
    family = mode == "shifted" ? "novel" : mode.in?("fit", "novel") ? mode : "legacy"
    count = family == "fit" ? 32 : family == "novel" ? 4 : 6
    count.times do |s|
      bg = background(s, family)
      ax = family == "legacy" ? 20 + s % 3 : 12 + (s * 7 % 19)
      ay = family == "legacy" ? 92 + (s * 7 % 13) - 6 : 91 + (s * 11 % 25) - 12
      ay += 48 if mode == "shifted"
      by = family == "legacy" ? ay + (s * 3 % 9) - 4 : ay + (s * 5 % 15) - 7
      a = object(s, true, ax, ay, family)
      gaps = mode == "aligned" ? [{"far", 48}, {"touch", 0}, {"overlap", -16}] : [{"far", 56}, {"touch", 0}, {"overlap", -22}]
      gaps.each do |(regime, gap)|
        prefix = case mode
                 when "fit"     then "f%02d" % s
                 when "novel"   then "n%02d" % s
                 when "shifted" then "t%02d" % s
                 else                "s#{s}"
                 end
        key = "#{prefix}_#{regime}"
        b = object(s, false, ax + 48 + gap, by, family)
        shared = a.mask.each_index.count { |p| a.mask[p] && b.mask[p] }
        raise "Unexpected intersection" unless gap < 0 ? shared > 0 : shared == 0
        frames = File.join(root, "frames")
        masks = File.join(root, "masks")
        write("#{frames}/#{key}_bg.png", bg)
        write("#{frames}/#{key}_a.png", composite(bg, nil, a))
        write("#{frames}/#{key}_b.png", composite(bg, nil, b))
        write("#{frames}/#{key}_ab.png", composite(bg, b, a))
        if gap < 0 && family == "legacy"
          write("#{frames}/#{key}_ba.png", composite(bg, a, b))
          write("#{frames}/#{key}_bcut.png", composite(bg, nil, b, a))
          write("#{frames}/#{key}_acut.png", composite(bg, nil, a, b))
        end
        write("#{masks}/#{key}_a.png", mask_pixels(a.mask))
        write("#{masks}/#{key}_b.png", mask_pixels(b.mask))
        flat = family == "legacy" ? s < 3 : s % 2 == 0
        rows << {key: key, setting: s, regime: regime, background: flat ? "flat" : "texture", gap: gap}
      end
    end
    File.write(File.join(root, "rows.json"), rows.to_pretty_json)
  end
end

abort "usage: composition_pairs fixture|aligned|fit|novel|shifted|move_train|move_test|mixed_test|aperture_train|aperture_test NEW_DIRECTORY" unless ARGV.size == 2 && ARGV[0].in?("fixture", "aligned", "fit", "novel", "shifted", "move_train", "move_test", "mixed_test", "aperture_train", "aperture_test")
if ARGV[0].in?("aperture_train", "aperture_test")
  CompositionPairs.generate_aperture(File.expand_path(ARGV[1]), ARGV[0] == "aperture_train")
elsif ARGV[0] == "mixed_test"
  CompositionPairs.generate_mixed_test(File.expand_path(ARGV[1]))
elsif ARGV[0].in?("move_train", "move_test")
  CompositionPairs.generate_move(File.expand_path(ARGV[1]), ARGV[0] == "move_train")
else
  CompositionPairs.generate(File.expand_path(ARGV[1]), ARGV[0])
end
