# Analytic held-out transfer fixtures. No model or GPU is used.
# Translation rows hold shape and material fixed across two starting phases.
# This is a flat-background, integer-motion test, with no occlusion or shadows.
# The optional 90-degree control rotates around an integer pixel boundary and
# uses exact pixel-center coordinates. It is excluded from translation rows.
# Generate inputs and oracle separately so target pixels stay out of inference.
require "json"
require "../src/ml/core/png"

module PhaseTransfer
  extend self
  SIDE = 192
  record Pose, x : Int32, y : Int32
  record Case, key : String, shape : Int32, a : Pose, b : Pose, rotation : Int32 do
    def row
      {key: key, split: "test", group: "transfer", dx: b.x - a.x, dy: b.y - a.y,
       a: {x: a.x, y: a.y, z: 70}, b: {x: b.x, y: b.y, z: 70},
       shape: shape, rotation: rotation}
    end
  end

  def cases
    rows = [] of Case
    2.times do |shape|
      [Pose.new(58, 65), Pose.new(105, 107)].each_with_index do |a, pos|
        [{3, 0}, {19, 0}, {0, 11}, {-7, -11}].each_with_index do |(dx, dy), shift|
          rows << Case.new("tr_s#{shape}_p#{pos}_d#{shift}", shape, a, Pose.new(a.x + dx, a.y + dy), 0)
        end
      end
    end
    rows
  end

  # Signed distance to a polygon, with even-odd interior classification.
  def polygon(x : Float64, y : Float64, vertices : Array(Tuple(Float64, Float64)))
    inside = false
    best = Float64::MAX
    vertices.size.times do |i|
      ax, ay = vertices[i]
      bx, by = vertices[(i + 1) % vertices.size]
      ex, ey = bx - ax, by - ay
      t = (((x - ax)*ex + (y - ay)*ey)/(ex*ex + ey*ey)).clamp(0.0, 1.0)
      best = Math.min(best, Math.sqrt((x - ax - t*ex)**2 + (y - ay - t*ey)**2))
      inside = !inside if (ay > y) != (by > y) && x < (bx - ax)*(y - ay)/(by - ay) + ax
    end
    inside ? -best : best
  end

  SHAPES = [
    [{-25.0, -18.0}, {-8.0, -20.0}, {13.0, -20.0}, {29.0, -17.0},
     {26.0, 4.0}, {13.0, 6.0}, {8.0, 19.0}, {-12.0, 19.0}, {-25.0, 18.0}],
    [{-25.0, -19.0}, {4.0, -19.0}, {10.0, -13.0}, {29.0, -20.0},
     {29.0, -3.0}, {15.0, 2.0}, {20.0, 16.0}, {-4.0, 20.0}, {-25.0, 18.0}],
  ]

  def byte(x)
    x.round.clamp(0, 255).to_u8
  end

  def render(c : Case, p : Pose, rotation : Int32)
    image = Array(UInt8).new(SIDE*SIDE*3, 0_u8)
    mask = image.dup
    marks = image.dup
    bg = {178.0, 122.0, 83.0}
    gold = {235.0, 183.0, 91.0}
    gems = [{239.0, 34.0, 57.0}, {29.0, 225.0, 85.0}, {51.0, 96.0, 250.0}]
    SIDE.times do |y|
      SIDE.times do |x|
        u, v = x + 0.5 - p.x, y + 0.5 - p.y
        u, v = v, -u if rotation == 90
        idx = (y*SIDE + x)*3
        d = polygon(u, v, SHAPES[c.shape])
        # The pierced hole is part of the held-out outline.
        d = Math.max(d, 3.1 - Math.sqrt((u - 23)**2 + (v + 10)**2))
        alpha = (0.5 - d).clamp(0.0, 1.0)
        mask[idx + 2] = byte(255*alpha)
        face = c.shape == 0 ? {34.0, 76.0, 79.0} : {75.0, 44.0, 77.0}
        # Two different analytic textures, attached to the object coordinates.
        grain = c.shape == 0 ? 4*Math.sin(1.2*u + 0.35*v) : 5*Math.cos(0.8*v + 0.035*u*u)
        rim = Math.max((2.3 + d).clamp(0.0, 1.0),
          (1.5 - (u + 20).abs).clamp(0.0, 1.0)*(v.abs < 13 ? 1.0 : 0.0))
        distances = {
          Math.sqrt((u + 10)**2 + (v + 8)**2) - 5.0,
          Math.max((u - 6).abs*0.86 - (v + 15)*0.55, v + 2),
          ((u + 3).abs + (v - 8).abs - 6.0)*0.7071,
        }
        colors = StaticArray(Float64, 3).new { |ch| (face[ch] + grain)*(1 - rim) + gold[ch]*rim }
        distances.each_with_index do |dist, ch|
          cover = (0.5 - dist).clamp(0.0, 1.0)
          next if cover <= 0
          marks[idx + ch] = byte(255*cover*alpha)
          3.times { |k| colors[k] = colors[k]*(1 - cover) + gems[ch][k]*cover }
        end
        # A two-pixel-wide, 26-pixel-long period-four engraving. Its
        # alternating green/blue response also exposes chroma loss.
        if u >= -21 && u < -19 && v >= -13 && v < 13
          raise "Engraving outside silhouette" unless alpha == 1.0
          carrier = Math.cos(Math::PI * 0.5 * (v - 0.5))
          colors = StaticArray[155.0 + 58.0*carrier, 128.0 + 70.0*carrier, 89.0 - 36.0*carrier]
        end
        3.times { |ch| image[idx + ch] = byte(bg[ch]*(1 - alpha) + colors[ch]*alpha) }
      end
    end
    {image, mask, marks}
  end

  def png(path, pixels)
    ML::PNG.write(path, pixels, SIDE, SIDE)
  end

  def generate(root, oracle, rotation)
    rows = cases
    if rotation
      a = Pose.new(58, 65)
      rows = [Case.new("tr_rotation90", 0, a, Pose.new(69, 76), 90)]
    end
    Dir.mkdir(root)
    if oracle
      %w(oracle masks).each { |d| Dir.mkdir(File.join(root, d)) }
    else
      Dir.mkdir(File.join(root, "frames"))
      File.write(File.join(root, "rows.json"), rows.map(&.row).to_pretty_json)
    end
    rows.each do |c|
      if oracle
        image, mask, marks = render(c, c.b, c.rotation)
        png("#{root}/oracle/#{c.key}_b.png", image)
        png("#{root}/masks/#{c.key}_b.png", mask)
        png("#{root}/masks/#{c.key}_marks.png", marks)
      else
        image, _, _ = render(c, c.a, 0)
        png("#{root}/frames/#{c.key}_a.png", image)
      end
    end
  end
end

abort "usage: phase_transfer inputs|oracle NEW_DIRECTORY [--rotation]" unless (2..3).includes?(ARGV.size) && ARGV[0].in?("inputs", "oracle") && (ARGV.size == 2 || ARGV[2] == "--rotation")
PhaseTransfer.generate(File.expand_path(ARGV[1]), ARGV[0] == "oracle", ARGV.size == 3)
