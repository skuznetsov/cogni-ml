# Deterministic synthetic pose pairs. Train includes targets and masks.
# Test inputs and held-out oracle are generated separately.
require "json"
require "../src/ml/core/png"

module PosePairs
  extend self
  SIDE = 192
  record Pose, x : Int32, y : Int32
  record Pair, identity : Int32, split : String, source : String, key : String,
    a : Pose, b : Pose, rotation : Int32, twin_of : Int32? do
    def row
      {key: key, source: source, identity: identity, split: split,
       dx: b.x - a.x, dy: b.y - a.y, rotation: rotation, twin_of: twin_of,
       a: {x: a.x, y: a.y, z: 70}, b: {x: b.x, y: b.y, z: 70}}
    end
  end

  def pairs(test : Bool, stress : Bool)
    result = [] of Pair
    ids = test ? (72...80) : (0...72)
    ids.each do |id|
      # Counterfactual twins share all geometry, material and pose parameters.
      base = id == 78 ? 72 : id == 79 ? 73 : id
      twin = id == 78 || id == 79 ? base : nil
      a = Pose.new(65 + (base*17 + 9) % 61, 65 + (base*23 + 17) % 61)
      # The primary diagonals differ by a packed token on both axes.
      # Probe distinct subcell phases and opposite-signed axes separately.
      shifts = if stress
                 [{-3, 12, 0}, {14, -6, 0}, {1, -1, 0}, {-5, 14, 90}]
               elsif test
                 [{-7, -11, 0}, {9, 5, 0}, {0, 0, 90}, {11, 11, 90}]
               else
                 [{(id % 2 == 0 ? 1 : -1)*(1 + (id*7 + 3) % 15),
                   (id % 4 < 2 ? 1 : -1)*(1 + (id*11 + 2) % 15), 0},
                  {(id % 2 == 0 ? -1 : 1)*(1 + (id*13 + 4) % 15),
                   (id % 4 < 2 ? -1 : 1)*(1 + (id*3 + 7) % 15), 0},
                  {0, 0, 90}, {1 + (id*3 % 15), (id % 2 == 0 ? -1 : 1)*(1 + id*7 % 15), 90}]
               end
      shifts.each_with_index do |(dx, dy, rot), i|
        source = "p%03d" % id
        result << Pair.new(id, test ? "test" : id < 64 ? "train" : "val",
          source, "#{source}_d#{i}", a, Pose.new(a.x + dx, a.y + dy), rot, twin)
      end
    end
    result
  end

  def byte(x)
    x.round.clamp(0, 255).to_u8
  end

  # All coordinates are pixel centers relative to an integer pose boundary.
  # Geometry is a smooth radial contour with a pierced aperture. Harmonics,
  # dimensions, finish, and mark positions vary independently by identity.
  def render(id : Int32, pose : Pose, rotation : Int32)
    base = id == 78 ? 72 : id == 79 ? 73 : id
    inverted = id == 78 || id == 79
    bg = {178.0, 122.0, 83.0}
    image = Array(UInt8).new(SIDE*SIDE*3) { |i| byte(bg[i % 3]) }
    mask = Array(UInt8).new(SIDE*SIDE*3, 0_u8)
    marks = mask.dup
    rx = 30.0 + (base*7 % 6)
    ry = 28.0 + (base*7 % 5) + (base % 3)*0.5
    phase = base*0.731 + 0.3
    harmonic = 2 + base % 5
    face = {28.0 + (base*13 % 65), 51.0 + (base*19 % 65), 54.0 + (base*29 % 70)}
    metal = {205.0 + base % 30, 150.0 + base % 35, 72.0 + base % 31}
    gems = [{231.0, 38.0, 68.0}, {35.0, 215.0, 91.0}, {56.0, 103.0, 242.0}]
    mx = 3.0 + (base % 5)*0.7
    my = (base % 7 - 3)*1.1
    # Restrict work to the bounding square, including the antialias fringe.
    (-42..42).each do |dy|
      (-42..42).each do |dx|
        x, y = pose.x + dx, pose.y + dy
        next unless 0 <= x < SIDE && 0 <= y < SIDE
        u, v = dx + 0.5, dy + 0.5
        u, v = v, -u if rotation == 90
        idx = (y*SIDE + x)*3
        theta = Math.atan2(v/ry, u/rx)
        radius = Math.sqrt((u/rx)**2 + (v/ry)**2)
        contour = 1.0 + 0.085*Math.cos(harmonic*theta + phase) +
                  0.045*Math.sin(3*theta - phase*0.7)
        d = (radius - contour)*Math.min(rx, ry)
        # Keep a solid rim around the fixed pierced aperture.
        hole_distance = Math.sqrt((u - 23)**2 + (v + 10)**2)
        d = Math.min(d, hole_distance - 6.0)
        d = Math.max(d, 3.1 - hole_distance)
        alpha = (0.5 - d).clamp(0.0, 1.0)
        next if alpha <= 0
        mask[idx + 2] = byte(255*alpha)
        grain = (2.0 + base % 4)*Math.sin((0.55 + (base % 4)*0.18)*u + 0.4*v + phase)
        rim = (2.2 + d).clamp(0.0, 1.0)
        colors = StaticArray(Float64, 3).new { |ch| (face[ch] + grain)*(1 - rim) + metal[ch]*rim }
        distances = {
          Math.sqrt((u - mx - 5)**2 + (v - my + 5)**2) - (3.5 + base % 3),
          ((u - mx).abs + (v - my - 7).abs - (5.0 + base % 3))*0.7071,
          Math.sqrt((u + 1)**2 + (v - my + 2)**2) - 2.6,
        }
        distances.each_with_index do |dist, ch|
          cover = (0.5 - dist).clamp(0.0, 1.0)
          next if cover <= 0
          marks[idx + ch] = byte(255*cover*alpha)
          3.times { |k| colors[k] = colors[k]*(1 - cover) + gems[ch][k]*cover }
        end
        # Fixed engraving support matches the phase-transfer scoring region.
        # Identity changes the carrier phase. Twins invert only its contrast.
        if u >= -21 && u < -19 && v >= -13 && v < 13
          raise "Engraving outside silhouette" unless alpha == 1.0
          carrier = Math.cos(Math::PI * 0.5 * (v - 0.5) + (base % 4)*Math::PI/2)
          carrier = -carrier if inverted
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

  def generate(mode : String, root : String, stress : Bool)
    rows = pairs(mode != "train", stress)
    Dir.mkdir(root)
    if mode != "oracle"
      Dir.mkdir(File.join(root, "frames"))
      File.write(File.join(root, "rows.json"), rows.map(&.row).to_pretty_json)
      rows.each_with_index do |c, i|
        next unless i % 4 == 0
        image, _, _ = render(c.identity, c.a, 0)
        png("#{root}/frames/#{c.source}_a.png", image)
      end
    end
    if mode != "test"
      %w(oracle masks).each { |d| Dir.mkdir(File.join(root, d)) }
      rows.each do |c|
        image, mask, marks = render(c.identity, c.b, c.rotation)
        png("#{root}/oracle/#{c.key}_b.png", image)
        png("#{root}/masks/#{c.key}_b.png", mask)
        png("#{root}/masks/#{c.key}_marks.png", marks)
      end
    end
  end
end

args = ARGV.dup
stress = args.last? == "--stress"
args.pop if stress
abort "usage: pose_pairs train|test|oracle NEW_DIRECTORY [--stress]" unless args.size == 2 && args[0].in?("train", "test", "oracle")
abort "Stress poses are evaluation-only" if stress && args[0] == "train"
PosePairs.generate(args[0], File.expand_path(args[1]), stress)
