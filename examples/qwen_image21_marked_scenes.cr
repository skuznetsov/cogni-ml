# Offline known-geometry fixtures. Produce reference images only after the
# predictions have been frozen. Object colors never enter the feature field.
require "json"
require "../src/ml/core/png"

module MarkedScenes
  extend self
  SIDE = 192
  N    =  13
  record Pose, x : Int32, y : Int32, z : Int32
  record Case, key : String, split : String, group : String, a : Pose, b : Pose,
    sx : Float64, sy : Float64, shape : Int32, phase : Int32 do
    def row
      {key: key, split: split, group: group, dx: b.x - a.x, dy: b.y - a.y,
       dz: b.z - a.z, sx: sx, sy: sy, a: {x: a.x, y: a.y, z: a.z}, b: {x: b.x, y: b.y, z: b.z}, shape: shape, phase: phase}
    end
  end

  def cases(followup)
    cases = [] of Case
    rng = Random.new(741952)
    {"train" => 200, "val" => 20}.each do |split, count|
      count.times do |i|
        a = Pose.new(rng.rand(28..66), rng.rand(28..164), rng.rand(49..91))
        cases << Case.new("%s%03d" % {split, i}, split, "calibration", a, a,
          rng.rand(0.64..1.02), rng.rand(-0.21..0.21), rng.rand(0..3), 0)
      end
    end
    # Cases 0/1 differ only in the assignment of three jewel colors.
    # Offset, height, boundary clipping and visibility vary independently.
    [
      {39, 50, 70, 39, 130, 70, 0.79, 0.06},
      {39, 50, 70, 39, 130, 70, 0.79, 0.06},
      {38, 138, 70, 38, 58, 77, 0.74, -0.09},
      {49, 53, 60, 33, 133, 78, 0.78, 0.11},
      {33, 129, 81, 49, 49, 56, 0.77, -0.12},
      {41, 40, 67, 41, 136, 70, 0.75, 0.14},
      {36, 141, 77, 36, 61, 76, 0.76, 0.16},
      {36, 54, 76, 36, 118, 75, 0.76, -0.12},
      {38, 48, 74, 43, 131, 69, 0.76, -0.07},
      {40, 134, 67, 34, 59, 75, 0.79, 0.14},
      {37, 58, 75, 42, 121, 65, 0.78, 0.10},
      {43, 136, 68, 35, 75, 75, 0.77, 0.07},
    ].each_with_index do |v, i|
      a, b = Pose.new(v[0], v[1], v[2]), Pose.new(v[3], v[4], v[5])
      cases << Case.new("t%02d" % i, "test", i < 8 ? "aligned" : "offgrid", a, b, v[6], v[7], 4, i == 1 ? 1 : 0)
    end
    return cases unless followup
    # New placements reserved for the context follow-up. Reuse the frozen
    # calibration, including its per-site median, from the first series.
    fresh = [] of Case
    [
      {40, 46, 75, 40, 126, 75, 0.73, 0.10},
      {40, 46, 75, 40, 126, 75, 0.73, 0.10},
      {42, 142, 70, 42, 46, 67, 0.80, -0.08},
      {31, 51, 72, 47, 131, 61, 0.81, 0.15},
      {48, 130, 64, 32, 50, 76, 0.74, -0.14},
      {39, 59, 76, 39, 139, 69, 0.77, -0.09},
      {41, 49, 72, 36, 132, 74, 0.76, 0.12},
      {38, 137, 69, 45, 52, 63, 0.81, -0.12},
    ].each_with_index do |v, i|
      a, b = Pose.new(v[0], v[1], v[2]), Pose.new(v[3], v[4], v[5])
      fresh << Case.new("t%02d" % (12 + i), "test", i < 6 ? "aligned" : "offgrid", a, b, v[6], v[7], 4, i == 1 ? 2 : 0)
    end
    fresh
  end

  # Signed outline of a thin suspended plate with a pierced mounting lug.
  def outline(x, y, shape)
    ux = x + 2.0
    h = shape == 4 ? 20.0 : 18.0 + (shape % 3)
    w = shape == 4 ? 24.0 : 22.0 + shape
    qx = ux.abs - (w - 8.0)
    qy = y.abs - (h - 8.0)
    d = Math.sqrt(Math.max(qx, 0.0)**2 + Math.max(qy, 0.0)**2) + Math.min(Math.max(qx, qy), 0.0) - 8.0
    d = Math.max(d, (ux + y - (shape == 4 ? 26.0 : 28.0 + shape))*0.70710678)
    cy = shape == 4 ? -10.0 : -7.0 - 1.5*shape
    lug = Math.sqrt((x - 23.0)**2 + (y - cy)**2)
    Math.max(Math.min(d, lug - 7.0), 3.1 - lug)
  end

  def fixed?(u, v)
    (u - u.clamp(17.0, 81.0))**2 + (v - 94.0)**2 <= 4.0**2
  end

  def slab_blocks?(x, y, dx, dy)
    # Backtrack a ray up to height 20. All lights have dx > 0.
    t0 = Math.max(0.0, (x - 166.0)/dx)
    t1 = Math.min(20.0, (x - 85.0)/dx)
    return false if t1 < t0
    a, b = y - dy*t0, y - dy*t1
    Math.min(a, b) < 158 && Math.max(a, b) >= 28
  end

  def byte(f)
    f.round.clamp(0, 255).to_u8
  end

  # The RGB reference uses a decorative face. Its silhouette and illumination
  # are known, its engraving, jewel colors and positions are withheld.
  def render(c : Case, p : Pose, rgb : Bool, marked : Bool, flat = false)
    feature = Array(Float32).new(96*96*6, 0_f32)
    caster = Array(Float32).new(96*96*2, 0_f32)
    image = Array(UInt8).new(SIDE*SIDE*3, 0_u8)
    clear = image.dup
    mask = image.dup
    marks = image.dup
    fixed = image.dup
    rays = StaticArray(Tuple(Float64, Float64), N).new do |i|
      r = i == 0 ? 0.0 : (i <= 6 ? 0.035 : 0.065)
      phi = (i - 1)*Math::PI/3 + (i > 6 ? Math::PI/6 : 0.0)
      {c.sx + r*Math.cos(phi), c.sy + r*Math.sin(phi)}
    end
    SIDE.times do |j|
      SIDE.times do |i|
        x, y = i + 0.5, j + 0.5
        u, v = x - p.x, y - p.y
        slab = !flat && x >= 85 && x < 166 && y >= 28 && y < 158
        level = slab ? 20.0 : 0.0
        bar = !flat && fixed?(x, y)
        d = outline(u, v, c.shape)
        alpha = bar ? 0.0 : (0.5 - d).clamp(0.0, 1.0)
        bevel = (2.0 + d).clamp(0.0, 1.0)*alpha
        available = cast = face_cast = 0
        rays.each do |ray|
          if flat
            available += 1
            next
          end
          dx, dy = ray
          if alpha > 0 && fixed?(x - dx*(109 - p.z), y - dy*(109 - p.z))
            face_cast += 1
          end
          next if bar || (!slab && slab_blocks?(x, y, dx, dy)) || fixed?(x - dx*(109 - level), y - dy*(109 - level))
          available += 1
          a = u - dx*(p.z - level)
          b = v - dy*(p.z - level)
          cast += 1 if a.abs < 31 && b.abs < 23 && outline(a, b, c.shape) < 0.0
        end
        light = (available - cast)/N
        shadow = (1.0 - alpha)*cast/N
        face_light = 1.0 - face_cast/N
        k = ((j//2)*96 + i//2)*6
        feature[k] += (alpha*0.25).to_f32
        feature[k + 1] += (bevel*0.25).to_f32
        feature[k + 2] += 0.25_f32 if bar
        feature[k + 3] += 0.25_f32 if slab
        feature[k + 4] += (((1.0 - alpha)*light + alpha*face_light)*0.25).to_f32
        feature[k + 5] += ((bar ? 109.0 : level + alpha*(p.z - level))/436.0).to_f32
        caster[(k//6)*2 + (slab ? 0 : 1)] += (shadow*0.25).to_f32
        next unless rgb
        idx = (j*SIDE + i)*3
        mask[idx + (slab ? 0 : 1)] = byte(shadow*255)
        mask[idx + 2] = byte(alpha*255)
        fixed[idx] = 255_u8 if bar
        fixed[idx + 1] = 255_u8 if slab
        if flat
          color = {178.0, 122.0, 83.0}
        elsif slab
          grain = 2.1*Math.sin(x*2.13 + y*1.61) + 1.6*Math.cos(y*3.48 - x*0.93)
          edge = Math.min(Math.min(x - 85, 166 - x), Math.min(y - 28, 158 - y))
          m = 1.0 - 0.13*(1.0 - edge*0.5).clamp(0.0, 1.0)
          color = {194*m + grain, 200*m + grain, 184*m + grain}
        else
          t = x*0.18 + y + 1.6*Math.sin(x*0.043 + Math.sin(y*0.064))
          g = 3.1*Math.sin(t*0.77) + 1.8*Math.sin(t*2.22) + 4.6*Math.cos(t*0.154)
          color = {178 + g, 122 + g, 83 + g}
        end
        face = StaticArray[26.0, 58.0, 66.0]
        if alpha > 0
          gold = {235.0, 183.0, 91.0}
          rim = (2.5 + d).clamp(0.0, 1.0)
          if marked
            # Three different silhouettes and a fine engraving along the left.
            distances = {Math.sqrt((u + 12)**2 + (v + 7)**2) - 5.8,
                         Math.max(v + 1.0, (u - 7.0).abs*0.88 - (v + 14.0)*0.50),
                         ((u + 4.0).abs + (v - 8.0).abs - 7.1)*0.7071}
            accent = (Math.cos((v + 18)*1.65)*0.5 + 0.5)*((1.4 - (u + 20).abs).clamp(0.0, 1.0))
            rim = Math.max(rim, accent)
            distances.each_with_index do |dist, l|
              next if dist > 1.4
              channel = (l + c.phase) % 3
              cover = (0.5 - dist).clamp(0.0, 1.0)
              marks[idx + channel] = byte(255*cover*alpha)
              gem = [{239.0, 34.0, 57.0}, {29.0, 225.0, 85.0}, {51.0, 96.0, 250.0}][channel]
              face = StaticArray(Float64, 3).new { |ch| gold[ch]*(1.0 - cover) + gem[ch]*cover }
              rim = 0.0
            end
          end
          face = StaticArray(Float64, 3).new { |ch| (face[ch]*(1.0 - rim) + gold[ch]*rim)*(0.44 + 0.56*face_light) }
        end
        3.times do |ch|
          material = color[ch]*(1.0 - alpha)
          normal = material*(0.39 + 0.61*available/N) + alpha*face[ch]
          full = normal - material*0.61*cast/N
          if bar
            normal = full = 83.0 + ch*5 + 56.0*Math.exp(-((y - 92.5)**2)/1.9)
          end
          image[idx + ch] = byte(full)
          clear[idx + ch] = byte(normal)
        end
      end
    end
    {feature, image, clear, mask, marks, fixed, caster}
  end

  def png(path, pixels)
    ML::PNG.write(path, pixels, SIDE, SIDE)
  end

  def generate(root, oracle, followup)
    rows = cases(followup)
    if oracle
      %w(oracle masks).each { |dir| Dir.mkdir(File.join(root, dir)) }
    else
      Dir.mkdir(root)
      %w(frames features visibility).each { |dir| Dir.mkdir(File.join(root, dir)) }
      File.write(File.join(root, "rows.json"), rows.map(&.row).to_pretty_json)
    end
    rows.each do |c|
      test = c.split == "test"
      key = c.key
      if oracle
        next unless test
        src = render(c, c.a, true, true)
        dst = render(c, c.b, true, true)
        png("#{root}/oracle/#{key}_b.png", dst[1])
        png("#{root}/oracle/#{key}_clear.png", dst[2])
        png("#{root}/masks/#{key}_a.png", src[3])
        png("#{root}/masks/#{key}_b.png", dst[3])
        png("#{root}/masks/#{key}_marks.png", dst[4])
        png("#{root}/masks/#{key}_fixed.png", dst[5])
      else
        (test ? ["a", "b"] : ["a"]).each do |suffix|
          name = test ? "#{key}_#{suffix}" : key
          data = render(c, suffix == "a" ? c.a : c.b, suffix == "a", test && suffix == "a")
          png("#{root}/frames/#{name}.png", data[1]) if suffix == "a"
          if test
            File.open("#{root}/visibility/#{name}.f32", "wb") do |f|
              f.write(Bytes.new(data[6].to_unsafe.as(UInt8*), data[6].size*4))
            end
          end
          File.open("#{root}/features/#{name}.f32", "wb") do |f|
            f.write(Bytes.new(data[0].to_unsafe.as(UInt8*), data[0].size*4))
          end
        end
      end
    end
  end

  # Isolate phase transport from occlusion, shadow, and background synthesis.
  def phase_cases
    rows = [] of Case
    source = Pose.new(85, 86, 70)
    add = ->(key : String, group : String, a : Pose, dx : Int32, dy : Int32, color : Int32) do
      b = Pose.new(a.x + dx, a.y + dy, a.z)
      rows << Case.new(key, "test", group, a, b, 0.79, 0.06, 4, color)
    end
    (1..15).each do |d|
      add.call("p%02dx" % d, "x", source, d, 0, 0)
      add.call("p%02dy" % d, "y", source, 0, d, 0)
    end
    add.call("zero", "other", source, 0, 0, 0)
    add.call("whole_x", "other", source, 16, 0, 0)
    add.call("whole_y", "other", source, 0, 16, 0)
    add.call("old_00", "other", Pose.new(39, 50, 70), 0, 80, 0)
    add.call("old_12", "other", Pose.new(40, 46, 75), 0, 80, 0)
    add.call("swap_x", "other", source, 8, 0, 1)
    add.call("swap_y", "other", source, 0, 8, 2)
    add.call("minus_x", "other", Pose.new(112, 98, 70), -7, 0, 0)
    add.call("minus_y", "other", Pose.new(112, 98, 70), 0, -11, 0)
    rows
  end

  # Diagnostic upper bound. The scene and the blank plate are available at
  # both poses, including their shadows. No color inlays or engraving.
  def generate_bases(root, flat)
    Dir.mkdir(root)
    if flat
      phase_cases.each do |c|
        png("#{root}/#{c.key}_a.png", render(c, c.a, true, false, flat: true)[1])
        png("#{root}/#{c.key}_b.png", render(c, c.b, true, false, flat: true)[1])
      end
      return
    end
    (cases(false) + cases(true)).each do |c|
      next unless c.group == "aligned"
      png("#{root}/#{c.key}_a.png", render(c, c.a, true, false)[1])
      png("#{root}/#{c.key}_b.png", render(c, c.b, true, false)[1])
    end
  end

  def color_checks
    rows = [] of Case
    source = Pose.new(103, 107, 70)
    [{"east", 5, 0}, {"north", 0, -11}].each do |name, dx, dy|
      2.times do |phase|
        b = Pose.new(source.x + dx, source.y + dy, source.z)
        rows << Case.new("#{name}#{phase}", "test", "other", source, b, 0.79, 0.06, 4, phase)
      end
    end
    rows
  end

  def generate_phase(root, oracle, check)
    rows = check ? color_checks : phase_cases
    if oracle
      %w(oracle masks).each { |dir| Dir.mkdir(File.join(root, dir)) }
    else
      Dir.mkdir(root)
      Dir.mkdir(File.join(root, "frames"))
      metadata = rows.map do |c|
        r = c.row
        {key: r[:key], split: r[:split], group: r[:group], dx: r[:dx], dy: r[:dy], a: r[:a], b: r[:b]}
      end
      File.write(File.join(root, "rows.json"), metadata.to_pretty_json)
    end
    rows.each do |c|
      key = c.key
      data = render(c, oracle ? c.b : c.a, true, true, flat: true)
      if oracle
        png("#{root}/oracle/#{key}_b.png", data[1])
        png("#{root}/masks/#{key}_b.png", data[3])
        png("#{root}/masks/#{key}_marks.png", data[4])
        png("#{root}/masks/#{key}_fixed.png", data[5])
      else
        png("#{root}/frames/#{key}_a.png", data[1])
      end
    end
  end
end

if (ARGV.size == 2 || (ARGV.size == 3 && ARGV[2] == "--phase")) && ARGV.first == "bases"
  MarkedScenes.generate_bases(File.expand_path(ARGV[1]), ARGV.size == 3)
  exit
end

abort "usage: marked_scenes inputs|oracle ROOT [--followup|--phase|--color-check] or bases ROOT [--phase]" unless (ARGV.size == 2 || (ARGV.size == 3 && ARGV[2].in?("--followup", "--phase", "--color-check"))) && ARGV.first.in?("inputs", "oracle")
if ARGV[2]?.in?("--phase", "--color-check")
  MarkedScenes.generate_phase(File.expand_path(ARGV[1]), ARGV.first == "oracle", ARGV[2] == "--color-check")
else
  MarkedScenes.generate(File.expand_path(ARGV[1]), ARGV.first == "oracle", ARGV.size == 3)
end
