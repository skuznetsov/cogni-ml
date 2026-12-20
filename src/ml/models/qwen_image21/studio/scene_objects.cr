module ML::QwenImage21::Studio
  # Orthographic movable ellipsoids above the fixed slab and table.
  class SceneObjects
    record Pose, id : String, x : Float64, y : Float64, z : Float64, angle : Float64

    private struct Shape
      getter pose : Pose
      getter c : Float64
      getter s : Float64
      getter a : Float64
      getter b : Float64
      getter h : Float64
      getter extent : Float64
      getter color : Tuple(Float64, Float64, Float64)

      def initialize(@pose : Pose)
        @a, @b, @h, @color = case pose.id
                             when "jade"  then {22.0, 14.0, 10.0, {0.045, 0.56, 0.62}}
                             when "amber" then {20.0, 12.0, 9.0, {0.94, 0.29, 0.035}}
                             else              {17.0, 15.0, 8.0, {0.43, 0.12, 0.72}}
                             end
        angle = pose.angle * Math::PI / 180.0
        @c, @s = Math.cos(angle), Math.sin(angle)
        @extent = Math.max(@a, @b)
      end

      # Return the front surface and its local coordinates, or nil outside.
      @[AlwaysInline]
      def front(u : Float64, v : Float64) : Tuple(Float64, Float64, Float64, Float64)?
        dx, dy = u - pose.x, v - pose.y
        return nil if dx.abs > extent || dy.abs > extent
        x, y = (dx*c + dy*s)/a, (-dx*s + dy*c)/b
        q = 1.0 - x*x - y*y
        return nil if q < 0.0
        z = Math.sqrt(q)
        {pose.z + h*z, x, y, z}
      end

      # Ray from a receiver towards the light, parameterized by world Z.
      @[AlwaysInline]
      def blocks?(u : Float64, v : Float64, z : Float64, dx : Float64, dy : Float64) : Bool
        return false if z >= pose.z + h
        low = Math.max(0.0, pose.z - h - z)
        high = pose.z + h - z
        x0 = u + low*dx - pose.x
        y0 = v + low*dy - pose.y
        x1 = u + high*dx - pose.x
        y1 = v + high*dy - pose.y
        return false if (x0 > extent && x1 > extent) || (x0 < -extent && x1 < -extent) ||
                        (y0 > extent && y1 > extent) || (y0 < -extent && y1 < -extent)
        x, y = ((u - pose.x)*c + (v - pose.y)*s)/a, (-(u - pose.x)*s + (v - pose.y)*c)/b
        vx, vy = (dx*c + dy*s)/a, (-dx*s + dy*c)/b
        zz, vz = (z - pose.z)/h, 1.0/h
        aa = vx*vx + vy*vy + vz*vz
        bb = x*vx + y*vy + zz*vz
        t = -bb/aa
        return false if t <= 0.00001
        t = t.clamp(low, high)
        xx, yy, zt = x + t*vx, y + t*vy, zz + t*vz
        xx*xx + yy*yy + zt*zt < 1.0
      end
    end

    record Hit, id : String?, rgb : Tuple(Float64, Float64, Float64),
      specular : Float64, light : Float64, height : Float64, slab : Bool

    @shapes : Array(Shape)
    @rays : Array(Tuple(Float64, Float64))
    @lx : Float64
    @ly : Float64
    @lz : Float64
    @half : Float64
    @shadow_bounds : Tuple(Float64, Float64, Float64, Float64)

    def initialize(poses : Array(Pose), azimuth : Float64, elevation : Float64)
      ids = ["jade", "amber", "violet"]
      unless poses.size.in?(1..3) && poses.map(&.id).uniq.size == poses.size &&
             poses.all? { |p| ids.includes?(p.id) && p.x.in?(24.0..168.0) &&
             p.y.in?(24.0..168.0) && p.z.in?(40.0..105.0) && p.angle.in?(-180.0..180.0) } &&
             azimuth.in?(-180.0..180.0) && elevation.in?(30.0..80.0)
        raise ArgumentError.new("scene parameter out of range")
      end
      @shapes = ids.compact_map { |id| poses.find { |p| p.id == id }.try { |p| Shape.new(p) } }
      angle, altitude = azimuth*Math::PI/180.0, elevation*Math::PI/180.0
      @lx = -Math.cos(angle)*Math.cos(altitude)
      @ly = -Math.sin(angle)*Math.cos(altitude)
      @lz = Math.sin(altitude)
      @half = 1.0/Math.sqrt(2.0*(1.0 + @lz))
      @rays = Array.new(13) do |i|
        r = i == 0 ? 0.0 : (i <= 6 ? 0.047 : 0.087)
        phi = (i - 1)*Math::PI/3.0 + (i > 6 ? Math::PI/6.0 : 0.0)
        {@lx/@lz - r*Math.cos(phi), @ly/@lz - r*Math.sin(phi)}
      end
      xmin, ymin, xmax, ymax = Float64::INFINITY, Float64::INFINITY, -Float64::INFINITY, -Float64::INFINITY
      @shapes.each do |shape|
        low = Math.max(0.0, shape.pose.z - shape.h - 20.0)
        high = shape.pose.z + shape.h
        @rays.each do |dx, dy|
          [low, high].each do |t|
            x, y = shape.pose.x - t*dx, shape.pose.y - t*dy
            xmin = Math.min(xmin, x - shape.extent)
            xmax = Math.max(xmax, x + shape.extent)
            ymin = Math.min(ymin, y - shape.extent)
            ymax = Math.max(ymax, y + shape.extent)
          end
        end
      end
      @shadow_bounds = {xmin, ymin, xmax, ymax}
    end

    private def visible(u : Float64, v : Float64)
      best = nil
      depth = -Float64::INFINITY
      @shapes.each_with_index do |shape, i|
        f = shape.front(u, v)
        if f && f[0] > depth
          depth = f[0]
          best = {i, f}
        end
      end
      best
    end

    def pick(x : Float64, y : Float64) : String?
      visible(x, y).try { |hit| @shapes[hit[0]].pose.id }
    end

    private def slab?(u : Float64, v : Float64)
      u >= 85.0 && u < 166.0 && v >= 28.0 && v < 158.0
    end

    # Intersect a ray with the fixed slab between the table and slab top.
    private def slab_blocks?(u : Float64, v : Float64, dx : Float64, dy : Float64)
      return false if u < 85.0 + Math.min(0.0, -20.0*dx) || u > 166.0 + Math.max(0.0, -20.0*dx)
      return false if v < 28.0 + Math.min(0.0, -20.0*dy) || v > 158.0 + Math.max(0.0, -20.0*dy)
      nx, ny = -dy, dx
      n = u*nx + v*ny
      low = Math.min(85.0*nx, 166.0*nx) + Math.min(28.0*ny, 158.0*ny)
      high = Math.max(85.0*nx, 166.0*nx) + Math.max(28.0*ny, 158.0*ny)
      n >= low && n <= high
    end

    private def receiver_light(u : Float64, v : Float64, z : Float64, clear : Bool, fixed : Bool)
      xmin, ymin, xmax, ymax = @shadow_bounds
      movable = !clear && u >= xmin && u <= xmax && v >= ymin && v <= ymax
      return 1.0 if !movable && (z != 0.0 || !fixed)
      count = 0
      @rays.each do |ray|
        dx, dy = ray
        next if fixed && z == 0.0 && slab_blocks?(u, v, dx, dy)
        next if movable && @shapes.any? { |s| s.blocks?(u, v, z, dx, dy) }
        count += 1
      end
      count / 13.0
    end

    def sample(u : Float64, v : Float64, *, clear = false) : Hit
      slab = slab?(u, v)
      if (hit = visible(u, v))
        i, f = hit
        shape = @shapes[i]
        z, x, y, nz = f
        nx0, ny0, nz0 = x/shape.a, y/shape.b, nz/shape.h
        nx = nx0*shape.c - ny0*shape.s
        ny = nx0*shape.s + ny0*shape.c
        inv = 1.0/Math.sqrt(nx*nx + ny*ny + nz0*nz0)
        nx, ny, nz0 = nx*inv, ny*inv, nz0*inv
        dot = Math.max(0.0, nx*@lx + ny*@ly + nz0*@lz)
        # The visible convex surface cannot shadow itself.
        light = 0
        @rays.each do |ray|
          blocked = false
          @shapes.each_with_index do |other, j|
            if !clear && i != j && other.blocks?(u, v, z, ray[0], ray[1])
              blocked = true
              break
            end
          end
          light += 1 unless blocked
        end
        fraction = light / 13.0
        tint = (0.26 + 0.74*dot*fraction)
        # A contrasting local +X cap makes rotation visible.
        mark = Math.max((x - 0.58).abs / 0.22, y.abs / 0.65)
        blend = (1.0 - mark).clamp(0.0, 1.0)
        r, g, b = shape.color
        r, g, b = r + (1.0 - r)*blend, g + (0.88 - g)*blend, b + (0.59 - b)*blend
        spec = (((nx*@lx + ny*@ly + nz0*@lz + nz0)*@half).clamp(0.0, 1.0) ** 54)*fraction
        return Hit.new(shape.pose.id, {r*tint, g*tint, b*tint}, spec, fraction, z, slab)
      end
      z = slab ? 20.0 : 0.0
      light = receiver_light(u, v, z, clear, true)
      Hit.new(nil, {0.0, 0.0, 0.0}, 0.0, light, z, slab)
    end

    def features : Array(Float32)
      field = Array(Float32).new(96*96*6, 0_f32)
      96.times do |j|
        96.times do |i|
          h = sample(i*2.0 + 1.0, j*2.0 + 1.0)
          k = (j*96 + i)*6
          field[k], field[k + 1], field[k + 2] = h.rgb[0].to_f32, h.rgb[1].to_f32, h.rgb[2].to_f32
          field[k + 3], field[k + 4], field[k + 5] = h.specular.to_f32, h.light.to_f32, (h.height/125.0).to_f32
        end
      end
      field
    end

    private def material(u : Float64, v : Float64, slab : Bool)
      if slab
        edge = Math.min(Math.min(u - 85.0, 166.0 - u), Math.min(v - 28.0, 158.0 - v))
        m = 1.0 - 0.19*(1.0 - edge*0.53).clamp(0.0, 1.0)
        grain = 2.1*Math.sin(u*2.13 + v*1.61) + 1.6*Math.cos(v*3.48 - u*0.93)
        {194*m + grain, 200*m + grain, 184*m + grain}
      else
        t = u*0.18 + v + 1.6*Math.sin(u*0.043 + Math.sin(v*0.064))
        grain = 3.1*Math.sin(t*0.77) + 1.8*Math.sin(t*2.22) + 4.6*Math.cos(t*0.154)
        {178 + grain, 122 + grain, 83 + grain}
      end
    end

    # Only the fixed receiver material is shared between frames.
    @@materials : Array(Tuple(Float64, Float64, Float64))?

    private def preview_materials
      @@materials ||= Array.new(512*512) do |k|
        u, v = (k % 512 + 0.5)*(192.0/512), (k // 512 + 0.5)*(192.0/512)
        material(u, v, slab?(u, v))
      end
    end

    def rgba(side : Int32, *, clear = false) : Array(UInt8)
      raise ArgumentError.new("unexpected raster size") unless side.in?(192, 512)
      out = Array(UInt8).new(side*side*4, 255_u8)
      materials = preview_materials if side == 512
      pitch = 192.0/side
      side.times do |j|
        side.times do |i|
          u, v = (i + 0.5)*pitch, (j + 0.5)*pitch
          h = sample(u, v, clear: clear)
          if h.id
            r, g, b = h.rgb
            r, g, b = r*255.0 + 185*h.specular, g*255.0 + 185*h.specular, b*255.0 + 185*h.specular
          else
            r, g, b = materials ? materials[j*side + i] : material(u, v, h.slab)
            m = 0.39 + 0.61*h.light
            r, g, b = r*m, g*m, b*m
          end
          k = (j*side + i)*4
          out[k] = (r + 0.5).clamp(0.0, 255.0).to_u8
          out[k + 1] = (g + 0.5).clamp(0.0, 255.0).to_u8
          out[k + 2] = (b + 0.5).clamp(0.0, 255.0).to_u8
        end
      end
      out
    end
  end
end
