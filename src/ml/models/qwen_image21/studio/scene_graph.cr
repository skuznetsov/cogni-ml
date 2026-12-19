module ML::QwenImage21::Studio
  # Orthographic lab. Object coordinates are in a 192-unit square, +Y down,
  # +Z towards the camera. Azimuth is the direction of the cast shadow.
  class SceneGraph
    SIDE    =   192
    RADIUS  =  18.0
    TOP     =  20.0
    LEFT    =  85.0
    RIGHT   = 166.0
    FRONT   =  28.0
    BACK    = 158.0
    SAMPLES =    13
    getter x : Float64, y : Float64, z : Float64, azimuth : Float64, elevation : Float64

    # A segment from the table to the slab top sweeps a rectangle into a
    # hexagon. Its separating axes are X, Y and the normal to the sweep.
    private struct Ray
      @lx : Float64
      @ly : Float64
      @x0 : Float64
      @y0 : Float64
      @x1 : Float64
      @y1 : Float64
      @min_x : Float64
      @min_y : Float64
      @max_x : Float64
      @max_y : Float64
      @nx : Float64
      @ny : Float64
      @min_n : Float64
      @max_n : Float64

      def initialize(x : Float64, y : Float64, z : Float64, dx : Float64, dy : Float64)
        inv = 1.0 / Math.sqrt(1.0 + dx*dx + dy*dy)
        @lx = dx * inv
        @ly = dy * inv
        @x0 = x + z*dx
        @y0 = y + z*dy
        @x1 = x + (z - TOP)*dx
        @y1 = y + (z - TOP)*dy
        @min_x = LEFT + Math.min(0.0, TOP*dx)
        @max_x = RIGHT + Math.max(0.0, TOP*dx)
        @min_y = FRONT + Math.min(0.0, TOP*dy)
        @max_y = BACK + Math.max(0.0, TOP*dy)
        @nx = -dy
        @ny = dx
        @min_n = Math.min(LEFT*@nx, RIGHT*@nx) + Math.min(FRONT*@ny, BACK*@ny)
        @max_n = Math.max(LEFT*@nx, RIGHT*@nx) + Math.max(FRONT*@ny, BACK*@ny)
      end

      @[AlwaysInline]
      def blocked?(u : Float64, v : Float64) : Bool
        return false if u < @min_x || u > @max_x || v < @min_y || v > @max_y
        n = u*@nx + v*@ny
        n >= @min_n && n <= @max_n
      end

      @[AlwaysInline]
      def sphere?(u : Float64, v : Float64, slab : Bool) : Bool
        a = u - (slab ? @x1 : @x0)
        b = v - (slab ? @y1 : @y0)
        along = a*@lx + b*@ly
        a*a + b*b - along*along < RADIUS*RADIUS
      end
    end

    # "clear" traces the fixed environment without the sphere. Only light
    # still reaching the surface can be removed by the sphere.
    record Hit, slab : Bool, clear : Float64, shadow : Float64, ball : Float64,
      diffuse : Float64, specular : Float64, height : Float64

    @rays : StaticArray(Ray, SAMPLES)
    @lx : Float64
    @ly : Float64
    @lz : Float64
    @half_scale : Float64

    def initialize(@x = 52.0, @y = 88.0, @z = 78.0, @azimuth = 12.0, @elevation = 45.0)
      unless @x.in?(18.0..174.0) && @y.in?(18.0..174.0) && @z.in?(40.0..105.0) &&
             @azimuth.in?(-180.0..180.0) && @elevation.in?(30.0..80.0)
        raise ArgumentError.new("scene parameter out of range")
      end
      angle = @azimuth * Math::PI / 180.0
      altitude = @elevation * Math::PI / 180.0
      @lx = -Math.cos(angle)*Math.cos(altitude)
      @ly = -Math.sin(angle)*Math.cos(altitude)
      @lz = Math.sin(altitude)
      @half_scale = 1.0 / Math.sqrt(2.0*(1.0 + @lz))
      @rays = StaticArray(Ray, SAMPLES).new do |i|
        # Central ray and two symmetric rings of a finite directional light.
        r = i == 0 ? 0.0 : (i <= 6 ? 0.047 : 0.087)
        phi = (i - 1)*Math::PI / 3.0 + (i > 6 ? Math::PI / 6.0 : 0.0)
        Ray.new(@x, @y, @z, -@lx/@lz + r*Math.cos(phi), -@ly/@lz + r*Math.sin(phi))
      end
    end

    def sample(u : Float64, v : Float64, pitch = 1.0) : Hit
      slab = slab?(u, v)
      level = slab ? TOP : 0.0
      clear = cast = 0
      @rays.each do |ray|
        next if !slab && ray.blocked?(u, v)
        clear += 1
        cast += 1 if ray.sphere?(u, v, slab)
      end
      dx, dy = u - @x, v - @y
      d2 = dx*dx + dy*dy
      ball = diffuse = specular = 0.0
      if d2 < (RADIUS + pitch)*(RADIUS + pitch)
        ball = (0.5 + (RADIUS - Math.sqrt(d2))/pitch).clamp(0.0, 1.0)
        nz = Math.sqrt(Math.max(0.0, 1.0 - d2 / (RADIUS*RADIUS)))
        dot = (dx*@lx + dy*@ly)/RADIUS + nz*@lz
        diffuse = dot.clamp(0.0, 1.0)
        h = ((dot + nz)*@half_scale).clamp(0.0, 1.0)
        specular = h ** 54
        level += ball*(@z + nz*RADIUS - level)
      end
      Hit.new(slab, clear.to_f / SAMPLES, cast.to_f / SAMPLES, ball, diffuse, specular, level)
    end

    # The learned codec heads see the scene field, never the preview image.
    def features : Array(Float32)
      field = Array(Float32).new(96*96*6, 0_f32)
      96.times do |j|
        96.times do |i|
          hit = sample(i*2.0 + 1.0, j*2.0 + 1.0, 2.0)
          k = (j*96 + i)*6
          field[k] = hit.ball.to_f32
          field[k + 1] = (hit.diffuse*hit.ball).to_f32
          field[k + 2] = (hit.specular*hit.ball).to_f32
          field[k + 3] = hit.slab ? 1_f32 : 0_f32
          field[k + 4] = (hit.clear - hit.shadow).to_f32
          field[k + 5] = (hit.height/125.0).to_f32
        end
      end
      field
    end

    private def slab?(u : Float64, v : Float64) : Bool
      u >= LEFT && u < RIGHT && v >= FRONT && v < BACK
    end

    # Only unlit, fixed receiver material is invariant under every gesture.
    # Build on first use. Never store illumination, the sphere or an edited frame.
    @@preview_materials : Array(Tuple(Float64, Float64, Float64))?

    private def preview_materials
      @@preview_materials ||= Array.new(512*512) do |k|
        material((k % 512 + 0.5)*(SIDE / 512.0), (k // 512 + 0.5)*(SIDE / 512.0))
      end
    end

    private def material(u : Float64, v : Float64)
      if slab?(u, v)
        edge = Math.min(Math.min(u - LEFT, RIGHT - u), Math.min(v - FRONT, BACK - v))
        bevel = (1.0 - edge*0.53).clamp(0.0, 1.0)
        grain = 2.1*Math.sin(u*2.13 + v*1.61) + 1.6*Math.cos(v*3.48 - u*0.93)
        m = 1.0 - 0.19*bevel
        {194.0*m + grain, 200.0*m + grain, 184.0*m + grain}
      else
        t = u*0.18 + v + 1.6*Math.sin(u*0.043 + Math.sin(v*0.064))
        grain = 3.1*Math.sin(t*0.77) + 1.8*Math.sin(t*2.22) + 4.6*Math.cos(t*0.154)
        {178.0 + grain, 122.0 + grain, 83.0 + grain}
      end
    end

    # A procedural material shader serves as the training oracle and the
    # immediate preview. It never composites or edits a decoded VAE image.
    def rgba(side : Int32, *, clear = false) : Array(UInt8)
      raise ArgumentError.new("unexpected raster size") unless side.in?(192, 512)
      out = Array(UInt8).new(side*side*4, 255_u8)
      materials = preview_materials if side == 512
      pitch = SIDE.to_f/side
      side.times do |j|
        v = (j + 0.5)*pitch
        side.times do |i|
          u = (i + 0.5)*pitch
          hit = sample(u, v, pitch)
          light = hit.clear - (clear ? 0.0 : hit.shadow)
          r, g, b = materials ? materials[j*side + i] : material(u, v)
          base = (0.39 + 0.61*light)*(1.0 - hit.ball)
          gloss = 185.0*hit.specular
          tint = 0.26 + 0.74*hit.diffuse
          k = (j*side + i)*4
          out[k] = byte(r*base + hit.ball*(19*tint + gloss))
          out[k + 1] = byte(g*base + hit.ball*(137*tint + gloss))
          out[k + 2] = byte(b*base + hit.ball*(155*tint + gloss))
        end
      end
      out
    end

    private def byte(x : Float64) : UInt8
      (x + 0.5).clamp(0.0, 255.0).to_u8
    end
  end
end
