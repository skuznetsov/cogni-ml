module ML::QwenImage21::Studio
  class SceneCutout
    record Pose, x : Float64, y : Float64, z : Int32, angle : Float64, scale : Float64, bend : Float64 = 0.0 do
      def grid?
        x == x.floor && y == y.floor && angle.zero? && scale == 1.0 && bend.zero?
      end

      # Transform the rear square's center and half-extents into the
      # opaque foreground frame. Test before quantizing either silhouette,
      # otherwise touching fractional edges can leak a fully hidden code.
      def encloses?(other)
        theta = angle*Math::PI/180
        delta = (other.angle - angle)*Math::PI/180
        dx, dy = 16*(other.x - x), 16*(other.y - y)
        u = dx*Math.cos(theta) + dy*Math.sin(theta)
        v = dy*Math.cos(theta) - dx*Math.sin(theta)
        radius = 96*other.scale*(Math.cos(delta).abs + Math.sin(delta).abs)
        Math.max(u.abs, v.abs) + radius <= 96*scale + 1e-9
      end

      private def self.number(obj, key, low, high, fallback = nil)
        return fallback.to_f64 if fallback && !obj.has_key?(key)
        value = obj[key]?.try(&.raw)
        unless (value.is_a?(Int64) || value.is_a?(Float64)) && low <= value <= high
          raise ArgumentError.new("invalid object #{key}")
        end
        value.to_f64
      end

      def self.parse(obj, id)
        unless obj && obj.keys.all? { |key| {"x", "y", "z", "angle", "scale"}.includes?(key) || (key == "bend" && id == "ninja") }
          raise ArgumentError.new("invalid transform")
        end
        z = obj["z"]?.try(&.as_i64?)
        raise ArgumentError.new("invalid object z") unless z && 1 <= z <= 2
        new(number(obj, "x", 0, 20), number(obj, "y", 0, 20), z.to_i,
          number(obj, "angle", -180, 180, 0.0), number(obj, "scale", 0.5, 1.5, 1.0),
          number(obj, "bend", -55, 35, 0.0))
      end
    end

    # Inverse of the detected arm's angular warp. Pixel centers
    # are at half-integers in the observation. The central sector rotates
    # rigidly. Two monotone sectors taper into the pinned upper sleeve.
    # The crop below the forearm belongs to the knee, even on an upswing.
    private def arm_source(u, v, bend, arm)
      return {u, v} if arm.side*(u + 0.5 - arm.root_x) < 0 || v + 0.5 >= arm.limit_y
      dx = arm.side*(u + 0.5 - arm.elbow.x)
      dy = v + 0.5 - arm.elbow.y
      return {u, v} if dx*dx + dy*dy > arm.radius*arm.radius
      theta = Math.atan2(dy, dx)*180/Math::PI
      return {u, v} if theta.abs >= 115
      weight = if theta < bend - 32
                 (theta + 115)/(83 + bend)
               elsif theta > bend + 32
                 (115 - theta)/(83 - bend)
               else
                 1.0
               end
      delta = -bend*weight*Math::PI/180
      c, s = Math.cos(delta), Math.sin(delta)
      x = arm.elbow.x + arm.side*(dx*c - dy*s)
      y = arm.elbow.y + dx*s + dy*c
      return nil if arm.side*(x - arm.root_x) < 0 || y >= arm.limit_y
      {x - 0.5, y - 0.5}
    end

    private def coverage(mask, u, v)
      return 0.0 unless 0 <= u < TILE && 0 <= v < TILE
      mask[v*TILE + u] == 255 ? 1.0 : 0.0
    end

    # SLM2 has two back-to-front maps over an implicit plate. A word
    # packs slot:2, coverage:4, v:13, u:13. Zero means no contribution.
    # Sample the binary silhouette with transparent padding. The feature
    # coordinates themselves clamp to the patch to avoid reading another row.
    private def paint_affine(index, slot, pose)
      mask = @masks[LAYERS[slot]]
      flex = @arm if slot == 0 && !pose.bend.zero?
      cx, cy = pose.x*16 + 96, pose.y*16 + 96
      theta = pose.angle*Math::PI/180
      cos, sin = Math.cos(theta), Math.sin(theta)
      cos, sin = cos.round, sin.round if pose.angle % 90 == 0
      extent = (cos.abs + sin.abs)*pose.scale*97
      a, b = cos/pose.scale, sin/pose.scale
      x0 = Math.max(0, (cx - extent).floor.to_i)
      x1 = Math.min(SIDE, (cx + extent).ceil.to_i)
      Math.max(0, (cy - extent).floor.to_i).upto(Math.min(SIDE, (cy + extent).ceil.to_i) - 1) do |row|
        dy = row + 0.5 - cy
        x0.upto(x1 - 1) do |col|
          dx = col + 0.5 - cx
          u = a*dx + b*dy + 95.5
          v = a*dy - b*dx + 95.5
          next unless -1 < u < TILE && -1 < v < TILE
          if flex
            source = arm_source(u, v, pose.bend, flex)
            next unless source
            u, v = source
            next unless -1 < u < TILE && -1 < v < TILE
          end
          x, y = u.floor.to_i, v.floor.to_i
          tx, ty = u - x, v - y
          top = (1 - tx)*coverage(mask, x, y) + tx*coverage(mask, x + 1, y)
          bottom = (1 - tx)*coverage(mask, x, y + 1) + tx*coverage(mask, x + 1, y + 1)
          alpha = (((1 - ty)*top + ty*bottom)*15 + 0.5).to_u32
          next if alpha.zero?
          su = (u.clamp(0.0, 191.0)*32 + 0.5).to_u32
          sv = (v.clamp(0.0, 191.0)*32 + 0.5).to_u32
          index[row*SIDE + col] = ((slot + 1).to_u32 << 30) | (alpha << 26) | (sv << 13) | su
        end
      end
    end

    private def affine_maps(index, poses, front, cover)
      back_map, front_map = index[0, AREA], index[AREA, AREA]
      # A shutter replaces its object's whole support, including fractional
      # edges. Do not even rasterize the hidden object into the lower map.
      upper = cover == "none" ? front : (cover == "ninja" ? 0 : 1)
      top_slot = cover == "none" ? front : 2
      below = 1 - upper
      unless top_slot != 0 && poses[upper].encloses?(poses[below])
        paint_affine(back_map, below, poses[below])
      end
      paint_affine(front_map, top_slot, poses[upper])
      front_map.each_with_index { |word, i| back_map[i] = 0_u32 if (word >> 26) & 15 == 15 }
    end
  end
end
