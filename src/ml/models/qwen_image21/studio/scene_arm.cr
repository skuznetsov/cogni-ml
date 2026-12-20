require "json"

module ML::QwenImage21::Studio
  # Geometric estimate for one exposed, approximately horizontal arm.
  # All points are in the original observation, independent of scene pose.
  class SceneArm
    include JSON::Serializable

    SIZE = 192

    record Point, x : Float64, y : Float64 do
      include JSON::Serializable
    end

    private record Span, x : Int32, top : Int32, bottom : Int32 do
      def width
        bottom - top
      end

      def center
        (bottom + top)*0.5
      end

      def overlap(other)
        Math.min(bottom, other.bottom) - Math.max(top, other.top)
      end

      def contains?(y)
        top <= y && y < bottom
      end
    end

    getter elbow : Point, palm : Point, shoulder : Point, body : Point
    getter side : Int32, radius : Float64, limit_y : Float64, root_x : Float64

    private def initialize(@elbow, @palm, @shoulder, @body, @side, @radius, @limit_y, @root_x)
    end

    # Keep the largest 8-connected foreground component. The registered
    # backlit crop also contains smaller, disconnected window fixtures.
    def self.foreground(rgba : Bytes) : Bytes
      raise ArgumentError.new("invalid observation") unless rgba.size == SIZE*SIZE*4
      dark = Bytes.new(SIZE*SIZE) do |i|
        luma = (rgba[i*4].to_i + 2*rgba[i*4 + 1] + rgba[i*4 + 2]) // 4
        (luma < (i // SIZE < SIZE // 2 ? 104 : 126) ? 1 : 0).to_u8
      end
      best = [] of Int32
      dark.each_with_index do |value, start|
        next if value.zero?
        queue = [start]
        dark[start] = 0
        head = 0
        while head < queue.size
          index = queue[head]
          head += 1
          x, y = index % SIZE, index // SIZE
          Math.max(y - 1, 0).upto(Math.min(y + 1, SIZE - 1)) do |row|
            Math.max(x - 1, 0).upto(Math.min(x + 1, SIZE - 1)) do |col|
              i = row*SIZE + col
              if dark[i] != 0
                queue << i
                dark[i] = 0
              end
            end
          end
        end
        best = queue if queue.size > best.size
      end
      best.each { |i| dark[i] = 255 }
      dark
    end

    def self.detect(mask : Bytes) : SceneArm?
      raise ArgumentError.new("invalid silhouette") unless mask.size == SIZE*SIZE
      columns = Array.new(SIZE) do |x|
        spans = [] of Span
        y = 0
        while y < SIZE
          if mask[y*SIZE + x] == 0
            y += 1
            next
          end
          start = y
          while y < SIZE && mask[y*SIZE + x] != 0
            y += 1
          end
          spans << Span.new(x, start, y)
        end
        spans
      end
      bounds = columns.flatten
      return if bounds.empty?
      height = bounds.max_of(&.bottom) - bounds.min_of(&.top)
      return if height < 32

      candidates = [] of SceneArm
      # Trace a free end inwards through overlapping vertical runs. A
      # pronounced jump into a deep, continuous run marks the attachment.
      {-1, 1}.each do |side|
        1.upto(SIZE - 2) do |x|
          columns[x].each do |tip|
            next if columns[x + side].any? { |other| tip.overlap(other) >= 0 }
            next if tip.width > height*0.16
            if arm = trace(columns, tip, side, height)
              candidates << arm
            end
          end
        end
      end
      # Several fingers can terminate on the same sleeve. Require agreement
      # about the attachment and keep the longest of those traces.
      best = candidates.max_by? { |a| (a.palm.x - a.root_x).abs }
      return unless best
      return if candidates.any? { |a| a.side != best.side || (a.shoulder.x - best.shoulder.x).abs > height*0.1 || (a.shoulder.y - best.shoulder.y).abs > height*0.1 }
      best
    end

    private def self.trace(columns, tip, side, height) : SceneArm?
      path = [tip]
      x = tip.x - side
      while 0 <= x < SIZE
        prev = path.last
        s = columns[x].max_by? { |run| prev.overlap(run) }
        return unless s && s.overlap(prev) > 0
        break if s.width > height*0.43
        path << s
        x -= side
      end
      return unless 0 <= x < SIZE && path.size >= Math.max(16, height*0.22)
      path.reverse!
      # Ignore the flare where the sleeve meets the body.
      trim = Math.max(2, (path.size*0.06).to_i)
      root = path[trim]
      return unless root.width.in?(height*0.10..height*0.38)
      return unless (root.center - tip.center).abs < path.size*0.45
      return unless path.last.width < root.width*0.6

      # The elbow is the crest of the lower sleeve contour. Smooth over
      # a short window so a single edge pixel cannot take over the joint.
      window = Math.max(1, path.size // 24)
      start = trim + window
      stop = path.size*2 // 3
      crest = (start..stop).map { |i| path[i - window, 2*window + 1].sum(&.bottom) }
      peaks = (start..stop).select { |i| crest[i - start] == crest.max }
      joint = peaks[peaks.size // 2]
      sleeve = path[joint]
      return unless sleeve.width >= root.width*0.5 && sleeve.width >= height*0.09
      return unless sleeve.bottom >= root.bottom && sleeve.bottom - tip.bottom >= sleeve.width*0.2
      elbow = Point.new(sleeve.x + 0.5, sleeve.center)

      # The distal, narrower part of the trace supplies the palm handle.
      wrist = (joint + 1...path.size - 2).find do |i|
        path[i, 3].all? { |s| s.width <= sleeve.width*0.55 }
      end
      return unless wrist && path.size - wrist >= 4
      hand = path[wrist..]
      mass = hand.sum(&.width)
      palm = Point.new(hand.sum { |s| (s.x + 0.5)*s.width } / mass,
        hand.sum { |s| s.center*s.width } / mass)
      return unless columns[palm.x.floor.to_i].any?(&.contains?(palm.y))
      reach = side*(palm.x - elbow.x)
      return unless reach >= path.size*0.25 && (palm.y - elbow.y).abs <= reach*0.6

      # Follow the thick torso inward at shoulder height. Stay clear of
      # both the hinge and a second lobe below it (the raised knee).
      trunk = [] of Span
      while 0 <= x < SIZE
        run = columns[x].find { |s| s.contains?(root.center) && s.width > height*0.43 }
        break unless run
        trunk << run
        x -= side
      end
      return if trunk.size < height*0.15
      mid = trunk[trunk.size // 2]
      body = Point.new(mid.x + 0.5, mid.center)
      shoulder = Point.new(trunk[Math.min(root.width // 4, trunk.size // 4)].x + 0.5, root.center)
      limit = SIZE
      path[trim..].each do |run|
        columns[run.x].each do |other|
          if other.top >= run.bottom && other.width >= window*2
            limit = Math.min(limit, other.top - window)
          end
        end
      end
      return if limit <= sleeve.bottom || limit <= palm.y
      far = path[joint..].max_of do |run|
        dy = Math.max((run.top - elbow.y).abs, (run.bottom - elbow.y).abs)
        Math.hypot((run.x + 0.5 - elbow.x).abs + 0.5, dy)
      end
      boundary = root.x + (side < 0 ? 1.0 : 0.0)
      new(elbow, palm, shoulder, body, side, far.ceil + window, limit.to_f64, boundary)
    end
  end
end
