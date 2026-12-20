require "json"
require "../../../core/png_decode"

module ML::QwenImage21::Studio
  # Immutable object-space observations for the two registered video tracks.
  # Each track has its original 12x12 code and a contextual code with a
  # four-token margin. Visibility is computed only on the destination grid.
  class SceneMemory
    GRID    = 32
    PATCH   = 12
    SIDE    = GRID * 16
    MARGIN  = 4
    CONTEXT = PATCH + 2 * MARGIN
    IDS     = {"ninja", "box"}

    record Placement, id : String, x : Int32, y : Int32, z : Int32 do
      def distance(cx, cy)
        {x - cx, cx - x - PATCH + 1, y - cy, cy - y - PATCH + 1}.max
      end

      def offset(cx, cy, margin)
        (cy - y + margin) * (PATCH + 2 * margin) + cx - x + margin
      end
    end

    def self.load(directory : String, codec : String) : self
      stride = case codec
               when "qwen"     then 64 * 4
               when "ideogram" then 128 * 4
               else                 raise ArgumentError.new("unknown object memory codec")
               end
      assets = {} of String => Bytes
      (IDS.to_a + ["background"]).each do |id|
        grid = id == "background" ? GRID : PATCH
        base = File.join(directory, codec, id)
        assets[id + ".f32"] = read_latent(base + ".f32", grid * grid * stride)
        if id != "background"
          assets[id + "-context.f32"] = read_latent(base + "-context.f32", CONTEXT * CONTEXT * stride)
        end
        path = base + ".png"
        raise ArgumentError.new("preview too large") if File.size(path) > 4 * 1024 * 1024
        image = ML::PNG.read_rgba(path, max_side: grid * 16)
        unless image[:width] == grid * 16 && image[:height] == grid * 16
          raise ArgumentError.new("observation preview has invalid dimensions")
        end
        assets[id + ".png"] = File.read(path).to_slice.dup
      end
      new(assets, stride)
    end

    def self.read_latent(path, length)
      raise ArgumentError.new("invalid observation size") unless File.size(path) == length
      raw = Bytes.new(length)
      File.open(path, "rb") { |io| io.read_fully(raw) }
      values = IO::Memory.new(raw)
      (length // 4).times do
        raise ArgumentError.new("nonfinite observation") unless values.read_bytes(Float32, IO::ByteFormat::LittleEndian).finite?
      end
      raw
    end

    private def initialize(@assets : Hash(String, Bytes), @stride : Int32)
    end

    def asset(name : String) : Bytes
      @assets[name].dup
    end

    private def self.coordinate(fields, key, min, max) : Int32
      value = fields[key]?.try(&.raw)
      raise ArgumentError.new("invalid object #{key}") unless value.is_a?(Int64) && min <= value <= max
      value.to_i
    end

    def self.placements(fields : Hash(String, JSON::Any))
      raise ArgumentError.new("expected both observed objects") unless fields.size == IDS.size
      IDS.map do |id|
        pose = fields[id]?.try(&.as_h?)
        raise ArgumentError.new("expected #{id} x, y, z") unless pose && pose.size == 3
        Placement.new(id, coordinate(pose, "x", 0, GRID - PATCH), coordinate(pose, "y", 0, GRID - PATCH),
          coordinate(pose, "z", 1, 2))
      end
    end

    def compose(fields : Hash(String, JSON::Any), *, contextual : Bool = true, plate : Bytes? = nil) : Bytes
      placements = SceneMemory.placements(fields)
      # Box wins ties. A fully hidden memory must contribute no context either.
      back, front = placements
      back, front = front, back if back.z > front.z
      hidden = back.x == front.x && back.y == front.y
      margin = contextual ? MARGIN : 0
      suffix = contextual ? "-context.f32" : ".f32"
      top = @assets[front.id + suffix]
      bottom = @assets[back.id + suffix]
      scene = plate.try(&.dup) || asset("background.f32")
      raise ArgumentError.new("invalid plate size") unless scene.size == GRID * GRID * @stride
      GRID.times do |y|
        GRID.times do |x|
          a = front.distance(x, y)
          b = hidden ? GRID : back.distance(x, y)
          target = scene[(y * GRID + x) * @stride, @stride]
          if a <= 0
            target.copy_from(top[front.offset(x, y, margin) * @stride, @stride])
          elsif b <= 0
            target.copy_from(bottom[back.offset(x, y, margin) * @stride, @stride])
          elsif a <= margin || b <= margin
            # Blend only on unowned background. The first ring has full
            # weight, falling to 1/4 on the fourth. Normalize overlapping rings.
            wa = Math.max(0, margin + 1 - a)
            wb = Math.max(0, margin + 1 - b)
            ta = wa > 0 ? top[front.offset(x, y, margin) * @stride, @stride] : target
            tb = wb > 0 ? bottom[back.offset(x, y, margin) * @stride, @stride] : target
            mix_context(target, ta, tb, wa, wb)
          end
        end
      end
      scene
    end

    private def mix_context(dst, a, b, wa, wb)
      wc = Math.max(0, MARGIN - wa - wb)
      total = wa + wb + wc
      format = IO::ByteFormat::LittleEndian
      (@stride // 4).times do |c|
        offset = c * 4
        value = format.decode(Float32, a[offset, 4]).to_f64 * wa +
                format.decode(Float32, b[offset, 4]).to_f64 * wb +
                format.decode(Float32, dst[offset, 4]).to_f64 * wc
        format.encode((value / total).to_f32, dst[offset, 4])
      end
    end
  end
end
