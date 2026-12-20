require "./scene_arm"
require "./scene_memory"
require "./scene_affine"

module ML::QwenImage21::Studio
  # Keep separate VAE inputs until the last decoder block. The visibility map
  # addresses normalized hidden vectors, never colors or decoded pixel data.
  class SceneCutout
    PLATES = {"slate", "sand"}
    LAYERS = {"ninja-cutout", "box-cutout", "shutter"}
    SIDE   = 512
    TILE   = 192
    AREA   = SIDE*SIDE
    PATCH  = TILE*TILE

    # SLM1 consists of a channel count, four fixed HWC latent slots and an
    # index into the concatenated feature planes. On Metal all words are LE.
    struct Packet
      getter index : Slice(UInt32)
      getter bytes : Bytes
      getter channels : Int32

      getter? affine : Bool

      def self.size(channels, affine = false)
        8 + (1024 + 3*144)*channels*4 + AREA*(affine ? 8 : 4)
      end

      def initialize(@bytes : Bytes, @channels : Int32)
        @affine = @bytes.size >= 4 && @bytes[0, 4] == "SLM2".to_slice
        unless @channels.in?({64, 128}) && @bytes.size == Packet.size(@channels, @affine) &&
               (@affine || @bytes[0, 4] == "SLM1".to_slice) && IO::ByteFormat::LittleEndian.decode(UInt32, @bytes[4, 4]) == @channels
          raise ArgumentError.new("invalid scene header or size")
        end
        count = @affine ? 2*AREA : AREA
        @index = Slice(UInt32).new(@bytes.to_unsafe.+(@bytes.size - count*4).as(UInt32*), count)
        if @affine
          @index.each do |v|
            next if v.zero?
            if (v >> 30).zero? || ((v >> 26) & 15).zero? || (v & 8191) > 6112 || ((v >> 13) & 8191) > 6112
              raise ArgumentError.new("invalid affine address")
            end
          end
        elsif @index.any? { |v| v >= AREA + 3*PATCH }
          raise ArgumentError.new("invalid feature address")
        end
      end

      def used_slots
        used = StaticArray(Bool, 4).new(false)
        used[0] = true
        if @affine
          @index.each { |v| used[v >> 30] = true }
        else
          @index.each { |v| used[1 + (v.to_i - AREA)//PATCH] = true if v >= AREA }
        end
        used
      end

      def layer(i : Int32) : Bytes
        raise ArgumentError.new("invalid feature slot") unless i.in?(0..3)
        step = @channels*4
        i == 0 ? @bytes[8, 1024*step] : @bytes[8 + (1024 + (i - 1)*144)*step, 144*step]
      end
    end

    def self.load(directory : String, codec : String)
      channels = case codec
                 when "qwen"     then 64
                 when "ideogram" then 128
                 else                 raise ArgumentError.new("unknown layer codec")
                 end
      assets = {} of String => Bytes
      masks = {} of String => Bytes
      (PLATES.to_a + LAYERS.to_a).each do |id|
        side = PLATES.includes?(id) ? SIDE : TILE
        base = File.join(directory, codec, id)
        assets[id + ".f32"] = SceneMemory.read_latent(base + ".f32", (side//16)**2 * channels * 4)
        raise ArgumentError.new("layer preview too large") if File.size(base + ".png") > 4*1024*1024
        image = ML::PNG.read_rgba(base + ".png", max_side: side)
        raise ArgumentError.new("invalid layer dimensions") unless image[:width] == side && image[:height] == side
        assets[id + ".png"] = File.read(base + ".png").to_slice.dup
        next if side == SIDE
        mask = Bytes.new(PATCH) { |i| image[:pixels][4*i + 3] }
        unless mask.includes?(255_u8) && mask.all? { |v| v == 255 || (id == "ninja-cutout" && v == 0) }
          raise ArgumentError.new("invalid layer coverage")
        end
        if id == "ninja-cutout" && !mask.includes?(0_u8)
          raise ArgumentError.new("missing ninja silhouette")
        end
        masks[id] = mask
      end
      new(channels, assets, masks)
    end

    getter arm : SceneArm?

    private def initialize(@channels : Int32, @assets : Hash(String, Bytes), @masks : Hash(String, Bytes))
      @arm = SceneArm.detect(@masks["ninja-cutout"])
    end

    def self.asset?(key : String) : Bool
      id = key.partition('.').first
      LAYERS.includes?(id) || PLATES.includes?(id)
    end

    def asset(key : String)
      @assets[key].dup
    end

    private def paint(index, slot, pose)
      mask = @masks[LAYERS[slot]]
      TILE.times do |row|
        offset = (pose.y.to_i*16 + row)*SIDE + pose.x.to_i*16
        TILE.times do |col|
          src = row*TILE + col
          index[offset + col] = (AREA + slot*PATCH + src).to_u32 if mask[src] == 255
        end
      end
    end

    def compose(input : Hash(String, JSON::Any), legacy : SceneMemory? = nil) : Bytes
      fields = input.dup
      plate = fields.delete("background").try(&.as_s?)
      cover = fields.delete("cover").try(&.as_s?)
      raise ArgumentError.new("invalid plate") unless PLATES.includes?(plate)
      raise ArgumentError.new("invalid shutter") unless {"none", "ninja", "box"}.includes?(cover)
      background = @assets["#{plate}.f32"]
      if legacy
        raise ArgumentError.new("legacy control does not support shutters") unless cover == "none"
        return legacy.compose(fields, plate: background)
      end
      raise ArgumentError.new("expected both observed objects") unless fields.size == 2
      poses = SceneMemory::IDS.map { |id| Pose.parse(fields[id]?.try(&.as_h?), id) }
      raise ArgumentError.new("arm landmarks unavailable") if !poses[0].bend.zero? && !@arm
      affine = !poses.all?(&.grid?)
      bytes = Bytes.new(Packet.size(@channels, affine))
      bytes[0, 4].copy_from((affine ? "SLM2" : "SLM1").to_slice)
      IO::ByteFormat::LittleEndian.encode(@channels.to_u32, bytes[4, 4])
      packet = Packet.new(bytes, @channels)
      packet.layer(0).copy_from(background)
      index = packet.index
      front = poses[0].z > poses[1].z ? 0 : 1
      if affine
        affine_maps(index, poses, front, cover)
      else
        AREA.times { |i| index[i] = i.to_u32 }
        paint(index, 1 - front, poses[1 - front])
        paint(index, front, poses[front])
        paint(index, 2, poses[cover == "ninja" ? 0 : 1]) unless cover == "none"
      end
      visible = packet.used_slots
      LAYERS.each_with_index do |id, slot|
        packet.layer(slot + 1).copy_from(@assets[id + ".f32"]) if visible[slot + 1]
      end
      bytes
    end
  end
end
