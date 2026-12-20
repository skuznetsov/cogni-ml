# Offline import for the two registered tabletop views. All future poses use
# the same object codes. No destination texture enters an object encode.
require "../src/ml/core/png_decode"
require "file_utils"

module CutoutImport
  extend self
  SIZE    = 192
  SIDE    = 512
  OBJECTS = %w[ninja-cutout box-cutout shutter]

  def write(path, rgba, size)
    ML::PNG.write(path, rgba.to_a, size, size, alpha: true)
  end

  def raster(size, &block : Int32, Int32 -> Tuple(Int32, Int32, Int32))
    pixels = Bytes.new(size * size * 4, 255_u8)
    size.times do |y|
      size.times do |x|
        rgb = yield x, y
        3.times { |c| pixels[(y * size + x) * 4 + c] = rgb[c].clamp(0, 255).to_u8 }
      end
    end
    pixels
  end

  # This backlit view has one connected dark silhouette. Seed on the
  # torso so the dark window frame and furniture are never selected.
  def silhouette!(rgba : Bytes)
    dark = Bytes.new(SIZE * SIZE) do |i|
      y = i // SIZE
      luma = (rgba[i*4].to_i + 2 * rgba[i*4 + 1].to_i + rgba[i*4 + 2].to_i) // 4
      (luma < (y < 96 ? 104 : 126) ? 1 : 0).to_u8
    end
    queue = [92 * SIZE + 95]
    dark[queue.first] = 2_u8
    head = 0
    while head < queue.size
      at = queue[head]
      head += 1
      x, y = at % SIZE, at // SIZE
      {-1, 0, 1}.each do |dy|
        {-1, 0, 1}.each do |dx|
          next unless (x + dx).in?(0...SIZE) && (y + dy).in?(0...SIZE)
          i = at + dy*SIZE + dx
          if dark[i] == 1
            dark[i] = 2_u8
            queue << i
          end
        end
      end
    end
    abort "unexpected registered silhouette" unless queue.size.in?(11000..21000) && dark[31*SIZE + 44] == 2 && dark[7*SIZE + 4] != 2
    dark.each_with_index { |v, i| rgba[i*4, 4].fill(0_u8) if v != 2 }
    puts "ninja foreground pixels: #{queue.size} / #{SIZE*SIZE}"
  end

  def inputs(root)
    dir = File.join(root, "layers")
    Dir.mkdir(dir)
    items = {} of String => Bytes
    %w[ninja box].each do |id|
      img = ML::PNG.read_rgba(File.join(root, "source", "#{id}.png"), max_side: SIZE)
      abort "invalid observation" unless img[:width] == SIZE && img[:height] == SIZE
      rgba = img[:pixels]
      silhouette!(rgba) if id == "ninja"
      items[id] = rgba
    end
    items["shutter"] = raster(SIZE) do |x, y|
      d = {x, y, SIZE - 1 - x, SIZE - 1 - y}.min
      d.in?(6..8) ? {201, 164, 97} : {45, 66, 73}
    end
    items.each do |id, img|
      key = id == "shutter" ? id : "#{id}-cutout"
      write(File.join(dir, "#{key}-proxy.png"), img, SIZE)
      # Discard the original exterior before encoding. This neutral fill never
      # becomes part of the visible layer. It supplies the encoder context.
      input = img.dup
      (SIZE * SIZE).times do |i|
        input[i*4, 4].copy_from(Bytes[158, 162, 161, 255]) if img[i*4 + 3] == 0
      end
      write(File.join(dir, "#{key}.png"), input, SIZE)
    end
    # Two new, spatially varying test plates. Both are encoded by themselves.
    slate = raster(SIDE) do |x, y|
      grain = (x*83 + y*103 + x*y*11) % 9 - 4
      line = (x + y*2) % 71 < 4 || (x*2 - y) % 71 < 4 ? 15 : 0
      v = (7 * Math.sin((x - 2*y)*0.02)).round.to_i + grain + line
      {103 + v, 146 + v, 166 + v}
    end
    sand = raster(SIDE) do |x, y|
      grain = (x*31 + y*23 + x*y*53) % 13 - 6
      wave = y + 6 * Math.sin(x/36.0) + 2 * Math.sin(x/12.0 + y/18.0)
      v = (5 * Math.cos(wave/9.0) + 5 * Math.sin(wave*0.68)).round.to_i + grain - (wave % 54 < 2 ? 15 : 0)
      {211 + v, 182 + v, 143 + v}
    end
    write(File.join(dir, "slate.png"), slate, SIDE)
    write(File.join(dir, "sand.png"), sand, SIDE)
  end

  def run(root, codec, qwen, ideogram)
    dir = File.join(root, "layers")
    {"qwen" => qwen, "ideogram" => ideogram}.each do |model, weights|
      bank = File.join(root, "bank", model)
      stage = File.join(dir, model)
      Dir.mkdir(stage)
      {SIZE => OBJECTS, SIDE => %w[slate sand]}.each do |size, keys|
        args = ["encode", model, weights, size.to_s, stage] + keys.map { |id| File.join(dir, "#{id}.png") }
        abort "layer encode failed" unless Process.run(codec, args, output: STDOUT, error: STDERR).success?
        args = ["decode", model, weights, size.to_s, stage] + keys.map { |id| File.join(stage, "#{id}.f32") }
        abort "layer decode failed" unless Process.run(codec, args, output: STDOUT, error: STDERR).success?
      end
      abort "box changed at import" unless File.read(File.join(stage, "box-cutout.f32")) == File.read(File.join(bank, "box.f32"))
      (OBJECTS + %w[slate sand]).each do |id|
        File.copy(File.join(stage, "#{id}.f32"), File.join(bank, "#{id}.f32"))
        preview = OBJECTS.includes?(id) ? File.join(dir, "#{id}-proxy.png") : File.join(stage, "#{id}.png")
        File.copy(preview, File.join(bank, "#{id}.png"))
      end
    end
  end
end

abort "usage: prepare ROOT CODEC QWEN_DIR IDEOGRAM_DIR" unless ARGV.size == 4
root, codec, qwen, ideogram = ARGV.map { |p| File.expand_path(p) }
CutoutImport.inputs(root)
CutoutImport.run(root, codec, qwen, ideogram)
