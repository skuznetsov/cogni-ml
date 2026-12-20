# Prepare a read-only Scene Lab bank from the two registered video observations.
require "../src/ml/models/qwen_image21/studio/scene_memory"

alias MemoryBank = ML::QwenImage21::Studio::SceneMemory

abort "usage: prepare VIDEO_ROOT NEW_OUTPUT CODEC QWEN_DIR IDEOGRAM_DIR" unless ARGV.size == 5
video, root, codec, qwen, ideogram = ARGV.map { |s| File.expand_path(s) }
Dir.mkdir(root)
source = File.join(root, "source")
Dir.mkdir(source)
observations = {"ninja" => "ninja22_072", "box" => "box21_044"}
observations.each do |id, frame|
  File.copy(File.join(video, "crops", "#{frame}.png"), File.join(source, "#{id}.png"))
end
# A neutral plate makes decoder seams and chromatic leakage easy to see.
matte = [220_u8, 218_u8, 211_u8]
ML::PNG.write(File.join(source, "background.png"), Array(UInt8).new(512 * 512 * 3) { |i| matte[i % 3] }, 512, 512)

# One canonical, neutral-padded encoder input per observation. No requested
# destination pose, other observation or scene output is used at import.
padded = File.join(root, "padded")
Dir.mkdir(padded)
observations.each_key do |id|
  input = ML::PNG.read_rgba(File.join(source, "#{id}.png"), max_side: 192)
  abort "invalid source size" unless input[:width] == 192 && input[:height] == 192
  pixels = ML::PNG.read_rgba(File.join(source, "background.png"))[:pixels]
  192.times do |row|
    pixels[((160 + row) * 512 + 160) * 4, 192 * 4].copy_from(input[:pixels][row * 192 * 4, 192 * 4])
  end
  ML::PNG.write(File.join(padded, "#{id}.png"), pixels.to_a, 512, 512, alpha: true)
end

{"qwen" => qwen, "ideogram" => ideogram}.each do |model, weights|
  bank = File.join(root, "bank", model)
  Dir.mkdir_p(bank)
  {192 => observations.keys, 512 => ["background"]}.each do |side, ids|
    {"encode" => {source, "png"}, "decode" => {bank, "f32"}}.each do |mode, (dir, ext)|
      args = [mode, model, weights, side.to_s, bank] + ids.map { |id| File.join(dir, "#{id}.#{ext}") }
      status = Process.run(codec, args, output: STDOUT, error: STDERR)
      abort "#{mode} failed for #{model}" unless status.success?
    end
  end
  Dir.mkdir(File.join(padded, model))
  args = ["encode", model, weights, "512", File.join(padded, model)] + observations.keys.map { |id| File.join(padded, "#{id}.png") }
  abort "context encode failed" unless Process.run(codec, args, output: STDOUT, error: STDERR).success?
  stride = model == "qwen" ? 256 : 512
  size = MemoryBank::CONTEXT
  offset = (MemoryBank::GRID - size) // 2
  observations.each do |id, frame|
    padded_z = File.read(File.join(padded, model, "#{id}.f32")).to_slice
    abort "invalid padded observation" unless padded_z.size == 32 * 32 * stride
    File.open(File.join(bank, "#{id}-context.f32"), "wb") do |f|
      size.times do |row|
        f.write(padded_z[((offset + row) * 32 + offset) * stride, size * stride])
      end
    end
    expected = File.join(video, model, "z", "#{frame}.f32")
    abort "#{model}/#{id} differs from archived observation" unless File.read(expected) == File.read(File.join(bank, "#{id}.f32"))
  end
  puts "#{model}: both observations match the video archive byte for byte"
end
