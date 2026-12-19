# Convert the frontal Yale B crop to a balanced 192px lighting panel.
require "json"
require "../src/ml/core/png_decode"

abort "usage: prepare-yale CroppedYalePNG OUTPUT_ROOT" unless ARGV.size == 2
source, root = ARGV
frames = File.join(root, "input", "frames")
Dir.mkdir_p(frames)
files = Hash(Int32, Hash(Tuple(Int32, Int32), String)).new { |h, id| h[id] = Hash(Tuple(Int32, Int32), String).new }
Dir.glob(File.join(source, "yaleB*_P00A*E*.png")).each do |path|
  m = /\AyaleB(\d{2})_P00A([+-]\d{3})E([+-]\d{2})\.png\z/.match(File.basename(path)) || raise "Invalid filename"
  id, az, el = m[1].to_i, m[2].to_i, m[3].to_i
  next unless az.abs <= 65 && (-25..55).includes?(el)
  raise "Duplicate direction" if files[id].has_key?({az, el})
  files[id][{az, el}] = path
end
ids = files.keys.sort
raise "Unexpected identity roster" unless ids == (1..39).to_a - [14]
angles = files[1].keys.select { |a| ids.all? { |id| files[id].has_key?(a) } }.sort_by { |a| {a[1], a[0]} }
raise "Expected 30 common in-range lights" unless angles.size == 30
rows = ids.flat_map do |id|
  split = id >= 34 ? "test" : id >= 30 ? "val" : "train"
  angles.map do |a|
    path = files[id][a]
    image = ML::PNG.read_gray8(path, max_side: 192)
    raise "Unexpected Yale crop dimensions" unless image[:width] == 168 && image[:height] == 192
    key = File.basename(path, ".png").tr("+-", "pm")
    # Edge extension preserves every camera sample and the original aspect ratio.
    rgb = Array(UInt8).new(192 * 192 * 3) do |i|
      y, x = (i // 3).divmod(192)
      image[:pixels][y * 168 + (x - 12).clamp(0, 167)]
    end
    ML::PNG.write(File.join(frames, key + ".png"), rgb, 192, 192)
    {key: key, id: id, az: a[0], el: a[1], split: split, archive_path: "CroppedYalePNG/" + File.basename(path)}
  end
end
File.write(File.join(root, "input", "rows.json"), rows.to_pretty_json + "\n")
puts "Prepared #{rows.size} images of #{ids.size} subjects"
