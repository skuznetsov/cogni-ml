# Re-detect the tabletop arm from the source image. No coordinates from
# Studio or the former hand-placed control enter the detector.
require "../src/ml/core/png_decode"
require "../src/ml/models/qwen_image21/studio/scene_arm"

private alias Arm = ML::QwenImage21::Studio::SceneArm

private def rgba(path)
  image = ML::PNG.read_rgba(path, max_side: Arm::SIZE)
  abort "wrong input dimensions" unless image[:width] == Arm::SIZE && image[:height] == Arm::SIZE
  image[:pixels]
end

private def landmarks(arm)
  {arm.elbow, arm.palm, arm.shoulder, arm.body}
end

private def challenge(mask, arm, dx, dy, mirror)
  tile = Arm::SIZE
  moved = Bytes.new(mask.size) do |i|
    x = (mirror ? tile - 1 - i % tile : i % tile) - dx
    y = i // tile - dy
    x.in?(0...tile) && y.in?(0...tile) ? mask[y*tile + x] : 0_u8
  end
  abort "clipped test input" unless moved.count(255) == mask.count(255)
  new_arm = Arm.detect(moved) || abort "lost arm"
  abort "wrong arm orientation" unless new_arm.side == (mirror ? -arm.side : arm.side)
  errors = landmarks(arm).zip(landmarks(new_arm)).map do |p, q|
    x = mirror ? tile - (p.x + dx) : p.x + dx
    Math.hypot(q.x - x, q.y - p.y - dy)
  end
  abort "landmarks did not follow mask" if errors.max > 1e-6
  errors.max
end

abort "usage: arm_probe STUDY_DIR [CROPS_DIR]" unless ARGV.size.in?(1..2)
root = ARGV[0]
mask = Arm.foreground(rgba(File.join(root, "source", "ninja.png")))
arm = Arm.detect(mask) || abort "missing registered arm"
%w[qwen ideogram].each do |codec|
  bank = rgba(File.join(root, "bank", codec, "ninja-cutout.png"))
  abort "mask changed for #{codec}" unless mask.each_with_index.all? { |v, i| v == bank[4*i + 3] }
  path = File.join(root, "arm", codec, "rig.json")
  abort "Studio disagrees with source" unless JSON.parse(File.read(path)) == JSON.parse(arm.to_json)
end
landmarks(arm).each do |p|
  abort "point outside silhouette" if mask[p.y.floor.to_i*Arm::SIZE + p.x.floor.to_i].zero?
end
errors = {challenge(mask, arm, -11, -8, false), challenge(mask, arm, 0, 0, true), challenge(mask, arm, -11, -8, true)}
# Quantization of a resampled silhouette can move the contour crest.
# Check the hand and elbow against their independently scaled locations.
scale_errors = {0.5, 0.65, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98}.map do |scale|
  size = Arm::SIZE
  center = size / 2
  scaled = Bytes.new(mask.size) do |i|
    x = ((i % size + 0.5 - center)/scale + center).floor.to_i
    y = ((i // size + 0.5 - center)/scale + center).floor.to_i
    x.in?(0...size) && y.in?(0...size) ? mask[y*size + x] : 0_u8
  end
  result = Arm.detect(scaled) || abort "lost scaled arm"
  { {arm.elbow, result.elbow}, {arm.palm, result.palm} }.map do |p, q|
    Math.hypot(q.x - center - scale*(p.x - center), q.y - center - scale*(p.y - center))
  end
end
times = Array.new(101) { Time.measure { Arm.detect(mask) }.total_milliseconds }
# No landmark ground truth exists for the other views. Report coverage only.
files = ARGV[1]?.try { |dir| Dir.glob(File.join(dir, "ninja*.png")).sort } || [] of String
matches = files.select { |file| Arm.detect(Arm.foreground(rgba(file))) }.map { |file| File.basename(file) }
puts ({arm: arm, foreground: mask.count(255), max_transform_error_px: errors.max,
       max_scaled_elbow_error_px: scale_errors.max_of(&.[0]), max_scaled_palm_error_px: scale_errors.max_of(&.[1]),
       median_detection_ms: times.sort[50], views: files.size, detections: matches}).to_pretty_json
