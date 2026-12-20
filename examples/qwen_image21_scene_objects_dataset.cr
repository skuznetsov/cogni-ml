# Offline VAE targets and held-out interventions for the multi-object editor.
require "json"
require "../src/ml/core/png"
require "../src/ml/models/qwen_image21/studio/scene_objects"

alias Objects = ML::QwenImage21::Studio::SceneObjects
alias Pose = Objects::Pose

abort "usage: scene-objects-dataset NEW_ROOT [--probes]" unless ARGV.size == 1 || (ARGV.size == 2 && ARGV[1] == "--probes")
root = File.expand_path(ARGV.first)
Dir.mkdir(root)
%w(features frames masks).each { |name| Dir.mkdir(File.join(root, name)) }
rows = [] of JSON::Any

def save_scene(root, rows, name, split, poses, az, el)
  graph = Objects.new(poses, az, el)
  File.open(File.join(root, "features", "#{name}.f32"), "wb") do |file|
    graph.features.each { |v| file.write_bytes(v, IO::ByteFormat::LittleEndian) }
  end
  ML::PNG.write(File.join(root, "frames", "#{name}.png"), graph.rgba(192), 192, 192, alpha: true)
  if split == "test"
    ML::PNG.write(File.join(root, "frames", "#{name}_clear.png"), graph.rgba(192, clear: true), 192, 192, alpha: true)
    mask = Array(UInt8).new(192*192*3, 0_u8)
    192.times do |j|
      192.times do |i|
        h = graph.sample(i + 0.5, j + 0.5)
        uncast = graph.sample(i + 0.5, j + 0.5, clear: true)
        k = (j*192 + i)*3
        mask[k] = case h.id
                  when "jade"   then 1_u8
                  when "amber"  then 2_u8
                  when "violet" then 3_u8
                  else               0_u8
                  end
        mask[k + 1] = ((uncast.light - h.light)*255).round.to_u8
        mask[k + 2] = h.slab ? 1_u8 : 0_u8
      end
    end
    ML::PNG.write(File.join(root, "masks", "#{name}.png"), mask, 192, 192)
  end
  objects = poses.map { |p| {id: p.id, x: p.x, y: p.y, z: p.z, angle: p.angle} }
  rows << JSON.parse({key: name, split: split, objects: objects, azimuth: az, elevation: el}.to_json)
end

if ARGV.size == 1
  rng = Random.new(1247206)
  {"train" => 512, "val" => 32}.each do |split, count|
    count.times do |i|
      poses = %w(jade amber violet).map do |id|
        Pose.new(id, rng.rand(24..168).to_f, rng.rand(24..168).to_f, rng.rand(40..105).to_f, rng.rand(-180..180).to_f)
      end
      # Include partial and nearly complete occlusions at varied depth.
      if i % 4 == 0
        p, q = poses[0], poses[1]
        poses[1] = Pose.new(q.id, (p.x + rng.rand(-25..25)).clamp(24.0, 168.0),
          (p.y + rng.rand(-18..18)).clamp(24.0, 168.0), q.z, q.angle)
      end
      save_scene(root, rows, "%s%03d" % {split, i}, split, poses,
        rng.rand(-180..180).to_f, rng.rand(30..80).to_f)
    end
  end
else
  violet = Pose.new("violet", 145.0, 45.0, 69.0, -35.0)
  amber = Pose.new("amber", 99.0, 88.0, 40.0, 0.0)
  # Isolate the occluding surface, shadow motion on an unchanged object,
  # in-plane rotation, and directional light on the same receivers.
  [
    {"cast", 48, 88, 88, 0, 0, 38},
    {"move", 48, 142, 88, 0, 0, 38},
    {"spin", 48, 88, 88, 90, 0, 38},
    {"light", 48, 88, 88, 0, 55, 38},
    {"low", 48, 88, 54, 0, 0, 38},
    {"split", 45, 95, 72, -30, -25, 56},
  ].each do |p|
    jade = Pose.new("jade", p[1].to_f, p[2].to_f, p[3].to_f, p[4].to_f)
    save_scene(root, rows, p[0], "test", [jade, amber, violet], p[5].to_f, p[6].to_f)
  end
  [0, 19].each do |offset|
    [50, 105].each do |z|
      key = (offset == 0 ? "full" : "partial") + (z == 50 ? "_jade" : "_amber")
      poses = [Pose.new("jade", 96.0, 96.0, 84.0, 0.0), Pose.new("amber", 96.0 + offset, 96.0, z.to_f, 0.0), violet]
      save_scene(root, rows, key, "test", poses, 0.0, 55.0)
    end
  end
end
File.write(File.join(root, "schema"), "objects-v2\n")
File.write(File.join(root, "rows.json"), rows.to_pretty_json)
