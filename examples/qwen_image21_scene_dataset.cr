# Offline calibration for the two optional Scene Lab adapters.
require "json"
require "../src/ml/core/png"
require "../src/ml/models/qwen_image21/studio/scene_graph"

alias Graph = ML::QwenImage21::Studio::SceneGraph

def write_case(root : String, key : String, split : String, graph : Graph)
  features = graph.features
  File.open(File.join(root, "features", "#{key}.f32"), "wb") do |file|
    features.each { |f| file.write_bytes(f, IO::ByteFormat::LittleEndian) }
  end
  ML::PNG.write(File.join(root, "frames", "#{key}.png"), graph.rgba(192), 192, 192, alpha: true)
  if split == "test"
    ML::PNG.write(File.join(root, "frames", "#{key}_clear.png"), graph.rgba(192, clear: true), 192, 192, alpha: true)
    mask = Array(UInt8).new(192*192*3, 0_u8)
    192.times do |j|
      192.times do |i|
        h = graph.sample(i + 0.5, j + 0.5)
        k = (j*192 + i)*3
        mask[k + (h.slab ? 0 : 1)] = ((1.0 - h.ball)*h.shadow*255).round.to_u8
        mask[k + 2] = (h.ball*255).round.to_u8
      end
    end
    ML::PNG.write(File.join(root, "masks", "#{key}.png"), mask, 192, 192)
  end
  {key: key, split: split, x: graph.x, y: graph.y, z: graph.z, azimuth: graph.azimuth, elevation: graph.elevation}
end

abort "usage: scene-dataset NEW_ROOT" unless ARGV.size == 1
root = File.expand_path(ARGV.first)
Dir.mkdir(root)
%w(features frames masks).each { |name| Dir.mkdir(File.join(root, name)) }
rng = Random.new(614233)
rows = [] of NamedTuple(key: String, split: String, x: Float64, y: Float64, z: Float64, azimuth: Float64, elevation: Float64)
# Keep a mix of occluded, clipped and fully visible shadows.
{"train" => 180, "val" => 16}.each do |split, count|
  count.times do |i|
    graph = Graph.new(rng.rand(18..174).to_f, rng.rand(18..174).to_f, rng.rand(40..105).to_f,
      rng.rand(-180..180).to_f, rng.rand(30..80).to_f)
    rows << write_case(root, "%s%03d" % {split, i}, split, graph)
  end
end

# Pairs share illumination, change only XY or height, and exercise all four
# slab edges. No test rollouts are used for checkpoint selection.
[
  {52, 88, 78, 52, 30, 78, 12, 45},
  {151, 90, 80, 124, 90, 80, 180, 45},
  {98, 42, 72, 58, 42, 72, 90, 51},
  {155, 148, 80, 86, 148, 80, -104, 50},
  {40, 94, 52, 40, 94, 102, 0, 45},
  {94, 85, 46, 94, 85, 100, 35, 45},
  {116, 50, 57, 116, 50, 103, 85, 38},
  {144, 90, 48, 144, 90, 102, 172, 47},
  {46, 88, 85, 100, 88, 85, 5, 51},
  {114, 61, 81, 110, 111, 81, 78, 46},
  {103, 91, 68, 143, 72, 68, -33, 55},
  {66, 152, 102, 45, 121, 102, -48, 45},
].each_with_index do |pair, i|
  2.times do |j|
    g = Graph.new(pair[j*3].to_f, pair[j*3 + 1].to_f, pair[j*3 + 2].to_f, pair[6].to_f, pair[7].to_f)
    rows << write_case(root, "test%02d%s" % {i, j == 0 ? "a" : "b"}, "test", g)
  end
end
File.write(File.join(root, "rows.json"), rows.to_pretty_json)
