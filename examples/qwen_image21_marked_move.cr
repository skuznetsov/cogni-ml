# Predict all variants from a shadowed source, known geometry and an unmarked
# calibration set. Only the optional diagnostic reads extra encodings of
# unmarked scenes at both poses. Neither path reads marked targets or RGB.
require "json"
require "../src/ml/models/qwen_image21/studio/marked_transport"
require "../src/ml/models/qwen_image21/studio/scene_adapter"

alias Transport = ML::QwenImage21::Studio::MarkedTransport

def read_floats(path : String, n : Int32)
  raise ArgumentError.new("Invalid tensor size: #{path}") unless File.size(path) == n*4
  File.open(path, "rb") do |f|
    Array(Float32).new(n) do
      v = f.read_bytes(Float32, IO::ByteFormat::LittleEndian)
      raise ArgumentError.new("Nonfinite input: #{path}") unless v.finite?
      v
    end
  end
end

# Test only. Change the quality of the unmarked prediction and the spatial
# support independently, holding the input encoding and movement fixed.
def full_difference(source, base_a, base_b, dx, dy, gate : Array(Float32)? = nil)
  raise "Expected whole tokens" unless dx % 16 == 0 && dy % 16 == 0
  channels = source.size//144
  result = base_b.dup
  144.times do |i|
    x, y = i % 12 - dx//16, i//12 - dy//16
    next unless 0 <= x < 12 && 0 <= y < 12
    channels.times do |ch|
      j = (y*12 + x)*channels + ch
      w = gate ? gate[i] : 1_f32
      result[i*channels + ch] += w*(source[j] - base_a[j])
    end
  end
  result
end

abort "usage: marked_move ROOT qwen|ideogram ADAPTER_DIR [BLANK_PLATES_DIR]" unless ARGV.size.in?(3, 4)
bases = ARGV[3]?
root, codec, weights = ARGV.first(3)
adapter = ML::QwenImage21::Studio::SceneAdapter.load(weights, codec)
baseline = adapter.baseline_copy
dir = File.join(bases || root, "out", codec)
Dir.mkdir_p(dir)
seen = Set(String).new
JSON.parse(File.read(File.join(root, "rows.json"))).as_a.each do |row|
  next unless row["split"].as_s == "test"
  key = row["key"].as_s
  raise ArgumentError.new("Invalid scene id") unless key.matches?(/\At[0-9]{2}\z/) && seen.add?(key)
  source = read_floats("#{root}/z/#{codec}/#{key}_a.f32", baseline.size)
  fields = {"a", "b"}.map do |phase|
    name = "#{key}_#{phase}.f32"
    features = read_floats("#{root}/features/#{name}", 96*96*6)
    visibility = read_floats("#{root}/visibility/#{name}", 96*96*2)
    {features, Transport::Support.pool(features, visibility)}
  end
  dx, dy, dz = row["dx"].as_i, row["dy"].as_i, row["dz"].as_i
  next if bases && (dx % 16 != 0 || dy % 16 != 0)
  movement = Transport.new(fields[0][1], fields[1][1], dx, dy, dx + row["sx"].as_f*dz, dy + row["sy"].as_f*dz)
  start = Time.instant
  pred_a, pred_b = fields.map { |pair| adapter.predict(pair[0]) }
  projection = Time.instant
  variants = movement.predict(source, baseline, pred_a, pred_b)
  if bases
    blank_a, blank_b = {"a", "b"}.map do |pose|
      read_floats("#{bases}/z/#{codec}/#{key}_#{pose}.f32", baseline.size)
    end
    # Hold the complete destination base fixed and vary only the support
    # of the decoration. Match the original face gate before growing a halo.
    gate = fields[1][1].object.map { |v| Math.min(1_f32, v*8_f32) }
    halo = Array.new(144) do |i|
      x, y = i % 12, i//12
      inside = (Math.max(0, y - 1)..Math.min(11, y + 1)).any? do |j|
        (Math.max(0, x - 1)..Math.min(11, x + 1)).any? { |k| gate[j*12 + k] > 0 }
      end
      inside ? 1_f32 : 0_f32
    end
    variants = {
      "blank_face"     => full_difference(source, blank_a, blank_b, dx, dy, gate),
      "blank_halo"     => full_difference(source, blank_a, blank_b, dx, dy, halo),
      "predicted_full" => full_difference(source, pred_a, pred_b, dx, dy),
      "blank_gated"    => movement.predict(source, baseline, blank_a, blank_b)["residual"],
      "blank_full"     => full_difference(source, blank_a, blank_b, dx, dy),
    }
  end
  finish = Time.instant
  variants.each do |method, z|
    File.open(File.join(dir, "#{key}_#{method}.f32"), "wb") do |f|
      z.each { |v| f.write_bytes(v, IO::ByteFormat::LittleEndian) }
    end
  end
  puts({key: key, codec: codec, projection_ms: (projection - start).total_milliseconds,
        transport_ms: (finish - projection).total_milliseconds}.to_json)
end
abort "No test cases" if seen.empty?
