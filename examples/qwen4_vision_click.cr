require "json"
require "../benchmarks/image_studio/qwen4_vision_click"

raise ArgumentError.new("usage: qwen4_vision_click READOUT_JSON TAPS_DIR CLICKS_JSON") unless ARGV.size == 3
model = Qwen4VisionClick.new(ARGV[0], ARGV[1])
clicks = JSON.parse(File.read(ARGV[2])).as_a
output = clicks.map do |click|
  id = click["id"].as_s
  values = click["palm"].as_a
  raise ArgumentError.new("invalid palm") unless values.size == 2
  palm = values.map do |v|
    v.as_f? || v.as_i64?.try(&.to_f64) || raise ArgumentError.new("expected numeric palm")
  end
  result = model.click(id, palm)
  {id: id, palm: palm, elbow: result[:elbow], shoulder: result[:shoulder]}
end
puts output.to_json
