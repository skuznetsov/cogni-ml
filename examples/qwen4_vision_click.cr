require "json"
require "../benchmarks/image_studio/qwen4_vision_click"

unless ARGV.size == 3 || (ARGV.size == 5 && ARGV[3] == "--benchmark")
  raise ArgumentError.new("usage: qwen4_vision_click READOUT_JSON TAPS_DIR CLICKS_JSON [--benchmark N]")
end
iterations = ARGV.size == 5 ? ARGV[4].to_i : nil
raise ArgumentError.new("benchmark iterations must be positive") if iterations && iterations <= 0

model = Qwen4VisionClick.new(ARGV[0], ARGV[1])
clicks = JSON.parse(File.read(ARGV[2])).as_a.map do |click|
  id = click["id"].as_s
  values = click["palm"].as_a
  raise ArgumentError.new("invalid palm") unless values.size == 2
  palm = values.map do |v|
    v.as_f? || v.as_i64?.try(&.to_f64) || raise ArgumentError.new("expected numeric palm")
  end
  {id: id, palm: palm}
end

if iterations
  raise ArgumentError.new("benchmark requires clicks") if clicks.empty?
  # Populate the same per-frame cache used by interactive clicks before timing.
  expected = clicks.map { |click| model.click(click[:id], click[:palm]) }
  timings = [] of Float64
  iterations.times do
    clicks.each_with_index do |click, index|
      start = Time.instant
      result = model.click(click[:id], click[:palm])
      elapsed = (Time.instant - start).total_milliseconds
      raise "benchmark output changed" unless result == expected[index]
      timings << elapsed
    end
  end
  timings.sort!
  count = timings.size
  median = (timings[(count - 1) // 2] + timings[count // 2]) / 2
  p95 = timings[(0.95 * count).ceil.to_i - 1]
  puts({count: count, min_ms: timings.first, median_ms: median, p95_ms: p95,
        clicks_per_iteration: clicks.size, outputs_verified: true}.to_json)
else
  output = clicks.map do |click|
    result = model.click(click[:id], click[:palm])
    {id: click[:id], palm: click[:palm], elbow: result[:elbow], shoulder: result[:shoulder]}
  end
  puts output.to_json
end
