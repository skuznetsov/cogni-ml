require "json"
require "../benchmarks/image_studio/scene_search_student"

def run_student
  unless (4..5).includes?(ARGV.size)
    raise ArgumentError.new("usage: WEIGHTS LATENT_DIRECTORY FRAMES_JSON NEW_OUTPUT_DIR [REPEATS]")
  end
  weights, latent_dir, frames_path, output_dir = ARGV[0, 4]
  repeats = ARGV[4]?.try(&.to_i) || 20
  raise ArgumentError.new("repeats must be positive") unless repeats > 0
  frames = JSON.parse(File.read(frames_path)).as_a
  raise ArgumentError.new("empty frames") if frames.empty?
  ids = frames.map { |frame| frame["id"].as_s }
  raise ArgumentError.new("invalid or duplicate frame id") unless ids.uniq.size == ids.size &&
                                                                  ids.all? { |id| !!(/\A[a-zA-Z0-9_-]+\z/ =~ id) }
  model = SceneSearchStudent.new(weights)
  # Validate all inputs before creating the output directory.
  inputs = ids.map do |id|
    bytes = File.read(File.join(latent_dir, "#{id}.latent.f32")).to_slice
    raise ArgumentError.new("invalid latent size for #{id}") unless bytes.size == SceneSearchStudent::TOKENS * SceneSearchStudent::LATENT * 4
    bytes
  end
  warmup_scores = inputs.map { |bytes| model.predict(bytes) }
  warmup_points = warmup_scores.map { |scores| SceneSearchStudent.points(scores) }
  # mkdir fails if the destination exists.
  Dir.mkdir(output_dir)
  ids.each_with_index do |id, index|
    bytes = inputs[index]
    scores = warmup_scores[index]
    points = warmup_points[index]
    timings = Array(Float64).new(repeats) do
      start = Time.instant
      scores = model.predict(bytes)
      points = SceneSearchStudent.points(scores)
      (Time.instant - start).total_milliseconds
    end
    timings.sort!
    mid = repeats // 2
    median = repeats.odd? ? timings[mid] : (timings[mid - 1] + timings[mid]) / 2
    p95 = timings[(0.95 * repeats).ceil.to_i - 1]
    File.open(File.join(output_dir, "#{id}.scores.f32"), "wb") do |file|
      scores.each do |score|
        buffer = Bytes.new(4)
        IO::ByteFormat::LittleEndian.encode(score, buffer)
        file.write(buffer)
      end
    end
    puts({id: id, median_ms: median, p95_ms: p95, samples_ms: timings, points: points}.to_json)
  end
end

begin
  run_student
rescue ex
  STDERR.puts(ex.message)
  exit 1
end
