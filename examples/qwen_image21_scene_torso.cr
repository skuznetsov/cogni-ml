require "json"
require "../benchmarks/image_studio/scene_torso"

def run_field
  unless (6..7).includes?(ARGV.size)
    raise ArgumentError.new("usage: STUDENT_WEIGHTS CLICK_WEIGHTS TRUNK_WEIGHTS LATENT_DIR REQUESTS_JSON NEW_DIR [REPEATS]")
  end
  student, weights, trunk, latent_dir, requests_path, output_dir = ARGV[0, 6]
  repeats = ARGV[6]?.try { |s| s.to_i? } || (ARGV.size == 6 ? 30 : 0)
  raise ArgumentError.new("repeats must be positive") unless repeats > 0
  requests = JSON.parse(File.read(requests_path)).as_a
  raise ArgumentError.new("empty requests") if requests.empty?
  ids = [] of String
  clicks = [] of Array(Tuple(Float64, Float64))
  requests.each do |request|
    obj = request.as_h
    raise ArgumentError.new("expected id and clicks") unless obj.keys.sort == ["clicks", "id"]
    id = obj["id"].as_s
    raise ArgumentError.new("invalid or duplicate id") unless /\A[a-zA-Z0-9_-]+\z/ =~ id
    raise ArgumentError.new("duplicate id") if ids.includes?(id)
    ids << id
    frame_clicks = obj["clicks"].as_a.map do |click|
      pair = click.as_a
      raise ArgumentError.new("click must have two coordinates") unless pair.size == 2
      coords = pair.map do |v|
        n = case raw = v.raw
            when Int64   then raw.to_f64
            when Float64 then raw
            else              raise ArgumentError.new("click coordinates must be numbers")
            end
        raise ArgumentError.new("click outside image") unless n.finite? && 0 <= n <= 191
        n
      end
      {coords[0], coords[1]}
    end
    raise ArgumentError.new("empty clicks") if frame_clicks.empty?
    clicks << frame_clicks
  end
  model = SceneClickField.new(student, weights)
  torso = SceneTorso.new(trunk)
  inputs = ids.map do |id|
    bytes = File.read(File.join(latent_dir, "#{id}.latent.f32")).to_slice
    raise ArgumentError.new("invalid latent size for #{id}") unless bytes.size == 256 * 64 * 4
    bytes
  end
  # Warm both paths for every input before creating output.
  inputs.each_with_index do |bytes, index|
    field = model.predict(bytes)
    anchor, shoulders = torso.geometry(torso.predict(bytes))
    clicks[index].each { |x, y| SceneClickField.points(field, x, y); torso.points(field, shoulders, x, y) }
  end
  Dir.mkdir(output_dir)
  ids.each_with_index do |id, index|
    bytes = inputs[index]
    frame_clicks = clicks[index]
    base_ms = [] of Float64
    field_ms = [] of Float64
    base_click_ms = [] of Float64
    click_ms = [] of Float64
    field = [] of Float32
    logits = [] of Float32
    anchor = [] of Float64
    shoulders = [] of Array(Float64)
    points = [] of Array(Array(Array(Float64)))
    base_run = -> do
      start = Time.instant
      field = model.predict(bytes)
      base_ms << (Time.instant - start).total_milliseconds
      start = Time.instant
      frame_clicks.map { |x, y| SceneClickField.points(field, x, y) }
      base_click_ms << (Time.instant - start).total_milliseconds / frame_clicks.size
    end
    torso_run = -> do
      start = Time.instant
      field = model.predict(bytes)
      logits = torso.predict(bytes)
      anchor, shoulders = torso.geometry(logits)
      field_ms << (Time.instant - start).total_milliseconds
      start = Time.instant
      points = frame_clicks.map { |x, y| torso.points(field, shoulders, x, y) }
      click_ms << (Time.instant - start).total_milliseconds / frame_clicks.size
    end
    repeats.times do |r|
      if r.even?
        base_run.call
        torso_run.call
      else
        torso_run.call
        base_run.call
      end
    end
    buffer = Bytes.new(4)
    {"field" => field, "trunk" => logits}.each do |name, values|
      File.open(File.join(output_dir, "#{id}.#{name}.f32"), "wb") do |file|
        values.each do |v|
          IO::ByteFormat::LittleEndian.encode(v, buffer)
          file.write(buffer)
        end
      end
    end
    puts({id: id, anchor: anchor, shoulders: shoulders, points: points, base_ms: base_ms,
          field_ms: field_ms, base_click_ms: base_click_ms, click_ms: click_ms}.to_json)
  end
end

begin
  run_field
rescue ex
  STDERR.puts(ex.message)
  exit 1
end
