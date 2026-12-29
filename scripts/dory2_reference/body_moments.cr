require "digest/sha256"
require "json"
require "./activation_quant"
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/metal/process_lease"

module ML::Dory2::Metal
  class Weights
    property body_output : View? = nil
    getter body_output_visits = 0

    @body_capture_buffers = {} of Tuple(String, Int32) => Array(View)
    @body_capture_counts = {} of Tuple(String, Int32) => Int32

    def reset_body_capture_counts : Nil
      @body_capture_counts.clear
      @body_output_visits = 0
    end

    def next_body_capture(kind : String, physical : Int32, width : Int32) : View
      key = {kind, physical}
      slot = @body_capture_counts[key]? || 0
      raise "Too many body capture slots for blk.#{physical}.#{kind}" if slot >= 8
      buffers = @body_capture_buffers[key]? || begin
        fresh = [] of View
        @body_capture_buffers[key] = fresh
        fresh
      end
      view = if slot < buffers.size
               buffers[slot]
             else
               fresh = View.new(ML::MetalBuffer.new(width.to_i64 * 4, ML::StorageMode::Shared))
               buffers << fresh
               fresh
             end
      raise "Body capture width changed for blk.#{physical}.#{kind}" unless view.size == width.to_i64 * 4
      @body_capture_counts[key] = slot + 1
      view
    end

    def body_capture_count(kind : String, physical : Int32) : Int32
      @body_capture_counts[{kind, physical}]? || 0
    end

    def body_capture(kind : String, physical : Int32, slot : Int32, width : Int32) : Array(Float32)
      buffers = @body_capture_buffers[{kind, physical}]? || raise "Missing body captures for blk.#{physical}.#{kind}"
      view = buffers[slot]? || raise "Missing body capture slot #{slot} for blk.#{physical}.#{kind}"
      raise "Body capture width mismatch for blk.#{physical}.#{kind}" unless view.size == width.to_i64 * 4
      view.buffer.read(width)
    end

    def record_body_output : Nil
      @body_output_visits += 1
    end

    def release_body_captures : Nil
      @body_capture_buffers.each_value { |views| views.each { |view| view.buffer.release } }
      @body_capture_buffers.clear
      @body_output.try { |view| view.buffer.release }
      @body_output = nil
    end
  end

  struct Ops
    def gdp_projections(prefix : String, input : Rows, mixed : Rows, z : Rows, alpha : Rows, beta : Rows) : Nil
      capture_body("projection", prefix, input, 3072)
      previous_def
    end

    def ffn_up(name : String, input : Rows, output : Rows) : Nil
      capture_body("projection", name, input, 3072)
      previous_def
    end

    def project(name : String, input : Rows, output : Rows) : Nil
      if name.ends_with?("ffn_down.weight")
        capture_body("ffn_down", name, input, 12288)
      elsif name.ends_with?("ssm_out.weight")
        capture_body("ssm_out", name, input, 3072)
      end
      previous_def
    end

    def project(name : String, input : View, output : View) : Nil
      if name == "output.weight"
        target = @weights.body_output || raise "Output moment buffer was not initialized"
        map("dory2_copy", target, input)
        @weights.record_body_output
      end
      previous_def
    end

    private def capture_body(kind : String, name : String, input : Rows, width : Int32) : Nil
      unless input.count > 0 && input.width == width && input.stride == width
        raise "Invalid #{kind} rows for #{name}"
      end
      fields = name.split('.')
      unless fields.size >= 3 && fields[0] == "blk"
        raise "Invalid Dory2 body tensor name #{name}"
      end
      physical = fields[1].to_i32
      target = @weights.next_body_capture(kind, physical, width)
      map("dory2_copy", target, input[input.count - 1])
    end
  end
end

private alias AQ = Dory2Reference::ActivationQuant
private alias M = ML::Dory2::Metal
private VOCAB     = 131072
private WIDTH     =   3072
private FFN_WIDTH =  12288
private STRIDE    = (1 + VOCAB) * 4
private record Prompt, name : String, ids : Array(Int32), digest : String, teacher : String, rows : Int32

private def read_pair(path : String, teacher : String) : Prompt
  ids = File.read(path).strip.split(/[\s,]+/).map(&.to_i)
  unless ids.size.in?(1..448) && ids.all?(&.in?(0...VOCAB))
    raise "Invalid prompt in #{path}"
  end
  digest = Digest::SHA256.hexdigest(ids.to_json)
  rows = File.open(teacher, "rb") do |file|
    raise "Wrong prompt for #{teacher}" unless file.gets == digest
    bytes = file.size - file.pos
    raise "Invalid teacher extent in #{teacher}" unless bytes % STRIDE == 0 && (bytes // STRIDE).in?(1..64)
    (bytes // STRIDE).to_i32
  end
  Prompt.new(File.basename(path), ids, digest, teacher, rows)
end

private def record_capture(weights : M::Weights, layout : ML::Dory2::Layout,
                           stats : Hash(String, AQ::Moments), visits : Hash(String, Array(AQ::Moments)),
                           append_commands : Int32) : Nil
  expected = {} of Int32 => Int32
  layout.layers.each do |layer|
    next if layer.kind.attention?
    expected[layer.physical] = (expected[layer.physical]? || 0) + 1
  end
  expected.each do |physical, occurrences|
    {"projection", "ssm_out", "ffn_down"}.each do |kind|
      next if kind == "ssm_out" && !layout.layers.any? { |layer| layer.physical == physical && layer.kind.gdp? }
      next if kind == "ffn_down" && !layout.layers.any? { |layer| layer.physical == physical && layer.kind.mlp? }
      count = weights.body_capture_count(kind, physical)
      wanted = occurrences * append_commands
      raise "Unexpected #{kind} visits for blk.#{physical}: #{count} != #{wanted}" unless count == wanted
    end
  end

  physical_visits = {} of Int32 => Int32
  layout.layers.each do |layer|
    next if layer.kind.attention?
    occurrence = physical_visits[layer.physical]? || 0
    physical_visits[layer.physical] = occurrence + 1
    projection_key = "blk.#{layer.physical}.projection"
    projection_count = weights.body_capture_count("projection", layer.physical)
    projection = weights.body_capture("projection", layer.physical,
      projection_count - expected[layer.physical] + occurrence, WIDTH)
    stats[projection_key].add(projection)
    visits[projection_key][occurrence].add(projection)

    second = layer.kind.gdp? ? "ssm_out" : "ffn_down"
    second_width = layer.kind.gdp? ? WIDTH : FFN_WIDTH
    second_key = "blk.#{layer.physical}.#{second}"
    second_count = weights.body_capture_count(second, layer.physical)
    activation = weights.body_capture(second, layer.physical,
      second_count - expected[layer.physical] + occurrence, second_width)
    stats[second_key].add(activation)
    visits[second_key][occurrence].add(activation)
  end
end

private def collect(session : M::Session, weights : M::Weights, prompt : Prompt,
                    stats : Hash(String, AQ::Moments), visits : Hash(String, Array(AQ::Moments)), raw : IO) : NamedTuple
  session.reset
  norm_hash = Digest::SHA256.new
  reference = Bytes.new(VOCAB * 4)
  next_token = -1
  File.open(prompt.teacher, "rb") do |file|
    raise "Teacher prompt changed" unless file.gets == prompt.digest
    prompt.rows.times do |row|
      expected = file.read_bytes(Int32)
      file.read_fully(reference)
      weights.reset_body_capture_counts
      next_token = session.append(row == 0 ? prompt.ids : [next_token])
      logits = session.logits
      unless expected == next_token && next_token.in?(0...VOCAB) &&
             reference == logits.to_unsafe.to_slice(logits.size).to_unsafe_bytes &&
             logits.all?(&.finite?) && logits[next_token] == logits.max
        raise "BF16 teacher mismatch for #{prompt.name} at row #{row}"
      end
      raise "Data after EOS" if next_token.in?(2, 11) && row + 1 < prompt.rows
      raise "Unexpected output projection count" unless weights.body_output_visits == 1
      norm = weights.body_output.not_nil!.buffer.read(WIDTH)
      stats["output"].add(norm)
      bytes = norm.to_unsafe.to_slice(norm.size).to_unsafe_bytes
      norm_hash.update(bytes)
      raw.write(bytes)

      commands = row == 0 ? (prompt.ids.size + M::Session::REFERENCE_CHUNK - 1) // M::Session::REFERENCE_CHUNK : 1
      record_capture(weights, session.layout, stats, visits, commands)
    end
    raise "Teacher has trailing bytes" if file.read_byte
  end
  raise "Unexpected position" unless session.position == prompt.ids.size + prompt.rows - 1
  STDERR.puts "verified=#{prompt.name} rows=#{prompt.rows} collected=#{prompt.rows}"
  {name: prompt.name, digest: prompt.digest, rows: prompt.rows,
   teacher_sha256: File.open(prompt.teacher) { |file| Digest::SHA256.hexdigest(file) },
   first_row_source: "last_prompt_token",
   result_norm_sha256: norm_hash.hexfinal}
end

abort "Usage: body_moments BF16.gguf NEW_DIR PROMPT.ids TEACHER.bfrows [PROMPT.ids TEACHER.bfrows ...]" unless ARGV.size >= 4 && ARGV.size.even?
model, dest = ARGV.shift(2)
prompts = ARGV.each_slice(2).map { |pair| read_pair(pair[0], pair[1]) }.to_a.sort_by(&.name)
raise "Duplicate prompt" unless prompts.uniq(&.digest).size == prompts.size && prompts.uniq(&.name).size == prompts.size
Dir.mkdir(dest)
model_sha = File.open(model) { |file| Digest::SHA256.hexdigest(file) }
stats = {"output" => AQ::Moments.new(WIDTH)} of String => AQ::Moments
visits = {} of String => Array(AQ::Moments)
lease = ML::Metal::ProcessLease.acquire
begin
  weights = M::Weights.new(model)
  begin
    raise "Expected BF16 teacher" if weights.inspector.quantized?
    weights.body_output = ML::Dory2::View.new(ML::MetalBuffer.new(WIDTH.to_i64 * 4, ML::StorageMode::Shared))
    session = M::Session.new(weights, 2, 512)
    begin
      physical_visits = {} of Int32 => Int32
      session.layout.layers.each do |layer|
        next if layer.kind.attention?
        projection_key = "blk.#{layer.physical}.projection"
        unless stats.has_key?(projection_key)
          stats[projection_key] = AQ::Moments.new(WIDTH)
          visits[projection_key] = [] of AQ::Moments
        end
        second = layer.kind.gdp? ? "ssm_out" : "ffn_down"
        second_width = layer.kind.gdp? ? WIDTH : FFN_WIDTH
        second_key = "blk.#{layer.physical}.#{second}"
        unless stats.has_key?(second_key)
          stats[second_key] = AQ::Moments.new(second_width)
          visits[second_key] = [] of AQ::Moments
        end
        occurrence = physical_visits[layer.physical]? || 0
        physical_visits[layer.physical] = occurrence + 1
        visits[projection_key] << AQ::Moments.new(WIDTH) if visits[projection_key].size <= occurrence
        visits[second_key] << AQ::Moments.new(second_width) if visits[second_key].size <= occurrence
      end
      records = File.open(File.join(dest, "norms.f32"), "wb") do |raw|
        prompts.map { |prompt| collect(session, weights, prompt, stats, visits, raw) }
      end
      File.open(File.join(dest, "moments.json"), "w") do |file|
        {source_gguf_sha256: model_sha, prompts: records, stats: stats, visit_stats: visits}.to_json(file)
      end
    ensure
      session.close
    end
  ensure
    weights.release_body_captures
    weights.close
  end
ensure
  lease.close
end
