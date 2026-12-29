# Capture the exact BF16 inputs to the output projection. The hook lives
# only in this standalone binary. In particular, keep the batched prompt
# and the same command boundaries as the BF16 reference in gdp_v_screen.
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/metal/process_lease"
require "./activation_quant"
require "digest/sha256"

module ML::Dory2::Metal
  class Weights
    property head_input : View?
    getter head_visits = 0

    def record_head : Nil
      @head_visits += 1
    end
  end

  struct Ops
    def project(name : String, input : View, output : View) : Nil
      if name == "output.weight"
        map("dory2_copy", @weights.head_input.not_nil!, input)
        @weights.record_head
      end
      previous_def
    end
  end
end

private alias M = ML::Dory2::Metal
private alias AQ = Dory2Reference::ActivationQuant
private VOCAB  = 131072
private WIDTH  =   3072
private STRIDE = (1 + VOCAB) * 4
private record Prompt, name : String, ids : Array(Int32), digest : String, teacher : String, rows : Int32

private def read_pair(path : String, teacher : String) : Prompt
  ids = File.read(path).strip.split(/[\s,]+/).map(&.to_i)
  raise "Invalid prompt" unless ids.size.in?(1..448) && ids.all?(&.in?(0...VOCAB))
  digest = Digest::SHA256.hexdigest(ids.to_json)
  rows = File.open(teacher, "rb") do |f|
    raise "Wrong prompt for #{teacher}" unless f.gets == digest
    bytes = f.size - f.pos
    raise "Invalid teacher extent" unless bytes % STRIDE == 0 && (bytes // STRIDE).in?(1..64)
    (bytes // STRIDE).to_i32
  end
  Prompt.new(File.basename(path), ids, digest, teacher, rows)
end

private def collect(session : M::Session, weights : M::Weights, prompt : Prompt,
                    stats : AQ::Moments, raw : IO)
  session.reset
  norm_hash = Digest::SHA256.new
  reference = Bytes.new(VOCAB * 4)
  File.open(prompt.teacher, "rb") do |f|
    raise "Teacher prompt changed" unless f.gets == prompt.digest
    token = 0
    prompt.rows.times do |row|
      expected = f.read_bytes(Int32)
      f.read_fully(reference)
      token = session.append(row == 0 ? prompt.ids : [token])
      logits = session.logits
      unless expected == token && token.in?(0...VOCAB) &&
             reference == logits.to_unsafe.to_slice(logits.size).to_unsafe_bytes &&
             logits.all?(&.finite?) && logits[token] == logits.max
        raise "BF16 teacher mismatch for #{prompt.name} at row #{row}"
      end
      raise "Data after EOS" if token.in?(2, 11) && row + 1 < prompt.rows
      raise "Unexpected projection count" unless weights.head_visits == stats.count + 1
      norm = weights.head_input.not_nil!.buffer.read(WIDTH)
      stats.add(norm)
      bytes = norm.to_unsafe.to_slice(norm.size).to_unsafe_bytes
      norm_hash.update(bytes)
      raw.write(bytes)
    end
    raise "Teacher has trailing bytes" if f.read_byte
  end
  raise "Unexpected position" unless session.position == prompt.ids.size + prompt.rows - 1
  STDERR.puts "verified=#{prompt.name} rows=#{prompt.rows} collected=#{stats.count}"
  {name: prompt.name, digest: prompt.digest, rows: prompt.rows,
   teacher_sha256: File.open(prompt.teacher) { |f| Digest::SHA256.hexdigest(f) },
   result_norm_sha256: norm_hash.hexfinal}
end

abort "Usage: head_moments BF16.gguf NEW_DIR PROMPT.ids TEACHER.bfrows [PROMPT.ids TEACHER.bfrows ...]" unless ARGV.size >= 4 && ARGV.size.even?
model, dest = ARGV.shift(2)
prompts = ARGV.each_slice(2).map { |pair| read_pair(pair[0], pair[1]) }.to_a.sort_by(&.name)
raise "Duplicate prompt" unless prompts.uniq(&.digest).size == prompts.size && prompts.uniq(&.name).size == prompts.size
Dir.mkdir(dest)
model_sha = File.open(model) { |f| Digest::SHA256.hexdigest(f) }
stats = AQ::Moments.new(WIDTH)
lease = ML::Metal::ProcessLease.acquire
begin
  weights = M::Weights.new(model)
  begin
    raise "Expected BF16 teacher" if weights.inspector.quantized?
    buffer = ML::MetalBuffer.new(WIDTH.to_i64 * 4, ML::StorageMode::Shared)
    begin
      weights.head_input = ML::Dory2::View.new(buffer)
      session = M::Session.new(weights, 2, 512)
      begin
        records = File.open(File.join(dest, "norms.f32"), "wb") do |raw|
          prompts.map { |prompt| collect(session, weights, prompt, stats, raw) }
        end
        # Publish the JSON last. An interrupted raw capture cannot be packed.
        File.open(File.join(dest, "moments.json"), "w") do |f|
          {source_gguf_sha256: model_sha, output: stats, prompts: records}.to_json(f)
        end
      ensure
        session.close
      end
    ensure
      buffer.release
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
