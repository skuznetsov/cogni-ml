require "json"
require "digest/sha256"
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/models/dory2/inspector"
require "../../src/ml/metal/process_lease"

private alias Metal = ML::Dory2::Metal
private alias DoryInspector = ML::Dory2::Inspector
private alias VisitRecord = NamedTuple(physical: Int32, logical: Int32, file: String, sha256: String,
  delta_file: String, delta_sha256: String)
private alias PromptRecord = NamedTuple(input: String, rows: Int32, ids: Array(Int32), visits: Array(VisitRecord))

# Diagnostic-only hook: the production Session can trace only one row. Copy
# each native prefill batch before its scratch is reused, then let the original
# GDP implementation run unchanged. The delta control omits the hidden stream.
class ML::Dory2::Metal::Session
  private def capture_block_value(op : Ops, name : String, value : View) : Nil
    full = @trace[name] ||= allocate(@context * 3072, shared: true)
    raise "GDP capture buffer is too small for #{name}" if value.size > full.size
    destination = View.new(full.buffer, full.offset, value.size)
    op.map("dory2_copy", destination, value)
  end

  private def gdp(op : Ops, prefix : String, layer : Layer, x : Rows, output : Rows, trace : Bool, *,
                  residual_target : Rows? = nil, residual_gate : View? = nil) : Bool
    capture_block_value(op, "block-input-#{layer.logical}", x.storage)
    # This diagnostic needs the materialized projection even for one row.
    previous_def(op, prefix, layer, x, output, trace, residual_target: nil, residual_gate: nil)
    capture_block_value(op, "block-projection-#{layer.logical}", output.storage)
    if mod = @mods[layer.logical]?
      capture_block_value(op, "block-gate-#{layer.logical}", mod.gate)
    end
    false
  end

  def block_input_values(logical : Int32, rows : Int32) : Array(Float32)
    block_capture_values("block-input-#{logical}", rows * 3072)
  end

  def block_projection_values(logical : Int32, rows : Int32) : Array(Float32)
    block_capture_values("block-projection-#{logical}", rows * 3072)
  end

  def block_gate_values(logical : Int32) : Array(Float32)?
    name = "block-gate-#{logical}"
    return unless @trace.has_key?(name)
    block_capture_values(name, 3072)
  end

  private def block_capture_values(name : String, count : Int32) : Array(Float32)
    view = @trace[name]? || raise "Missing GDP capture #{name}"
    raise "Invalid GDP capture size for #{name}" unless count > 0 && count.to_i64 * 4 <= view.size
    view.buffer.read(count)
  end
end

private def file_sha256(path : String) : String
  File.open(path) { |io| Digest::SHA256.hexdigest(io) }
end

private def write_f32(path : String, values : Array(Float32)) : String
  temp = "#{path}.tmp"
  raise "Output already exists: #{path}" if File.exists?(path) || File.exists?(temp)
  File.open(temp, "wb", perm: 0o600) do |io|
    values.each { |value| io.write_bytes(value, IO::ByteFormat::LittleEndian) }
  end
  raise "Wrong GDP payload size" unless File.size(temp) == values.size.to_i64 * sizeof(Float32)
  File.rename(temp, path)
  file_sha256(path)
end

abort "Usage: gdp_block_inputs BF16.gguf Q4_K_M.gguf NEW_DIR PROMPT.ids ..." unless ARGV.size >= 4
bf16_model, q4_model, dir = ARGV[0], ARGV[1], ARGV[2]
paths = ARGV[3..]
abort "Expected .ids prompt files" unless paths.all?(&.ends_with?(".ids"))
abort "Duplicate prompt input name" if paths.map { |path| File.basename(path) }.uniq.size != paths.size

sequences = paths.map do |path|
  ids = File.read(path).strip.split(/[\s,]+/).map do |part|
    part.to_i? || raise ArgumentError.new("Invalid token ID in #{path}")
  end
  unless ids.size.in?(1..Metal::Session::REFERENCE_CHUNK) && ids.all?(&.in?(0...131072))
    abort "Invalid input sequence in #{path} (one BF16 prefill chunk is at most #{Metal::Session::REFERENCE_CHUNK} rows)"
  end
  ids
end

abort "Duplicate prompt tokens" unless sequences.uniq.size == sequences.size
Dir.mkdir_p(dir, 0o700)
abort "Capture directory must be empty" unless Dir.children(dir).empty?
manifest_path = File.join(dir, "gdp_block_inputs.json")

lease = ML::Metal::ProcessLease.acquire
begin
  q4_inspector = DoryInspector.new(q4_model)
  begin
    abort "Expected a quantized Q4_K_M mapping model" unless q4_inspector.quantized?
    q4_inspector.config.validate_4b!
    q4_layout = q4_inspector.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers
    q4_gdp = q4_layout.select(&.kind.gdp?)
    q4_physical = q4_gdp.map(&.physical).uniq.sort
    q4_candidates = q4_physical.select do |physical|
      q4_inspector.tensor("blk.#{physical}.attn_v.weight").type.q6_k?
    end
    q4_candidates.sort!
    abort "Expected 13 Q6_K GDP V candidates, found #{q4_candidates.size}" unless q4_candidates.size == 13
    q4_visits = q4_gdp.select { |layer| q4_candidates.includes?(layer.physical) }
    abort "Expected 17 logical GDP visits, found #{q4_visits.size}" unless q4_visits.size == 17
    abort "Duplicate logical GDP visit" unless q4_visits.map(&.logical).uniq.size == 17
    visit_counts = q4_visits.group_by(&.physical)
    unless visit_counts.keys.sort == q4_candidates && visit_counts.values.all? { |visits| visits.size.in?(1..2) }
      raise "Q6_K GDP V candidate visit mapping is inconsistent"
    end

    weights = Metal::Weights.new(bf16_model)
    begin
      abort "Expected BF16 capture weights" if weights.inspector.quantized?
      weights.inspector.config.validate_4b!
      unless weights.inspector.config.pattern == q4_inspector.config.pattern
        raise "BF16 and Q4_K_M model layer patterns differ"
      end
      bf16_visits = weights.inspector.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers
        .select(&.kind.gdp?).select { |layer| q4_candidates.includes?(layer.physical) }
      unless bf16_visits.map { |layer| {layer.logical, layer.physical} } ==
               q4_visits.map { |layer| {layer.logical, layer.physical} }
        raise "BF16 and Q4_K_M GDP V visit layouts differ"
      end

      model_digest = file_sha256(bf16_model)
      mapping_digest = file_sha256(q4_model)
      session = Metal::Session.new(weights, 2, sequences.max_of(&.size))
      begin
        layers = session.layout.layers.select do |layer|
          layer.kind.gdp? && q4_candidates.includes?(layer.physical)
        end
        unless layers.map { |layer| {layer.logical, layer.physical} } ==
                 q4_visits.map { |layer| {layer.logical, layer.physical} }
          raise "BF16 Session GDP V visit coverage mismatch"
        end
        unless session.default_chunk == Metal::Session::REFERENCE_CHUNK
          raise "Expected native BF16 prefill chunk size #{Metal::Session::REFERENCE_CHUNK}"
        end

        prompt_records = [] of PromptRecord
        sequences.each_with_index do |ids, prompt_index|
          input_name = File.basename(paths[prompt_index])
          session.reset
          raise "Session reset did not clear position" unless session.position == 0

          # One untruncated batch preserves the production prefill reduction order.
          session.append(ids)
          raise "Session position mismatch after native prefill" unless session.position == ids.size

          visit_records = layers.map do |layer|
            normalized = session.block_input_values(layer.logical, ids.size)
            projection = session.block_projection_values(layer.logical, ids.size)
            gate = session.block_gate_values(layer.logical)
            unless normalized.size == ids.size * 3072 && normalized.all?(&.finite?) &&
                   projection.size == ids.size * 3072 && projection.all?(&.finite?)
              raise "Invalid GDP capture at physical #{layer.physical}, logical #{layer.logical}"
            end
            if gate
              raise "Invalid GDP gate" unless gate.size == 3072 && gate.all?(&.finite?)
              projection.each_index { |index| projection[index] *= 1.0_f32 + gate[index % 3072] }
              raise "Nonfinite GDP delta at logical #{layer.logical}" unless projection.all?(&.finite?)
            end
            stem = "#{input_name}.blk#{layer.physical}.visit#{layer.logical}"
            input_file, delta_file = "#{stem}.f32", "#{stem}.delta.f32"
            {physical: layer.physical, logical: layer.logical,
             file: input_file, sha256: write_f32(File.join(dir, input_file), normalized),
             delta_file: delta_file, delta_sha256: write_f32(File.join(dir, delta_file), projection)}
          end
          prompt_records << {input: input_name, rows: ids.size, ids: ids, visits: visit_records}
          STDERR.puts "#{input_name}: rows=#{ids.size} physical=#{q4_candidates.size} visits=#{layers.size} native_prefill=true"
        end

        manifest = {
          version:              1,
          model_sha256:         model_digest,
          mapping_model_sha256: mapping_digest,
          width:                3072,
          dtype:                "float32",
          endianness:           "little",
          order:                "row-major",
          capture:              "native BF16 prefill; complete prompt from position zero",
          block_output:         "ssm_out projection multiplied by 1 + gate; hidden stream excluded",
          prompts:              prompt_records,
        }
        temp_manifest = "#{manifest_path}.tmp"
        abort "Temporary manifest already exists: #{temp_manifest}" if File.exists?(temp_manifest)
        File.open(temp_manifest, "w", perm: 0o600) { |io| io.puts manifest.to_json }
        File.rename(temp_manifest, manifest_path)
        puts manifest_path
      ensure
        session.close
      end
    ensure
      weights.close
    end
  ensure
    q4_inspector.close
  end
ensure
  lease.close
end
