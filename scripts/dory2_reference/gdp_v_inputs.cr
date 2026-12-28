require "json"
require "digest/sha256"
require "file_utils"
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/models/dory2/inspector"
require "../../src/ml/metal/process_lease"

private alias Metal = ML::Dory2::Metal
private alias DoryInspector = ML::Dory2::Inspector
private alias VisitRecord = NamedTuple(physical: Int32, logical: Int32, file: String, sha256: String)
private alias PromptRecord = NamedTuple(input: String, ids: Array(Int32), visits: Array(VisitRecord))

private def file_sha256(path : String) : String
  File.open(path) { |io| Digest::SHA256.hexdigest(io) }
end

abort "Usage: gdp_v_inputs BF16.gguf Q4_K_M.gguf NEW_DIR ROWS PROMPT.ids ..." unless ARGV.size >= 5
bf16_model, q6_model, dir = ARGV[0], ARGV[1], ARGV[2]
rows = ARGV[3].to_i
abort "Invalid capture length" unless rows.in?(1..1024)
paths = ARGV[4..]
abort "Duplicate prompt input name" if paths.map { |path| File.basename(path) }.uniq.size != paths.size

sequences = paths.map do |path|
  ids = File.read(path).strip.split(/[\s,]+/).map(&.to_i)
  unless ids.size.in?((rows + 2)..Metal::Session::MAX_CONTEXT) && ids.all?(&.in?(0...131072))
    abort "Invalid input or too few tokens in #{path} (need at least #{rows + 2})"
  end
  ids
end

Dir.mkdir_p(dir)
manifest_path = File.join(dir, "gdp_v_inputs.json")
abort "Output manifest already exists: #{manifest_path}" if File.exists?(manifest_path)

lease = ML::Metal::ProcessLease.acquire
begin
  q6_inspector = DoryInspector.new(q6_model)
  begin
    abort "Expected a quantized Q4_K_M mapping model" unless q6_inspector.quantized?
    q6_layout = q6_inspector.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers
    q6_gdp_physical = q6_layout.select(&.kind.gdp?).map(&.physical).uniq
    q6_physical = q6_gdp_physical.select do |physical|
      q6_inspector.tensor("blk.#{physical}.attn_v.weight").type.q6_k?
    end
    q6_physical.sort!
    abort "Expected 13 Q6_K GDP V matrices, found #{q6_physical.size}" unless q6_physical.size == 13

    weights = Metal::Weights.new(bf16_model)
    begin
      abort "Expected BF16 capture weights" if weights.inspector.quantized?
      unless weights.inspector.config.pattern == q6_inspector.config.pattern
        abort "BF16 and Q4_K_M model layer patterns differ"
      end
      model_digest = File.open(bf16_model) { |io| Digest::SHA256.hexdigest(io) }
      q6_digest = File.open(q6_model) { |io| Digest::SHA256.hexdigest(io) }
      session = Metal::Session.new(weights, 2, sequences.max_of(&.size), trace_projection_inputs: true)
      begin
        layers = session.layout.layers.select do |layer|
          layer.kind.gdp? && q6_physical.includes?(layer.physical)
        end
        visits_by_physical = layers.group_by(&.physical)
        unless visits_by_physical.keys.sort == q6_physical && layers.size == 17
          raise "Q6_K GDP V visit coverage mismatch: physical=#{visits_by_physical.keys.sort}, visits=#{layers.size}"
        end
        if visits_by_physical.values.any? { |visits| visits.size < 1 || visits.size > 2 }
          raise "Expected one or two logical visits per Q6_K GDP V matrix"
        end
        raise "Duplicate logical GDP visit" unless layers.map(&.logical).uniq.size == layers.size

        prompt_records = [] of PromptRecord
        sequences.each_with_index do |ids, prompt_index|
          input_name = File.basename(paths[prompt_index])
          session.reset
          prefix_rows = ids.size - rows
          session.append(ids.first(prefix_rows)) if prefix_rows > 0

          temp_paths = {} of Int32 => String
          final_paths = {} of Int32 => String
          writers = {} of Int32 => File
          layers.each do |layer|
            name = "#{input_name}.blk#{layer.physical}.visit#{layer.logical}.f32"
            final_path = File.join(dir, name)
            temp_path = "#{final_path}.tmp"
            if File.exists?(final_path) || File.exists?(temp_path)
              raise "Output data file already exists: #{final_path}"
            end
            temp_paths[layer.logical] = temp_path
            final_paths[layer.logical] = final_path
            writers[layer.logical] = File.open(temp_path, "wb", perm: 0o600)
          end

          captured_rows = Hash(Int32, Int32).new(0)
          begin
            ids.last(rows).each do |token|
              session.append([token], trace: true)
              trace = session.trace_values
              layers.each do |layer|
                values = trace["projection-#{layer.logical}"]?
                unless values && values.size == 3072 && values.all?(&.finite?)
                  raise "Invalid normalized GDP projection input at physical #{layer.physical}, logical #{layer.logical}"
                end
                values.each { |value| writers[layer.logical].write_bytes(value, IO::ByteFormat::LittleEndian) }
                captured_rows[layer.logical] += 1
              end
            end
          ensure
            writers.each_value(&.close)
          end

          visit_records = [] of VisitRecord
          layers.each do |layer|
            unless captured_rows[layer.logical]? == rows
              raise "Wrong captured row count for logical visit #{layer.logical}"
            end
            temp_path = temp_paths[layer.logical]
            expected_bytes = rows.to_i64 * 3072 * sizeof(Float32)
            unless File.size(temp_path) == expected_bytes
              raise "Wrong raw payload size for logical visit #{layer.logical}"
            end
            digest = file_sha256(temp_path)
            File.rename(temp_path, final_paths[layer.logical])
            visit_records << {physical: layer.physical, logical: layer.logical,
                              file: File.basename(final_paths[layer.logical]), sha256: digest}
          end
          prompt_records << {input: input_name, ids: ids, visits: visit_records}
          STDERR.puts "#{input_name}: rows=#{rows} physical=#{q6_physical.size} visits=#{layers.size}"
        end

        manifest = {
          version:              1,
          model_sha256:         model_digest,
          mapping_model_sha256: q6_digest,
          rows:                 rows,
          width:                3072,
          dtype:                "float32",
          endianness:           "little",
          order:                "row-major",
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
    q6_inspector.close
  end
ensure
  lease.close
end
