# Replay captured BF16-normalized inputs through each selected GDP block.
# Usage: gdp_block_replay MODEL.gguf INPUT_DIR OUT_DIR [GDP_V_TRIAL_DIR]
require "digest/sha256"
require "json"
require "set"
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/metal/process_lease"
require "./gdp_v_trial"

private alias DoryMetal = ML::Dory2::Metal
private alias VisitInput = NamedTuple(physical: Int32, logical: Int32, file: String, sha256: String)
private alias PromptInput = NamedTuple(input: String, ids: Array(Int32), visits: Array(VisitInput))
private alias VisitOutput = NamedTuple(physical: Int32, logical: Int32, y: String, output: String, gate: String)
private alias PromptOutput = NamedTuple(input: String, rows: Int32, visits: Array(VisitOutput))
private alias ProjectionOutput = NamedTuple(physical: Int32, type: String, sha256: String)
private INPUT_WIDTH              = 3072
private MAX_INPUT_MANIFEST_BYTES = 16_i64 * 1024 * 1024

private def sha256_file(path : String) : String
  File.open(path, "rb") { |file| Digest::SHA256.hexdigest(file) }
end

private def sha256_bytes(bytes : Bytes) : String
  Digest::SHA256.hexdigest(bytes)
end

private def json_int32(value : JSON::Any, label : String) : Int32
  integer = value.as_i64
  unless 0_i64 <= integer <= Int32::MAX.to_i64
    raise ArgumentError.new("Invalid #{label}")
  end
  integer.to_i32
end

private def json_sha256(value : JSON::Any, label : String) : String
  digest = value.as_s
  raise ArgumentError.new("Invalid #{label} SHA-256") unless /\A[0-9a-f]{64}\z/.matches?(digest)
  digest
end

private def basename!(name : String, label : String) : String
  unless !name.empty? && File.basename(name) == name && name != "." && name != ".."
    raise ArgumentError.new("Invalid #{label} basename")
  end
  name
end

private def parse_inputs(root : String) : {String, String, String, Array(PromptInput)}
  path = File.join(root, "gdp_block_inputs.json")
  raise ArgumentError.new("Input manifest must not be a symlink") if File.symlink?(path)
  raise ArgumentError.new("Input manifest is missing or not a regular file") unless File.file?(path)
  raise ArgumentError.new("Input manifest exceeds the size guard") if File.info(path).size > MAX_INPUT_MANIFEST_BYTES

  raw = File.read(path)
  document = JSON.parse(raw)
  raise ArgumentError.new("Unsupported GDP block input version") unless document["version"].as_i64 == 1
  raise ArgumentError.new("GDP block input width must be 3072") unless document["width"].as_i64 == INPUT_WIDTH
  raise ArgumentError.new("GDP block inputs must be float32") unless document["dtype"].as_s == "float32"
  raise ArgumentError.new("GDP block input byte order must be little endian") unless document["endianness"].as_s == "little"
  raise ArgumentError.new("GDP block input order must be row-major") unless document["order"].as_s == "row-major"
  model_sha = json_sha256(document["model_sha256"], "input model")
  mapping_sha = json_sha256(document["mapping_model_sha256"], "mapping model")

  prompts = [] of PromptInput
  seen_inputs = Set(String).new
  document["prompts"].as_a.each do |prompt|
    input = basename!(prompt["input"].as_s, "prompt input")
    raise ArgumentError.new("Prompt input must include the .ids suffix") unless input.ends_with?(".ids")
    raise ArgumentError.new("Duplicate prompt input #{input}") unless seen_inputs.add?(input)

    ids = prompt["ids"].as_a.map_with_index do |item, index|
      token = item.as_i64
      unless 0_i64 <= token < 131072
        raise ArgumentError.new("Invalid token ID at #{input}[#{index}]")
      end
      token.to_i32
    end
    raise ArgumentError.new("Wrong prompt row count for #{input}") unless prompt["rows"].as_i64 == ids.size
    unless ids.size.in?(1..DoryMetal::Session::REFERENCE_CHUNK)
      raise ArgumentError.new("Prompt #{input} has #{ids.size} rows; replay supports 1..#{DoryMetal::Session::REFERENCE_CHUNK}")
    end

    visits = [] of VisitInput
    seen_pairs = Set(Tuple(Int32, Int32)).new
    prompt["visits"].as_a.each do |item|
      physical = json_int32(item["physical"], "physical layer")
      logical = json_int32(item["logical"], "logical layer")
      pair = {physical, logical}
      raise ArgumentError.new("Duplicate GDP visit #{physical}/#{logical} in #{input}") unless seen_pairs.add?(pair)
      file = basename!(item["file"].as_s, "visit payload")
      raise ArgumentError.new("Visit payload must use .f32") unless file.ends_with?(".f32")
      expected_file = "#{input}.blk#{physical}.visit#{logical}.f32"
      raise ArgumentError.new("Unexpected visit payload name for #{input}: #{file}") unless file == expected_file
      visits << {physical: physical, logical: logical, file: file,
                 sha256: json_sha256(item["sha256"], "visit payload")}
    end
    raise ArgumentError.new("Prompt #{input} has no GDP visits") if visits.empty?
    prompts << {input: input, ids: ids, visits: visits}
  end
  raise ArgumentError.new("Input manifest has no prompts") if prompts.empty?
  {sha256_bytes(raw.to_slice), model_sha, mapping_sha, prompts}
end

private def validate_visit_layout!(layout : ML::Dory2::Layout, prompts : Array(PromptInput)) : Array(ML::Dory2::Layer)
  first = prompts.first
  pairs = first[:visits].map { |visit| {visit[:physical], visit[:logical]} }
  physicals = first[:visits].map(&.[:physical]).uniq.sort
  unless physicals.size == 13 && pairs.size == 17
    raise ArgumentError.new("Expected 13 selected GDP tensors and 17 logical visits, got #{physicals.size}/#{pairs.size}")
  end
  expected = layout.layers.select { |layer| layer.kind.gdp? && physicals.includes?(layer.physical) }
  expected_pairs = expected.map { |layer| {layer.physical, layer.logical} }
  unless pairs == expected_pairs
    raise ArgumentError.new("Input GDP visits do not match the model's logical layout")
  end
  raise ArgumentError.new("Input visit selection contains a non-GDP layer") unless expected.all?(&.kind.gdp?)
  if physicals.any? { |physical| expected.count { |layer| layer.physical == physical } > 2 }
    raise ArgumentError.new("A selected GDP tensor has more than two logical visits")
  end

  prompts.each do |prompt|
    current = prompt[:visits].map { |visit| {visit[:physical], visit[:logical]} }
    raise ArgumentError.new("GDP visit selection differs for #{prompt[:input]}") unless current == expected_pairs
  end
  expected
end

private def read_visit_values(root : String, visit : VisitInput, rows : Int32) : Array(Float32)
  path = File.join(root, visit[:file])
  raise ArgumentError.new("Visit payload must not be a symlink: #{visit[:file]}") if File.symlink?(path)
  raise ArgumentError.new("Visit payload is missing or not a regular file: #{visit[:file]}") unless File.file?(path)
  expected_values = rows.to_i64 * INPUT_WIDTH
  expected_bytes = expected_values * sizeof(Float32)
  raise ArgumentError.new("Wrong visit payload size for #{visit[:file]}") unless File.info(path).size == expected_bytes
  bytes = Bytes.new(expected_bytes.to_i)
  File.open(path, "rb") { |file| file.read_fully(bytes) }
  raise ArgumentError.new("Visit payload digest mismatch for #{visit[:file]}") unless sha256_bytes(bytes) == visit[:sha256]
  values = Array(Float32).new(expected_values.to_i)
  index = 0_i64
  while index < expected_values
    value = IO::ByteFormat::LittleEndian.decode(Float32, bytes[index * 4, 4])
    raise ArgumentError.new("Nonfinite normalized input in #{visit[:file]} at #{index}") unless value.finite?
    values << value
    index += 1
  end
  values
end

private def write_f32(root : String, name : String, values : Array(Float32)) : String
  path = File.join(root, name)
  temp = "#{path}.tmp"
  raise ArgumentError.new("Output already exists: #{name}") if File.exists?(path) || File.exists?(temp)
  begin
    File.open(temp, "wb", perm: 0o600) do |file|
      values.each do |value|
        raise ArgumentError.new("Cannot write nonfinite replay output #{name}") unless value.finite?
        file.write_bytes(value, IO::ByteFormat::LittleEndian)
      end
    end
    File.rename(temp, path)
  ensure
    File.delete(temp) if File.exists?(temp)
  end
  sha256_file(path)
end

private def write_tensor(root : String, name : String, bytes : Bytes) : String
  path = File.join(root, name)
  temp = "#{path}.tmp"
  raise ArgumentError.new("Output already exists: #{name}") if File.exists?(path) || File.exists?(temp)
  begin
    File.open(temp, "wb", perm: 0o600) { |file| file.write(bytes) }
    File.rename(temp, path)
  ensure
    File.delete(temp) if File.exists?(temp)
  end
  sha256_bytes(bytes)
end

private def prepare_output_dir(path : String, input_root : String) : String
  raise ArgumentError.new("Output directory must not be a symlink") if File.symlink?(path)
  if Dir.exists?(path)
    resolved = File.realpath(path)
    raise ArgumentError.new("Output directory must be empty") unless Dir.children(resolved).empty?
  else
    Dir.mkdir_p(path, 0o700)
    resolved = File.realpath(path)
  end
  raise ArgumentError.new("Output directory must differ from input directory") if resolved == input_root
  resolved
end

module ML::Dory2::Metal
  # Script-only diagnostic entry point. The production Session surface remains unchanged.
  class Session
    def replay_gdp_block(layer : ML::Dory2::Layer, input_values : Array(Float32)) : NamedTuple(y: Array(Float32), output: Array(Float32), gate: Array(Float32))
      ensure_live!
      unless layer.kind.gdp? && input_values.size % 3072 == 0
        raise ArgumentError.new("Invalid diagnostic GDP replay input")
      end
      count = (input_values.size // 3072).to_i32
      unless count.in?(1..REFERENCE_CHUNK)
        raise ArgumentError.new("Diagnostic GDP replay rows outside 1..#{REFERENCE_CHUNK}")
      end
      reserve_rows(count)
      slot = layer.state_slot || raise ArgumentError.new("GDP visit has no state slot")
      block = @gdp[slot]
      prefix = "blk.#{layer.physical}."
      byte_count = input_values.size.to_i64 * sizeof(Float32)
      input_buffer = ML::MetalBuffer.from_array(input_values, ML::StorageMode::Shared)
      y_buffer = ML::MetalBuffer.new(byte_count, ML::StorageMode::Shared)
      output_buffer = ML::MetalBuffer.new(byte_count, ML::StorageMode::Shared)
      gate_buffer = ML::MetalBuffer.new(3072_i64 * sizeof(Float32), ML::StorageMode::Shared)
      begin
        input = Rows.new(View.new(input_buffer), count, 3072, 3072)
        y_copy = View.new(y_buffer)
        projected = Rows.new(View.new(output_buffer), count, 3072, 3072)
        gate_copy = View.new(gate_buffer)
        mod = @mods[layer.logical]?
        command do |op|
          block.reset(op.encoder)
          mixed, z, alpha, beta = gdp_inputs(layer, count, rows(:delta, count))
          op.gdp_projections(prefix, input, mixed, z, alpha, beta)
          y = gdp_core(op, prefix, layer, mixed, z, alpha, beta)
          op.map("dory2_copy", y_copy, y.storage)
          op.project(prefix + "ssm_out.weight", y, projected)
          op.map("dory2_copy", gate_copy, mod.not_nil!.gate) if mod
        end
        y_values = y_buffer.read(input_values.size)
        projected_values = output_buffer.read(input_values.size)
        scale = if mod
                  raw_gate = gate_buffer.read(3072)
                  Array(Float32).new(3072) { |index| 1.0_f32 + raw_gate[index] }
                else
                  Array(Float32).new(3072, 1.0_f32)
                end
        output_values = Array(Float32).new(projected_values.size) do |index|
          projected_values[index] * scale[index % 3072]
        end
        unless y_values.all?(&.finite?) && output_values.all?(&.finite?) && scale.all?(&.finite?)
          raise ArgumentError.new("Nonfinite GDP replay result at #{layer.physical}/#{layer.logical}")
        end
        {y: y_values, output: output_values, gate: scale}
      ensure
        gate_buffer.release
        output_buffer.release
        y_buffer.release
        input_buffer.release
      end
    end
  end
end

abort "Usage: gdp_block_replay MODEL.gguf INPUT_DIR OUT_DIR [GDP_V_TRIAL_DIR]" unless ARGV.size.in?(3..4)

begin
  model_path = File.realpath(ARGV[0])
  input_root = File.realpath(ARGV[1])
  raise ArgumentError.new("Input directory is missing") unless Dir.exists?(input_root)
  output_root = prepare_output_dir(ARGV[2], input_root)
  v_root = ARGV[3]?.try { |path| File.realpath(path) }
  raise ArgumentError.new("GDP V trial directory is missing") if ARGV[3]? && !v_root

  inputs_sha, expected_model_sha, mapping_model_sha, prompts = parse_inputs(input_root)
  model_sha = sha256_file(model_path)

  STDOUT.sync = true
  lease = ML::Metal::ProcessLease.acquire
  begin
    weights = DoryMetal::Weights.new(model_path)
    begin
      if weights.inspector.quantized?
        raise ArgumentError.new("Q4 model SHA does not match mapping_model_sha256") unless model_sha == mapping_model_sha
      else
        raise ArgumentError.new("BF16 model SHA does not match model_sha256") unless model_sha == expected_model_sha
      end
      raise ArgumentError.new("GDP V overlay requires a quantized Q4 model") if v_root && !weights.inspector.quantized?

      layout = weights.inspector.config.layout(2, ML::Dory2::CacheMode::PerLoop)
      layers = validate_visit_layout!(layout, prompts)
      physicals = layers.map(&.physical).uniq.sort
      physicals.each do |physical|
        tensor = weights.inspector.tensor("blk.#{physical}.attn_v.weight")
        if weights.inspector.quantized? && !tensor.type.q6_k?
          raise ArgumentError.new("Selected mapping V tensor is not Q6_K at physical #{physical}")
        end
      end

      overlay_sha256 : String? = nil
      if v_root
        overlay_manifest_path = File.join(v_root, "manifest.json")
        overlay_sha256 = sha256_file(overlay_manifest_path)
        overlay_manifest = Dory2Reference::GDPVTrial::Manifest.new(v_root)
        overlay_manifest.validate_layout!(layout)
        unless overlay_manifest.tensors.map(&.physical_id).sort == physicals &&
               overlay_manifest.visits == layers.map { |layer| {layer.physical, layer.logical} }
          raise ArgumentError.new("GDP V overlay must cover all 13 selected tensors and 17 logical visits")
        end
        weights.install_gdp_v_trial(v_root)
        raise ArgumentError.new("GDP V overlay manifest changed during install") unless sha256_file(overlay_manifest_path) == overlay_sha256
      end
      context = prompts.max_of(&.[:ids].size)
      session = DoryMetal::Session.new(weights, 2, context)
      begin
        prompt_outputs = [] of PromptOutput
        prompts.each do |prompt|
          session.reset
          visits_out = [] of VisitOutput
          prompt[:visits].each do |visit|
            values = read_visit_values(input_root, visit, prompt[:ids].size)
            layer = layers.find { |candidate| candidate.physical == visit[:physical] && candidate.logical == visit[:logical] } ||
                    raise ArgumentError.new("Unknown GDP visit #{visit[:physical]}/#{visit[:logical]}")
            result = session.replay_gdp_block(layer, values)
            stem = "#{prompt[:input]}.blk#{visit[:physical]}.visit#{visit[:logical]}"
            y_sha = write_f32(output_root, "#{stem}.y.f32", result[:y])
            output_sha = write_f32(output_root, "#{stem}.output.f32", result[:output])
            gate_sha = write_f32(output_root, "#{stem}.gate.f32", result[:gate])
            visits_out << {physical: visit[:physical], logical: visit[:logical],
                           y: y_sha, output: output_sha, gate: gate_sha}
          end
          prompt_outputs << {input: prompt[:input], rows: prompt[:ids].size, visits: visits_out}
          STDERR.puts "#{prompt[:input]}: rows=#{prompt[:ids].size} visits=#{visits_out.size}"
        end

        projections = [] of ProjectionOutput
        physicals.each do |physical|
          name = "blk.#{physical}.ssm_out.weight"
          tensor = weights.inspector.tensor(name)
          unless tensor.dims == [3072_i64, 3072_i64]
            raise ArgumentError.new("Unexpected ssm_out shape for #{name}")
          end
          if weights.inspector.quantized? && !tensor.type.q4_k? && !tensor.type.q6_k?
            raise ArgumentError.new("Unexpected quantized ssm_out type #{tensor.type} for #{name}")
          end
          bytes = Bytes.new(tensor.data_bytes.to_i)
          weights.inspector.gguf.read_tensor_range(tensor, 0_i64, bytes)
          digest = write_tensor(output_root, "#{physical}.out", bytes)
          type_name = if tensor.type.q4_k?
                        "Q4_K"
                      elsif tensor.type.q6_k?
                        "Q6_K"
                      else
                        tensor.type.to_s
                      end
          projections << {physical: physical, type: type_name, sha256: digest}
        end

        manifest = {
          version:        1,
          model_sha256:   model_sha,
          inputs_sha256:  inputs_sha,
          overlay_sha256: overlay_sha256,
          prompts:        prompt_outputs,
          projections:    projections,
        }
        manifest_path = File.join(output_root, "gdp_block_replay.json")
        temp_manifest = "#{manifest_path}.tmp"
        File.open(temp_manifest, "w", perm: 0o600) { |file| file.puts manifest.to_json }
        File.rename(temp_manifest, manifest_path)
        puts manifest_path
      ensure
        session.close
      end
    ensure
      weights.close
    end
  ensure
    lease.close
  end
rescue ex
  STDERR.puts "gdp_block_replay: #{ex.message}"
  exit 1
end
