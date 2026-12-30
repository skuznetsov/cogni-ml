require "digest/sha256"
require "file_utils"
require "json"
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/metal/process_lease"

private alias Dory = ML::Dory2::Metal
private alias SlotInfo = NamedTuple(slot: Int32, loop: Int32?, logical: Int32, physical: Int32)

private CONTEXT         = 4096
private PREFIX_ROWS     = 4080
private SUFFIX_ROWS     =   16
private COLD_ROWS       = 3072
private HOT_ROWS        = CONTEXT - COLD_ROWS
private VOCAB           = 131072
private SLOTS           = (0..8).to_a
private KV_ROW_BYTES    = Dory::Ops::KV_BYTES_PER_TOKEN
private FULL_SLOT_BYTES = CONTEXT.to_i64 * KV_ROW_BYTES
private COLD_SLOT_BYTES = COLD_ROWS.to_i64 * KV_ROW_BYTES
private LOGIT_ROW_BYTES = VOCAB.to_i64 * sizeof(Float32)
private OUTPUT_BYTES    = SUFFIX_ROWS.to_i64 * LOGIT_ROW_BYTES

private record ReplayArm, replacement : String, output : String
private record ReplacementInput, folder : String, paths : Array(String), digests : Array(String)

private def required_field(object : JSON::Any, key : String, context : String) : JSON::Any
  fields = object.as_h? || raise "#{context} must be a JSON object"
  fields[key]? || raise "Missing #{context}.#{key}"
end

private def json_string(object : JSON::Any, key : String, context : String) : String
  required_field(object, key, context).as_s? || raise "#{context}.#{key} must be a string"
end

private def json_integer(object : JSON::Any, key : String, context : String) : Int32
  required_field(object, key, context).as_i? || raise "#{context}.#{key} must be an integer"
end

private def json_int_array(object : JSON::Any, key : String, context : String) : Array(Int32)
  values = required_field(object, key, context).as_a? || raise "#{context}.#{key} must be an array"
  values.map do |value|
    value.as_i? || raise "#{context}.#{key} contains a non-integer"
  end
end

private def json_string_array(object : JSON::Any, key : String, context : String) : Array(String)
  values = required_field(object, key, context).as_a? || raise "#{context}.#{key} must be an array"
  values.map do |value|
    value.as_s? || raise "#{context}.#{key} contains a non-string"
  end
end

private def parse_ids(path : String) : Array(Int32)
  raw = File.read(path).strip
  fields = raw.split(',')
  raise "IDS_FILE must contain comma-delimited integer token IDs" if fields.empty? || fields.any?(&.strip.empty?)
  ids = fields.map do |field|
    value = field.strip.to_i?
    raise "IDS_FILE contains a non-integer token ID" unless value
    value.not_nil!
  end
  raise "IDS_FILE must contain at least #{CONTEXT} token IDs" if ids.size < CONTEXT
  raise "Token IDs must be in 0..#{VOCAB - 1}" unless ids.all? { |id| id.in?(0...VOCAB) }
  ids
end

private def finite_fp16!(bytes : Bytes, label : String) : Nil
  raise "#{label} has an odd byte count" unless bytes.size.even?
  half = bytes.to_unsafe.as(UInt16*)
  (bytes.size // sizeof(UInt16)).times do |index|
    raise "#{label} contains a nonfinite FP16 value at element #{index}" if half[index] & 0x7c00_u16 == 0x7c00_u16
  end
end

private def validate_capture!(capture_dir : String, ids : Array(Int32), ids_file_tokens : Int32) : NamedTuple(metadata_sha256: String, ids_sha256: String, mapping: Array(SlotInfo), final_logits_sha256: Array(String))
  metadata_path = File.join(capture_dir, "metadata.json")
  raise "CAPTURE must contain metadata.json: #{metadata_path}" unless File.file?(metadata_path)
  metadata_raw = File.read(metadata_path)
  metadata = JSON.parse(metadata_raw)
  context = "capture metadata"

  raise "Unsupported capture schema" unless json_string(metadata, "schema", context) == "dory2-kv-pairs"
  raise "Unsupported capture metadata version" unless json_integer(metadata, "version", context) == 1
  raise "Capture is not Dory2 Q4_K_M" unless json_string(metadata, "model_kind", context) == "Dory2 Q4_K_M"
  raise "Capture loop count is not two" unless json_integer(metadata, "loops", context) == 2
  raise "Capture cache mode is not per_loop" unless json_string(metadata, "cache_mode", context) == "per_loop"
  raise "Capture context is not #{CONTEXT}" unless json_integer(metadata, "context_tokens", context) == CONTEXT
  raise "Capture suffix must contain exactly #{SUFFIX_ROWS} teacher-forced rows" unless json_integer(metadata, "query_steps", context) == SUFFIX_ROWS
  raise "Capture input token count differs from IDS_FILE" unless json_integer(metadata, "ids_file_tokens", context) == ids_file_tokens
  raise "Capture must use exactly #{CONTEXT} IDs" unless json_integer(metadata, "ids_used_tokens", context) == CONTEXT
  raise "Capture KV dtype is not float16" unless json_string(metadata, "kv_dtype", context) == "float16"
  captured_equal = required_field(metadata, "captured_vs_ordinary_logits_bitwise_equal", context).as_bool?
  raise "Capture did not prove ordinary-logit parity" unless captured_equal == true
  unless json_int_array(metadata, "kv_shape", context) == [CONTEXT, 2, 8, 128]
    raise "Capture KV shape must be [#{CONTEXT},2,8,128]"
  end

  ids_sha256 = Digest::SHA256.hexdigest(ids.first(CONTEXT).join(","))
  raise "IDS_FILE does not match capture ids_used_sha256" unless json_string(metadata, "ids_used_sha256", context) == ids_sha256
  final_logits_sha256 = json_string_array(metadata, "final_logits_sha256", context)
  raise "Capture must contain #{SUFFIX_ROWS} final logit digests" unless final_logits_sha256.size == SUFFIX_ROWS
  unless final_logits_sha256.all? { |digest| digest.matches?(/\A[0-9a-fA-F]{64}\z/) }
    raise "Capture final_logits_sha256 contains an invalid SHA256 digest"
  end

  mapping_any = required_field(metadata, "attention_mapping", context)
  mapping_array = mapping_any.as_a? || raise "Capture attention_mapping must be an array"
  parsed_mapping = mapping_array.map_with_index do |entry, index|
    fields = entry.as_h? || raise "Capture attention_mapping[#{index}] must be an object"
    slot = fields["slot"]?.try(&.as_i?) || raise "Capture attention_mapping[#{index}].slot must be an integer"
    logical = fields["logical"]?.try(&.as_i?) || raise "Capture attention_mapping[#{index}].logical must be an integer"
    physical = fields["physical"]?.try(&.as_i?) || raise "Capture attention_mapping[#{index}].physical must be an integer"
    raise "Capture attention_mapping[#{index}] is missing loop" unless fields.has_key?("loop")
    loop_value = fields["loop"].as_i?
    {slot: slot.to_i32, loop: loop_value.try(&.to_i32), logical: logical.to_i32, physical: physical.to_i32}
  end
  unless parsed_mapping.map(&.[:slot]) == SLOTS
    raise "Capture attention_mapping must contain contiguous slots 0 through 8 in order"
  end

  artifacts = required_field(metadata, "artifacts_sha256", context).as_h? || raise "Capture artifacts_sha256 must be an object"
  SLOTS.each do |slot|
    name = "slot#{slot}.kv"
    path = File.join(capture_dir, name)
    raise "Missing full capture file #{path}" unless File.file?(path)
    raise "Wrong full capture size for #{name}: #{File.size(path)}, expected #{FULL_SLOT_BYTES}" unless File.size(path) == FULL_SLOT_BYTES
    expected = artifacts[name]?.try(&.as_s?) || raise "Capture metadata has no SHA256 for #{name}"
    raw = File.read(path)
    bytes = raw.to_slice
    actual = Digest::SHA256.hexdigest(bytes)
    raise "Capture SHA256 mismatch for #{name}" unless actual == expected
    finite_fp16!(bytes, "capture #{name}")
  end

  {metadata_sha256: Digest::SHA256.hexdigest(metadata_raw), ids_sha256: ids_sha256, mapping: parsed_mapping,
   final_logits_sha256: final_logits_sha256}
end

private def validate_live_layout!(layout : ML::Dory2::Layout, captured : Array(SlotInfo)) : Array(SlotInfo)
  raise "Expected a two-loop Dory2 layout" unless layout.loops == 2
  raise "Expected per-loop Dory2 KV cache" unless layout.cache_mode.per_loop?
  raise "Expected exactly nine Dory2 KV slots, got #{layout.kv_slots}" unless layout.kv_slots == 9
  live = layout.layers.select(&.kind.attention?).map do |layer|
    {slot: layer.kv_slot || raise("Attention layer has no KV slot"), loop: layer.loop_index,
     logical: layer.logical, physical: layer.physical}
  end
  raise "Expected nine attention layers, got #{live.size}" unless live.size == 9
  raise "Capture attention_mapping does not match the live model layout" unless live == captured
  live
end

private def preflight_replacement(folder : String) : ReplacementInput
  raise "Replacement folder does not exist: #{folder}" unless Dir.exists?(folder)
  paths = [] of String
  digests = [] of String
  SLOTS.each do |slot|
    name = "slot#{slot}.kv"
    path = File.join(folder, name)
    raise "Missing cold replacement file #{path}" unless File.file?(path)
    size = File.size(path)
    raise "Wrong cold replacement size for #{name}: #{size}, expected #{COLD_SLOT_BYTES}" unless size == COLD_SLOT_BYTES
    raw = File.read(path)
    bytes = raw.to_slice
    finite_fp16!(bytes, "replacement #{name}")
    paths << path
    digests << Digest::SHA256.hexdigest(bytes)
  end
  ReplacementInput.new(folder, paths, digests)
end

module ML::Dory2::Metal
  class Session
    # Replay diagnostics need to alter only the packed cold prefix while
    # leaving the production attention/cache path and all hot rows untouched.
    def kv_projection_replay_view(slot : Int32) : ML::Dory2::View
      raise IndexError.new("Dory2 KV slot #{slot} is out of range") unless slot.in?(0...@kv.size)
      @kv[slot]
    end
  end
end

delay = 0
if ARGV.first?.try(&.starts_with?("--delay="))
  value = ARGV.shift.lchop("--delay=")
  count = value.to_i?
  abort "Expected --delay=0..#{SUFFIX_ROWS - 1}" unless value.matches?(/\A[0-9]+\z/) && count && count.in?(0...SUFFIX_ROWS)
  delay = count
end
abort "Usage: kv_projection_replay [--delay=N] IDS CAPTURE REPLACEMENT_FOLDER OUTPUT.f32 [REPLACEMENT_FOLDER OUTPUT.f32 ...]" unless ARGV.size >= 4 && ARGV.size.even?

ids_path = File.expand_path(ARGV[0])
capture_dir = File.expand_path(ARGV[1])
raise "IDS_FILE does not exist: #{ids_path}" unless File.file?(ids_path)
raise "CAPTURE folder does not exist: #{capture_dir}" unless Dir.exists?(capture_dir)
ids = parse_ids(ids_path)
ids_file_tokens = ids.size

arms = [] of ReplayArm
replacement_inputs = {} of String => ReplacementInput
2.step(by: 2, to: ARGV.size - 1) do |index|
  replacement_arg = ARGV[index]
  output_path = File.expand_path(ARGV[index + 1])
  raise "OUTPUT already exists: #{output_path}" if File.exists?(output_path)
  if replacement_arg != "-"
    replacement_folder = File.expand_path(replacement_arg)
    replacement_inputs[replacement_folder] ||= preflight_replacement(replacement_folder)
  end
  arms << ReplayArm.new(replacement_arg == "-" ? "-" : File.expand_path(replacement_arg), output_path)
end
raise "OUTPUT paths must be distinct" unless arms.map(&.output).uniq.size == arms.size

capture_info = validate_capture!(capture_dir, ids, ids_file_tokens)
protected_paths = [ids_path, File.join(capture_dir, "metadata.json")]
SLOTS.each { |slot| protected_paths << File.join(capture_dir, "slot#{slot}.kv") }
replacement_inputs.each_value { |input| protected_paths.concat(input.paths) }
if arms.any? { |arm| protected_paths.includes?(arm.output) }
  raise "OUTPUT path must not overwrite an IDS, capture, or replacement input file"
end

model_path = ENV["DORY2_Q4_GGUF"]? || raise "Set DORY2_Q4_GGUF to the local Dory2 Q4_K_M GGUF"
lease = ML::Metal::ProcessLease.acquire
begin
  weights = Dory::Weights.new(model_path)
  begin
    raise "Expected quantized Dory2 Q4_K_M weights" unless weights.inspector.quantized?
    session = Dory::Session.new(weights, 2, CONTEXT)
    begin
      live_mapping = validate_live_layout!(session.layout, capture_info[:mapping])
      cold_stage = ML::MetalBuffer.new(COLD_SLOT_BYTES, ML::StorageMode::Shared)
      begin
        arm_results = [] of NamedTuple(replacement: String, output: String, shape: Array(Int32), dtype: String,
          bytes: Int64, sha256: String, cold_slot_sha256: Array(String))
        arms.each do |arm|
          session.reset
          session.append(ids.first(PREFIX_ROWS))
          raise "Native prefix stopped at #{session.position}, expected #{PREFIX_ROWS}" unless session.position == PREFIX_ROWS

          input = if arm.replacement == "-"
                    nil
                  else
                    replacement_inputs[arm.replacement]?
                  end
          output = Bytes.new(OUTPUT_BYTES.to_i32, 0_u8)
          SUFFIX_ROWS.times do |step|
            # Replay the calibration tokens as native single-row steps. Keep
            # their hot KV and recurrent state when switching the cold rows.
            if input && step == delay
              SLOTS.each do |slot|
                raw = File.read(input.paths[slot])
                bytes = raw.to_slice
                raise "Cold replacement size changed for slot #{slot}" unless bytes.size == COLD_SLOT_BYTES
                actual_digest = Digest::SHA256.hexdigest(bytes)
                raise "Cold replacement SHA256 changed for slot #{slot}" unless actual_digest == input.digests[slot]
                cold_stage.contents.as(UInt8*).copy_from(bytes.to_unsafe, COLD_SLOT_BYTES.to_i)
                target = session.kv_projection_replay_view(slot)
                ML::Metal::Dispatch.execute_blit do |blit|
                  blit.copy_buffer(cold_stage, 0, target.buffer, target.offset.to_i32, COLD_SLOT_BYTES.to_i32)
                end
              end
            end
            token = ids[PREFIX_ROWS + step]
            session.append([token], trace: false)
            logits = session.logits
            raise "Invalid logits at teacher-forced step #{step}: expected #{VOCAB}, got #{logits.size}" unless logits.size == VOCAB
            logits.each_with_index do |value, index|
              raise "Nonfinite logit at teacher-forced step #{step}, vocab index #{index}" unless value.finite?
            end
            row_bytes = Slice.new(logits.to_unsafe, logits.size).to_unsafe_bytes
            if arm.replacement == "-" || step < delay
              row_sha256 = Digest::SHA256.hexdigest(row_bytes)
              expected_sha256 = capture_info[:final_logits_sha256][step]
              raise "Native replay logits differ from capture at step #{step}" unless row_sha256 == expected_sha256
            end
            row_bytes.copy_to(output + (step.to_i64 * LOGIT_ROW_BYTES).to_i32)
          end
          raise "Replay ended at #{session.position}, expected #{CONTEXT}" unless session.position == CONTEXT

          output_sha256 = Digest::SHA256.hexdigest(output)
          output_parent = File.dirname(arm.output)
          Dir.mkdir_p(output_parent)
          raise "OUTPUT appeared during replay: #{arm.output}" if File.exists?(arm.output)
          staging = "#{arm.output}.tmp-#{Process.pid}"
          raise "Temporary output already exists: #{staging}" if File.exists?(staging)
          begin
            File.write(staging, output)
            raise "Wrong staged output size for #{staging}" unless File.size(staging) == OUTPUT_BYTES
            File.rename(staging, arm.output)
          ensure
            FileUtils.rm_rf(staging) if File.exists?(staging)
          end

          arm_name = arm.replacement == "-" ? "native" : arm.replacement
          arm_hashes = input ? input.digests : [] of String
          arm_results << {replacement: arm_name, output: arm.output, shape: [SUFFIX_ROWS, VOCAB], dtype: "float32le",
                          bytes: OUTPUT_BYTES, sha256: output_sha256, cold_slot_sha256: arm_hashes}
          puts({arm: arm_results.last, position: session.position, prefix_tokens: PREFIX_ROWS, replacement_delay_rows: delay,
                teacher_forced_suffix_tokens: SUFFIX_ROWS}.to_json)
          STDOUT.flush
        end
        puts({status: "complete", capture: capture_dir, capture_metadata_sha256: capture_info[:metadata_sha256],
              ids_file: ids_path, ids_file_tokens: ids_file_tokens, ids_used_sha256: capture_info[:ids_sha256],
              kv_shape: [CONTEXT, 2, 8, 128], kv_dtype: "float16", slots: SLOTS,
              cold_rows_replaced: COLD_ROWS, hot_rows_preserved: HOT_ROWS, replacement_delay_rows: delay,
              replay_shape: [SUFFIX_ROWS, VOCAB],
              replay_dtype: "float32le", layout: {loops: 2, cache_mode: "per_loop", kv_slots: session.layout.kv_slots,
                                                  attention_mapping: live_mapping}, outputs: arm_results}.to_json)
      ensure
        cold_stage.release
      end
    ensure
      session.close
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
