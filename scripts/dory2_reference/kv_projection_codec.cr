require "./kv_residual_codec"
require "digest/sha256"
require "json"
require "file_utils"

alias KVCodec = Dory2Reference::KVResidualCodec

ROWS                   = 4096
COLD_ROWS              = 3072
SIDES                  =    2
HEADS                  =    8
WIDTH                  =  128
EXPECTED_CAPTURE_BYTES = ROWS * SIDES * HEADS * WIDTH * sizeof(UInt16)
EXPECTED_OUTPUT_BYTES  = COLD_ROWS * SIDES * HEADS * WIDTH * sizeof(UInt16)
DEFAULT_LANGUAGES      = [
  "english", "python", "cpp", "manual", "kernel", "cpp2", "manual3",
  "cpp4", "russian", "kernel2", "manual2", "kernel3",
]

record SlotResult,
  record_bytes : Int32,
  packed_bytes : Int32,
  packed_sha256 : String,
  tail_histogram : Array(Int32),
  wide_records : Int32,
  wide_pages_32 : Array(Int32),
  source_sha256 : String,
  output_sha256 : String

def sha256(path : String) : String
  Digest::SHA256.hexdigest(File.read(path))
end

def write_metadata(path : String, language : String, capture_path : String,
                   capture_meta_sha : String, ids_sha : String,
                   source_hashes : Hash(String, String),
                   output_hashes : Hash(String, String),
                   slots : Hash(Int32, SlotResult),
                   complete : Bool) : Nil
  total_wide = slots.values.sum(&.wide_records)
  json = JSON.build(indent: 2) do |builder|
    builder.object do
      builder.field "schema", "dory2-refined-compact-p8-preparation"
      builder.field "version", 1
      builder.field "status", complete ? "complete" : "validated_subset"
      builder.field "complete", complete
      builder.field "language", language
      builder.field "source_capture", capture_path
      builder.field "capture_metadata_sha256", capture_meta_sha
      builder.field "ids_used_sha256", ids_sha
      builder.field "capture_rows", ROWS
      builder.field "cold", COLD_ROWS
      builder.field "shape" do
        builder.array { [COLD_ROWS, SIDES, HEADS, WIDTH].each { |v| builder.scalar(v) } }
      end
      builder.field "dtype", "float16-le"
      builder.field "codec", "native KVResidualCodec.encode_p8(compact=true, refine=true)"
      builder.field "record_bytes" do
        builder.object { slots.each { |slot, item| builder.field "slot#{slot}.kv", item.record_bytes } }
      end
      builder.field "packed_bytes" do
        builder.object { slots.each { |slot, item| builder.field "slot#{slot}.kv", item.packed_bytes } }
      end
      builder.field "packed_sha256" do
        builder.object { slots.each { |slot, item| builder.field "slot#{slot}.kv", item.packed_sha256 } }
      end
      builder.field "wide_records", total_wide
      builder.field "source_sha256" do
        builder.object { source_hashes.each { |name, digest| builder.field name, digest } }
      end
      builder.field "artifacts_sha256" do
        builder.object { output_hashes.each { |name, digest| builder.field name, digest } }
      end
      builder.field "slots" do
        builder.object do
          slots.each do |slot, item|
            builder.field slot.to_s do
              builder.object do
                builder.field "record_bytes", item.record_bytes
                builder.field "record_count", COLD_ROWS * SIDES * HEADS
                builder.field "packed_bytes", item.packed_bytes
                builder.field "packed_sha256", item.packed_sha256
                builder.field "tail_histogram" do
                  builder.array { item.tail_histogram.each { |count| builder.scalar(count) } }
                end
                builder.field "wide_records", item.wide_records
                builder.field "wide_pages_32", item.wide_pages_32
                builder.field "source_sha256", item.source_sha256
                builder.field "output_sha256", item.output_sha256
                builder.field "output_bytes", EXPECTED_OUTPUT_BYTES
              end
            end
          end
        end
      end
    end
  end
  File.write(path, json + "\n")
end

# When an entire slot fell back to Wide, try independently packed pages.
# Decode comparisons include refinement and the exact FP16 outliers.
def check_pages(source : Slice(UInt16), encoded : KVCodec::P8Encoded) : Array(Int32)
  wide = [] of Int32
  return wide if encoded.compact
  stride = 32 * SIDES * HEADS * WIDTH
  reference = Slice.new(encoded.decoded.to_unsafe, encoded.decoded.size)
  (COLD_ROWS // 32).times do |page|
    offset = page * stride
    packed = KVCodec.encode_p8(source[offset, stride], compact: true, refine: true)
    unless Slice.new(packed.decoded.to_unsafe, packed.decoded.size) == reference[offset, stride]
      raise "Page-local P8 fallback changed the decoded cache on page #{page}"
    end
    wide << page unless packed.compact
  end
  wide
end

def prepare_language(capture_root : String, output_root : String, language : String,
                     slots_to_run : Array(Int32)) : String
  capture_path = File.join(capture_root, language)
  output_path = File.join(output_root, language)
  metadata_path = File.join(capture_path, "metadata.json")
  metadata_blob = File.read(metadata_path)
  capture_meta = JSON.parse(metadata_blob)
  unless capture_meta["kv_shape"].as_a.map(&.as_i) == [ROWS, SIDES, HEADS, WIDTH] &&
         capture_meta["kv_dtype"].as_s == "float16" &&
         capture_meta["context_tokens"].as_i == ROWS
    raise "Unexpected KV capture metadata for #{language}"
  end
  ids_sha = capture_meta["ids_used_sha256"].as_s
  expected_hashes = capture_meta["artifacts_sha256"].as_h
  source_hashes = {} of String => String
  slots_to_run.each do |slot|
    name = "slot#{slot}.kv"
    source_path = File.join(capture_path, name)
    unless File.size(source_path) == EXPECTED_CAPTURE_BYTES
      raise "#{source_path} must contain #{EXPECTED_CAPTURE_BYTES} bytes"
    end
    observed = sha256(source_path)
    expected = expected_hashes[name]?.try(&.as_s)
    unless expected && observed == expected
      raise "Capture checksum missing or mismatched for #{source_path}"
    end
    source_hashes[name] = observed
  end

  FileUtils.mkdir_p(output_path)
  stage_path = File.join(output_path, ".stage-#{Process.pid}-#{Time.utc.to_unix_ms}")
  FileUtils.mkdir_p(stage_path)
  results = {} of Int32 => SlotResult
  output_hashes = {} of String => String
  slots_to_run.each do |slot|
    source_path = File.join(capture_path, "slot#{slot}.kv")
    source = Slice(UInt16).new(COLD_ROWS * SIDES * HEADS * WIDTH, 0_u16)
    File.open(source_path) { |file| file.read_fully(source.to_unsafe_bytes) }

    encoded = KVCodec.encode_p8(source, compact: true, refine: true)
    head_bytes = encoded.compact ? 144 : 160
    expected_packed_size = COLD_ROWS * SIDES * HEADS * head_bytes
    unless encoded.packed.size == expected_packed_size
      raise "slot#{slot} has unexpected P8 byte accounting"
    end
    unless encoded.decoded.size * sizeof(UInt16) == EXPECTED_OUTPUT_BYTES
      raise "slot#{slot} has unexpected decoded FP16 byte count"
    end

    temporary_output = File.join(stage_path, "slot#{slot}.kv")
    File.write(temporary_output,
      Slice.new(encoded.decoded.to_unsafe, encoded.decoded.size).to_unsafe_bytes)
    output_sha = sha256(temporary_output)
    output_hashes["slot#{slot}.kv"] = output_sha

    tail_capacity = encoded.compact ? 4 : 8
    record_count = COLD_ROWS * SIDES * HEADS
    tail_histogram = Array(Int32).new(9, 0)
    record_count.times do |record|
      tail_count = 0
      tail_capacity.times do |tail|
        tail_count += 1 unless encoded.packed[record * head_bytes + 136 + tail] == 255_u8
      end
      tail_histogram[tail_count] += 1
    end
    wide_records = encoded.compact ? 0 : record_count
    results[slot] = SlotResult.new(
      head_bytes,
      encoded.packed.size.to_i32,
      Digest::SHA256.hexdigest(encoded.packed),
      tail_histogram,
      wide_records,
      check_pages(source, encoded),
      source_hashes["slot#{slot}.kv"],
      output_sha
    )
    puts "#{language} slot#{slot}: #{encoded.packed.size} bytes, record=#{head_bytes}, " \
         "tails=#{tail_histogram}, wide_records=#{wide_records}"
  end

  unless File.read(metadata_path) == metadata_blob
    raise "Capture metadata changed while processing #{language}"
  end
  slots_to_run.each do |slot|
    name = "slot#{slot}.kv"
    unless sha256(File.join(capture_path, name)) == source_hashes[name]
      raise "Capture changed while processing #{capture_path}/#{name}"
    end
  end

  complete = slots_to_run.sort == (0..8).to_a
  slots_to_run.each do |slot|
    name = "slot#{slot}.kv"
    File.rename(File.join(stage_path, name), File.join(output_path, name))
  end
  final_metadata = File.join(output_path, "metadata.json")
  temporary_metadata = File.join(output_path, ".metadata.json.tmp")
  write_metadata(
    temporary_metadata, language, capture_path, Digest::SHA256.hexdigest(metadata_blob),
    ids_sha, source_hashes, output_hashes, results, complete
  )
  File.rename(temporary_metadata, final_metadata)
  FileUtils.rm_rf(stage_path)
  Digest::SHA256.hexdigest(File.read(final_metadata))
rescue ex
  FileUtils.rm_rf(stage_path) if stage_path
  raise ex
end

def main : Nil
  if ARGV.size < 2
    raise "Usage: kv_projection_codec.cr CAPTURE_ROOT OUTPUT_ROOT [--slots=0,1,...,8] [LANG ...]"
  end
  capture_root = ARGV[0]
  output_root = ARGV[1]
  arguments = ARGV[2..]
  slot_arg = arguments.find { |argument| argument.starts_with?("--slots=") }
  slots = (0..8).to_a
  if slot_arg
    slots = slot_arg.not_nil!.split("=", 2)[1].split(",").map(&.to_i)
    unless slots.uniq == slots && slots.all?(&.in?(0..8))
      raise "Slots must be unique values in 0..8"
    end
    arguments.delete(slot_arg)
  end
  languages = arguments.empty? ? DEFAULT_LANGUAGES : arguments
  unless languages.uniq == languages && languages.all? { |name| name.matches?(/\A[a-zA-Z0-9_-]+\z/) }
    raise "Expected distinct capture directory names"
  end
  raise "Use a fresh output root" if File.exists?(output_root)
  Dir.mkdir_p(output_root)
  completed = {} of String => String
  total_wide_records = 0
  languages.each do |language|
    started = Time.instant
    puts "#{Time.utc.to_s("%H:%M:%S")} #{language}: starting native P8 preparation"
    completed[language] = prepare_language(capture_root, output_root, language, slots)
    metadata = JSON.parse(File.read(File.join(output_root, language, "metadata.json")))
    wide_count = metadata["wide_records"].as_i
    total_wide_records += wide_count
    elapsed = (Time.instant - started).total_seconds.round(2)
    puts "#{language}: #{slots.size} slots complete, wide_records=#{wide_count}, elapsed=#{elapsed}s"
  end

  complete = slots.sort == (0..8).to_a
  complete_path = File.join(output_root, "complete.json")
  json = JSON.build(indent: 2) do |builder|
    builder.object do
      builder.field "schema", "dory2-refined-compact-p8-preparation-batch"
      builder.field "status", complete ? "complete" : "validated_subset"
      builder.field "complete", complete
      builder.field "cold", COLD_ROWS
      builder.field "wide_records", total_wide_records
      builder.field "languages" do
        builder.object { completed.each { |language, digest| builder.field language, digest } }
      end
    end
  end
  temporary_complete = complete_path + ".tmp"
  File.write(temporary_complete, json + "\n")
  File.rename(temporary_complete, complete_path)
end

main
