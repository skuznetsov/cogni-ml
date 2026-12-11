#!/usr/bin/env crystal

require "../src/ml/models/ideogram46/text_encoder"

private def noise(count : Int32, seed : UInt64) : Array(Float32)
  rng = Random::PCG32.new(seed)
  result = Array(Float32).new(count, 0_f32)
  (count // 2).times do |index|
    radius = Math.sqrt(-2.0 * Math.log(1.0 - rng.rand))
    angle = 2.0 * Math::PI * rng.rand
    result[2 * index] = (radius * Math.cos(angle)).to_f32
    result[2 * index + 1] = (radius * Math.sin(angle)).to_f32
  end
  result
end

private def write_input(path : String, text : Array(Float32), tokens : Int32, latent : Bytes, rows : Int32)
  text_bytes = text.size * sizeof(Float32)
  metadata = {
    "text" => {dtype: "F32", shape: {tokens, ML::Ideogram46::TextEncoder::CHANNELS},
               data_offsets: {0, text_bytes}},
    "latent" => {dtype: "F32", shape: {rows, 128}, data_offsets: {text_bytes, text_bytes + latent.size}},
  }.to_json
  padding = (8 - metadata.bytesize % 8) % 8
  File.open(path, "wb") do |file|
    file.write_bytes((metadata.bytesize + padding).to_u64, IO::ByteFormat::LittleEndian)
    file << metadata << (" " * padding)
    file.write(Bytes.new(text.to_unsafe.as(UInt8*), text_bytes))
    file.write(latent)
  end
end

unless (6..7).includes?(ARGV.size)
  abort "usage: ideogram46-prepare-native-input BF16_MODEL OUTPUT_DIR WIDTH HEIGHT SEED PROMPT [REFERENCE_INPUT]"
end
model_dir, output_dir, width_arg, height_arg, seed_arg, prompt = ARGV
width, height = width_arg.to_i, height_arg.to_i
unless width > 0 && height > 0 && width % 16 == 0 && height % 16 == 0 &&
       width.to_i64 * height <= 4096_i64 * 4096
  abort "Image dimensions must be positive multiples of 16 with at most 4096² pixels"
end
rows = (width // 16) * (height // 16)
seed = seed_arg.to_u64
encoder = ML::Ideogram46::TextEncoder.new(model_dir)
ids = encoder.tokenize(prompt)
puts "tokens=#{ids.to_json}"
started = Time.instant
text = encoder.encode(ids)
puts "text_seconds=#{(Time.instant - started).total_seconds}"
source = ARGV[6]?
latent = Bytes.new(rows * 128 * sizeof(Float32))
if source
  checkpoint = ML::Video::CheckpointFile.new(source)
  begin
    info = checkpoint.tensors["latent"]
    unless info.dtype.f32? && info.shape == [rows.to_i64, 128_i64]
      abort "Unexpected reference latent shape or dtype"
    end
    checkpoint.copy_raw(info, latent)
  ensure
    checkpoint.close
  end
else
  values = noise(rows * 128, seed)
  latent.copy_from(Bytes.new(values.to_unsafe.as(UInt8*), latent.size))
end
Dir.mkdir(output_dir)
path = File.join(output_dir, "input.safetensors")
write_input(path, text, ids.size, latent, rows)
puts "input=#{path}"
