# Offline experiment. Only the cold prefix is encoded. The donor pass is
# reconstructed before forming a residual, just as it would be at inference.
require "./kv_residual_codec"
require "./qbit_reconstruction"
require "digest/sha256"

private alias Codec = Dory2Reference::KVResidualCodec
private alias Half = ML::GGUF::Inkling2ColdP4Codec
private alias Round = Dory2Reference::QBitReconstruction

private def read_slot(dir, index, cold)
  path = File.join(dir, "slot#{index}.kv")
  raise "Expected a 4096-row Dory slot" unless File.size(path) == 4096 * 4096
  values = Slice(UInt16).new(cold * 2048)
  File.open(path) { |f| f.read_fully(values.to_unsafe_bytes) }
  values
end

private def save(dir, index, name, packed, halves)
  prefix = File.join(dir, "slot#{index}.#{name}")
  File.write(prefix + ".packed", packed)
  File.write(prefix + ".f16", Slice.new(halves.to_unsafe, halves.size).to_unsafe_bytes)
  puts "#{index} #{name} #{packed.size} #{Digest::SHA256.hexdigest(packed)} #{Digest::SHA256.hexdigest(Slice.new(halves.to_unsafe, halves.size).to_unsafe_bytes)}"
end

reverse = ARGV[4]? == "--reverse"
raise "Usage: pack_kv_pairs CAPTURE OUTPUT COLD_ROWS EXCEPTION_COUNTS [--reverse]" unless ARGV.size == (reverse ? 5 : 4)
dir, output = ARGV[0], ARGV[1]
cold = ARGV[2].to_i
counts = ARGV[3].split(',').map(&.to_i)
unless cold.in?(1..4080) && counts.size > 0 && counts.uniq == counts && counts.all?(&.in?(0..120))
  raise "Invalid cold prefix or exception counts"
end
Dir.mkdir(output)
{2, 3, 4}.each do |first|
  target_id, donor_id = reverse ? {first + 3, first} : {first, first + 3}
  target = read_slot(dir, target_id, cold)
  donor = read_slot(dir, donor_id, cold)
  p8 = Codec.encode_p8(target, compact: true, refine: true)
  reference = p8.decoded
  save(output, target_id, "p8", p8.packed, reference)
  p8 = Codec.encode_p8(donor, compact: true, refine: true)
  base = p8.decoded
  save(output, donor_id, "p8", p8.packed, base)
  residual = Slice(Float32).new(target.size) do |i|
    Half.fp16_to_f32(target[i]) - Half.fp16_to_f32(base[i])
  end
  {2, 3, 4}.each do |bits|
    counts.each do |n|
      encoded = Codec.encode_residual(residual, bits, exceptions_per_head: n)
      decoded = encoded.decoded
      candidate = Slice(UInt16).new(target.size) do |i|
        Round.round_f16(Half.fp16_to_f32(base[i]) + decoded[i])
      end
      save(output, target_id, "p#{bits}x#{n}", encoded.packed, candidate)
    end
  end
end
