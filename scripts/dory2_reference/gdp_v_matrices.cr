# Export exactly the Q6_K GDP V tensors and their original BF16 counterparts.
# The offline fitter uses logical visits to give both passes equal weight.
require "digest/sha256"
require "json"
require "../../src/ml/models/dory2/inspector"

private alias Reader = ML::Dory2::Inspector

private def export_matrix(reader : Reader, name : String, path : String) : String
  tensor = reader.tensor(name)
  bytes = Bytes.new(tensor.data_bytes.to_i)
  reader.gguf.read_tensor_range(tensor, 0_i64, bytes)
  File.open(path, "wb", perm: 0o600) { |file| file.write(bytes) }
  Digest::SHA256.hexdigest(bytes)
end

abort "Usage: gdp_v_matrices BF16.gguf Q4_K_M.gguf NEW_DIR" unless ARGV.size == 3
dir = ARGV[2]
teacher = Reader.new(ARGV[0])
begin
  base = Reader.new(ARGV[1])
  begin
    raise "Expected BF16 and Q4_K_M" if teacher.quantized? || !base.quantized?
    teacher.config.validate_4b!
    base.config.validate_4b!
    visits = {teacher, base}.map do |reader|
      reader.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers.select(&.kind.gdp?).map { |l| {l.physical, l.logical} }
    end
    raise "GDP layouts differ" unless visits[0] == visits[1]
    Dir.mkdir(dir, 0o700)
    matrices = visits.first.group_by(&.[0]).keys.sort.compact_map do |id|
      name = "blk.#{id}.attn_v.weight"
      src = teacher.tensor(name)
      dst = base.tensor(name)
      next unless dst.type.q6_k?
      raise "Invalid V pair" unless src.type.bf16? && src.dims == [3072_i64, 9216_i64] && src.dims == dst.dims
      bf = export_matrix(teacher, name, File.join(dir, "#{id}.bf16"))
      q6 = export_matrix(base, name, File.join(dir, "#{id}.q6"))
      logical = visits.first.select { |pair| pair[0] == id }.map(&.[1])
      {layer: id, visits: logical, bf16: bf, q6: q6}
    end
    raise "No Q6_K V matrices" if matrices.empty?
    model = File.open(ARGV[0]) { |file| Digest::SHA256.hexdigest(file) }
    quant = File.open(ARGV[1]) { |file| Digest::SHA256.hexdigest(file) }
    File.write(File.join(dir, "matrices.json"), {version: 1, model: model, base: quant, matrices: matrices}.to_json)
    puts "GDP V matrices=#{matrices.size} visits=#{matrices.sum(&.[:visits].size)}"
  ensure
    base.close
  end
ensure
  teacher.close
end
