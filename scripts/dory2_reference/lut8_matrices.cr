# Stream one physical FFN at a time to the offline NumPy fitter. Keep GGUF
# inspection and Q4_K/Q6_K reconstruction in the regular Crystal reader.
require "digest/sha256"
require "json"
require "../../src/ml/models/dory2/inspector"

private alias Inspector = ML::Dory2::Inspector

private def fingerprint(reader : Inspector) : String
  File.open(reader.gguf.path) do |file|
    raise "Checkpoint changed" unless file.info.same_file?(reader.gguf.file_info)
    Digest::SHA256.hexdigest(file)
  end
end

down_layout = ARGV.size == 3 && ARGV[2] == "--down-layout"
up_layout = ARGV.size == 3 && ARGV[2] == "--up-layout"
abort "Usage: lut8_matrices BF16.gguf Q4_K_M.gguf [--down-layout|--up-layout]" unless ARGV.size == 2 || down_layout || up_layout
teacher = Inspector.new(ARGV[0])
begin
  base = Inspector.new(ARGV[1])
  begin
    raise "Expected BF16 and Q4_K_M" unless !teacher.quantized? && base.quantized?
    teacher.config.validate_4b!
    base.config.validate_4b!
    layers = base.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers.select(&.kind.mlp?)
    visits = layers.map { |l| {l.physical, l.logical} }
    model_hash = fingerprint(teacher)
    base_hash = fingerprint(base)
    if up_layout
      up = layers.map(&.physical).uniq.sort.map do |physical|
        tensor = base.tensor("blk.#{physical}.ffn_up.weight")
        unless tensor.dims == [3072_i64, 12288_i64] && tensor.type.q4_k?
          raise "Unsupported FFN up tensor #{physical}"
        end
        {physical: physical, kind: "Q4_K", offset: base.gguf.data_offset + tensor.offset.to_i64, bytes: tensor.data_bytes}
      end
      puts({model: model_hash, base: base_hash, visits: visits, up: up}.to_json)
    elsif down_layout
      down = layers.map(&.physical).uniq.sort.map do |physical|
        tensor = base.tensor("blk.#{physical}.ffn_down.weight")
        unless tensor.dims == [12288_i64, 3072_i64] && (tensor.type.q4_k? || tensor.type.q6_k?)
          raise "Unsupported FFN down tensor #{physical}"
        end
        {physical: physical, kind: tensor.type.q4_k? ? "Q4_K" : "Q6_K",
         offset: base.gguf.data_offset + tensor.offset.to_i64, bytes: tensor.data_bytes}
      end
      puts({model: model_hash, base: base_hash, visits: visits, down: down}.to_json)
    else
      puts({model: model_hash, base: base_hash, visits: visits}.to_json)
    end
    STDOUT.flush
    while line = STDIN.gets
      index = line.to_i
      raise "Invalid physical FFN" unless layers.any? { |l| l.physical == index }
      %w(ffn_up ffn_down).each do |part|
        name = "blk.#{index}.#{part}.weight"
        src = teacher.tensor(name)
        dst = base.tensor(name)
        up = part == "ffn_up"
        shape = up ? [3072_i64, 12288_i64] : [12288_i64, 3072_i64]
        unless src.dims == shape && dst.dims == shape && src.type.bf16? &&
               (dst.type.q4_k? || (!up && dst.type.q6_k?))
          raise "Unsupported FFN pair #{name}"
        end
        {teacher, base}.each do |reader|
          values = reader.gguf.read_tensor_f32(reader.tensor(name))
          STDOUT.write(Slice.new(values.to_unsafe, values.size).to_unsafe_bytes)
        end
      end
      STDOUT.flush
    end
  ensure
    base.close
  end
ensure
  teacher.close
end
