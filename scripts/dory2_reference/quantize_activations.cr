# Offline only. The GGML encoder is never linked to the Metal runtime.
require "digest/sha256"
require "../../src/ml/models/dory2/inspector"
require "./activation_quant"

private alias AQ = Dory2Reference::ActivationQuant
private alias Inspector = ML::Dory2::Inspector

private lib LibDoryEncoder
  fun encode = quantize_q4_K(src : Float32*, dst : UInt8*, rows : Int64, width : Int64, weights : Float32*) : LibC::SizeT
end

# Workers share immutable input and importance vectors. Only disjoint whole
# rows are written concurrently. The GGUF descriptors stay on the caller.
private def encode(values : Array(Float32), weights : Array(Float32), rows : Int32) : Bytes
  width = weights.size
  row_bytes = width // 256 * 144
  packed = Bytes.new(rows * row_bytes)
  raise "Invalid encoder dimensions" unless width > 0 && width % 256 == 0 && values.size == rows * width
  workers = Math.min(4, rows)
  complete = Channel(Bool).new(workers)
  workers.times do |i|
    spawn do
      first = i * rows // workers
      count = (i + 1) * rows // workers - first
      size = LibDoryEncoder.encode(values.to_unsafe + first * width, packed.to_unsafe + first * row_bytes, count, width, weights)
      complete.send(size == count * row_bytes)
    end
  end
  ok = true
  workers.times { ok = false unless complete.receive }
  raise "Invalid GGML output size" unless ok
  packed
end

private def convert(bf : Inspector, quant : Inspector, name : String, weights : Array(Float32), out_file : File) : Int64
  src = bf.tensor(name)
  dst = quant.tensor(name)
  width = weights.size
  unless src.type.bf16? && dst.type.q4_k? && src.dims == dst.dims && src.dims.size == 2 && width == src.dims.first
    raise ArgumentError.new("Unsupported tensor pair #{name}")
  end
  out_file.seek(quant.gguf.data_offset + dst.offset.to_i64)
  changed = 0_i64
  norm = error = 0.0
  height = src.dims.last.to_i32
  (0...height).step(128) do |first|
    rows = Math.min(height - first, 128)
    n = width * rows
    raw = Bytes.new(n * 2)
    control = Bytes.new(n // 256 * 144)
    bf.gguf.read_tensor_range(src, first.to_i64 * width * 2, raw)
    quant.gguf.read_tensor_range(dst, first.to_i64 * (width // 256 * 144), control)
    values = ML::GGUF::Dequant.dequantize(raw, src.type, n)
    raise "Nonfinite BF16 weights" unless values.all?(&.finite?)
    candidate = encode(values, weights, rows)
    incumbent = ML::GGUF::Dequant.dequantize(control, dst.type, n)
    decoded = ML::GGUF::Dequant.dequantize(candidate, dst.type, n)
    n.times do |i|
      x = values[i].to_f64
      norm += x * x
      error += (incumbent[i].to_f64 - x) ** 2
    end
    (n // 256).times do |b|
      start = b * 256
      if AQ.better?(Slice.new(values.to_unsafe + start, 256), Slice.new(incumbent.to_unsafe + start, 256),
           Slice.new(decoded.to_unsafe + start, 256), Slice.new(weights.to_unsafe + start % width, 256))
        control[b * 144, 144].copy_from(candidate[b * 144, 144])
        changed += 1
      end
    end
    out_file.write(control)
  end
  # Reject a grossly mismatched pair. This is not a provenance check.
  raise "Check BF16 and Q4 source pairing for #{name}" unless norm > 0 && error <= norm * 0.25 ** 2
  puts "#{name},#{changed},#{dst.n_elements // 256}"
  changed
end

private def export_model(bf : Inspector, quant : Inspector, stats : Hash(String, AQ::Moments), path : String, damping : Float64) : Nil
  raise "Expected BF16 and Q4_K_M" unless !bf.quantized? && quant.quantized?
  bf.config.validate_4b!
  quant.config.validate_4b!
  groups = quant.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers.group_by(&.physical)
  examples = stats["output"].count
  jobs = {} of String => Array(Float32)
  groups.each do |physical, visits|
    keys = case visits.first.kind
           in .mlp?       then %w(ffn_up ffn_down)
           in .gdp?       then %w(attn_v attn_q attn_k attn_gate ssm_alpha ssm_beta ssm_out)
           in .attention? then next
           end
    prefix = "blk.#{physical}."
    keys.each do |key|
      name = prefix + key + ".weight"
      moments = stats[prefix + (key.in?("ssm_out", "ffn_down") ? key : "projection")]
      tensor = quant.tensor(name)
      unless moments.count == examples * visits.size && moments.energy.size == tensor.dims.first
        raise ArgumentError.new("Invalid calibration shape for #{name}")
      end
      jobs[name] = moments.importance(damping) if tensor.type.q4_k?
    end
  end
  raise "No eligible matrices" if jobs.empty?
  temp = File.tempfile(".dory2-calibration-", ".tmp", dir: File.dirname(File.expand_path(path)))
  begin
    File.open(quant.gguf.path, "rb") do |io|
      raise "Checkpoint changed" unless io.info.same_file?(quant.gguf.file_info)
      raise "Incomplete checkpoint copy" unless IO.copy(io, temp) == quant.gguf.file_info.size
    end
    puts "tensor,changed_blocks,total_blocks"
    jobs.each { |name, weights| convert(bf, quant, name, weights, temp) }
    temp.flush
    File.link(temp.path, path)
  ensure
    temp.delete
  end
end

abort "Usage: quantize_activations BF16.gguf Q4_K_M.gguf STATS.json NEW.gguf [damping=0.5]" unless ARGV.size.in?(4..5)
abort "Destination already exists" if File.exists?(ARGV[3]) || File.symlink?(ARGV[3])
stats = AQ.read_moments(File.read(ARGV[2])) { File.open(ARGV[0]) { |file| Digest::SHA256.hexdigest(file) } }
bf = Inspector.new(ARGV[0])
begin
  quant = Inspector.new(ARGV[1])
  begin
    export_model(bf, quant, stats, ARGV[3], ARGV[4]?.try(&.to_f64) || 0.5)
  ensure
    quant.close
  end
ensure
  bf.close
end
