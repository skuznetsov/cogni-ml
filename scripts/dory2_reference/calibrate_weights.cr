# Local CPU probe. The two checkpoints must describe the same weights.
require "../../src/ml/models/dory2/inspector"
require "./weight_calibration"

private alias Cal = Dory2Reference::WeightCalibration
private alias Inspector = ML::Dory2::Inspector

# The optional reference build can re-encode BF16 blocks with the pinned
# GGML library. The normal calibration and inference builds never link it.
{% if flag?(:dory2_ggml_calibration) %}
  private lib LibDoryCalibration
    fun q4 = quantize_row_q4_K_ref(x : Float32*, data : UInt8*, n : Int64)
    fun q5 = quantize_row_q5_K_ref(x : Float32*, data : UInt8*, n : Int64)
  end

  private def mixed_block(values : Array(Float32), control : Array(Float32)) : Array(Cal::Point)
    unless values.size == Cal::VALUES && values.all?(&.finite?)
      raise ArgumentError.new("Expected a finite 256-weight block")
    end
    points = [Cal::Point.new(Cal::RAW_BYTES, 0.0)]
    {ML::GGUF::TensorType::Q4_K, ML::GGUF::TensorType::Q5_K}.each do |type|
      raw = Bytes.new(type.block_bytes)
      if type.q4_k?
        LibDoryCalibration.q4(values, raw, Cal::VALUES.to_i64)
      else
        LibDoryCalibration.q5(values, raw, Cal::VALUES.to_i64)
      end
      decoded = ML::GGUF::Dequant.dequantize(raw, type, Cal::VALUES)
      points.concat(Cal.curve(values, decoded, raw.size))
    end
    points.concat(Cal.curve(values, control, ML::GGUF::TensorType::Q6_K.block_bytes))
  end
{% end %}

private def row(model : Inspector, name : String, index : Int32) : Array(Float32)
  tensor = model.tensor(name)
  width = tensor.dims.first.to_i32
  bytes = Bytes.new((tensor.data_bytes // tensor.dims.last).to_i32)
  model.gguf.read_tensor_range(tensor, index.to_i64 * bytes.size, bytes)
  ML::GGUF::Dequant.dequantize(bytes, tensor.type, width)
end

private def screen(bf : Inspector, quant : Inspector, name : String, rows : Int32, factors : Array(Float64)) : Nil
  source = bf.tensor(name)
  current = quant.tensor(name)
  unless source.type.bf16? && (current.type.q4_k? || current.type.q6_k?) &&
         source.dims == current.dims && source.dims.size == 2 && source.dims.first % Cal::VALUES == 0
    raise ArgumentError.new("Unsupported tensor pair #{name}")
  end
  {% if flag?(:dory2_ggml_calibration) %}
    return unless current.type.q6_k?
  {% end %}
  curves = [] of Array(Cal::Point)
  target = norm = 0.0
  rows.times do |i|
    index = ((2 * i + 1) * source.dims.last // (2 * rows)).to_i32
    original = row(bf, name, index)
    control = row(quant, name, index)
    original.each_with_index do |v, j|
      norm += v.to_f64 ** 2
      target += (v.to_f64 - control[j]) ** 2
    end
    (original.size // Cal::VALUES).times do |j|
      values = original[j * Cal::VALUES, Cal::VALUES]
      {% if flag?(:dory2_ggml_calibration) %}
        curves << mixed_block(values, control[j * Cal::VALUES, Cal::VALUES])
      {% else %}
        curves << Cal.block(values)
      {% end %}
    end
  end
  raise ArgumentError.new("Invalid reference norm for #{name}") unless norm.finite? && norm > 0
  codec = {{ flag?(:dory2_ggml_calibration) ? "mixed_k" : "gaussian" }}
  factors.each do |factor|
    available = current.type.block_bytes.to_i64 * curves.size
    result = Cal.budget(curves, target, available, factor)
    {% if flag?(:dory2_ggml_calibration) %}
      # The unmodified Q6_K assignment is also a feasible integer solution.
      if factor >= 1 && result.upper >= available
        result = Cal::Budget.new(Math.min(result.lower, available.to_f64), available, target, result.equal_bytes_error)
      end
    {% end %}
    puts [name, current.type, rows, curves.size, current.type.block_bytes,
          Math.sqrt(target / norm), result.lower / curves.size, result.upper / curves.size,
          Math.sqrt(result.error / norm), Math.sqrt(result.equal_bytes_error / norm), codec, factor].join(',')
  end
end

abort "Usage: calibrate_weights BF16.gguf Q4_K_M.gguf [rows_per_matrix=32] [l2_multipliers=1]" unless ARGV.size.in?(2..4)
rows = ARGV[2]?.try(&.to_i) || 32
abort "Expected 1 to 96 rows per matrix" unless rows.in?(1..96)

factors = (ARGV[3]? || "1").split(',').map(&.to_f64).uniq
abort "Expected finite nonnegative L2 multipliers" unless !factors.empty? && factors.all? { |v| v.finite? && v >= 0 }

bf = Inspector.new(ARGV[0])
begin
  quant = Inspector.new(ARGV[1])
  begin
    abort "Expected BF16 followed by Q4_K_M" unless !bf.quantized? && quant.quantized?
    bf.config.validate_4b!
    quant.config.validate_4b!
    layout = bf.config.layout(2, ML::Dory2::CacheMode::PerLoop)
    puts "tensor,source,rows,blocks,source_bytes_per_block,source_relative_l2,lower_bytes_per_block,upper_bytes_per_block,upper_relative_l2,equal_bytes_l2_floor,codec,l2_multiplier"
    layout.layers.uniq(&.physical).each do |layer|
      keys = case layer.kind
             in .mlp?       then %w(ffn_up ffn_down)
             in .gdp?       then %w(attn_v attn_q attn_k attn_gate ssm_alpha ssm_beta ssm_out)
             in .attention? then next
             end
      keys.each { |key| screen(bf, quant, "blk.#{layer.physical}.#{key}.weight", rows, factors) }
    end
  ensure
    quant.close
  end
ensure
  bf.close
end
