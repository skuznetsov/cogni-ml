module ML::GGUF::Qwen4::Mixing
  alias Streams = Array(Array(Float32))
  alias DenseOp = Proc(Array(Float32), Array(Float32))

  record MixResult, mixed : Array(Float32), inject : Array(Float32)

  # Apply the Qwen4 mHC pre-transform with separate down and injection projections.
  # Projections consume and return flat stream-major vectors. Gamma values are the
  # folded multiplicative weights stored by the Qwen4 converter.
  def self.mhc_pre(
    streams : Streams,
    gamma : Streams,
    down : DenseOp,
    up : DenseOp,
    inject : DenseOp?,
    epsilon : Float32,
  ) : MixResult
    width = validate_streams!(streams, gamma, epsilon, "mHC")
    count = streams.size
    normalized_streams = normalize_streams(streams, gamma, epsilon)
    normalized = normalized_streams.flatten

    down_values = down.call(normalized)
    if down_values.empty?
      raise ArgumentError.new("mHC down projection must return at least one value")
    end
    low = down_values.map! { |value| silu(value / count.to_f32) }
    gate = up.call(low)
    unless gate.size == count * width
      raise ArgumentError.new("mHC up projection must return #{count * width} gate values")
    end

    injection = if projection = inject
                  values = projection.call(normalized)
                  unless values.size == count
                    raise ArgumentError.new("mHC injection projection must return #{count} values")
                  end
                  values.map! { |value| value / count.to_f32 }
                else
                  Array(Float32).new(count, 0.0_f32)
                end

    MixResult.new(mix_gated_streams(normalized_streams, gate), injection)
  end

  # Apply the reference's merged down+inject matrix. Its output rows are laid out
  # as [low_rank down rows, one injection row per stream].
  def self.mhc_pre_merged(
    streams : Streams,
    gamma : Streams,
    down_inject : DenseOp,
    up : DenseOp,
    low_rank : Int32,
    epsilon : Float32,
  ) : MixResult
    width = validate_streams!(streams, gamma, epsilon, "mHC")
    count = streams.size
    if low_rank <= 0
      raise ArgumentError.new("mHC low-rank width must be positive")
    end

    normalized_streams = normalize_streams(streams, gamma, epsilon)
    projected = down_inject.call(normalized_streams.flatten)
    expected = low_rank + count
    unless projected.size == expected
      raise ArgumentError.new("mHC merged down+inject projection must return #{expected} values")
    end

    scale = 1.0_f32 / count.to_f32
    low = Array(Float32).new(low_rank) { |i| silu(projected[i] * scale) }
    gate = up.call(low)
    unless gate.size == count * width
      raise ArgumentError.new("mHC up projection must return #{count * width} gate values")
    end
    injection = Array(Float32).new(count) { |i| projected[low_rank + i] * scale }

    MixResult.new(mix_gated_streams(normalized_streams, gate), injection)
  end

  # Scatter one block output back into each residual stream. A zero injection
  # produces a unit scatter weight, as in the reference's 2*sigmoid transform.
  def self.mhc_combine(streams : Streams, block : Array(Float32), inject : Array(Float32)) : Streams
    width = validate_nonempty_streams!(streams, "mHC residual")
    unless block.size == width
      raise ArgumentError.new("mHC block output must have width #{width}")
    end
    unless inject.size == streams.size
      raise ArgumentError.new("mHC injection must contain one value per stream")
    end

    Array(Array(Float32)).new(streams.size) do |stream|
      scatter = 2.0_f32 * sigmoid(inject[stream])
      Array(Float32).new(width) do |channel|
        streams[stream][channel] + block[channel] * scatter
      end
    end
  end

  # Project PLE embeddings into keys and values, then gate the shared value
  # independently for each normalized residual stream.
  def self.ple_gated_value(
    embedding : Array(Float32),
    streams : Streams,
    key_gamma : Streams,
    query_gamma : Streams,
    key_projection : DenseOp,
    value_projection : DenseOp,
    epsilon : Float32,
  ) : Streams
    width = validate_streams!(streams, query_gamma, epsilon, "PLE query")
    validate_streams!(streams, key_gamma, epsilon, "PLE key")
    count = streams.size

    key_flat = key_projection.call(embedding)
    unless key_flat.size == count * width
      raise ArgumentError.new("PLE key projection must return #{count * width} values")
    end
    value = value_projection.call(embedding)
    unless value.size == width
      raise ArgumentError.new("PLE value projection must return #{width} values")
    end

    key = Array(Array(Float32)).new(count) do |stream|
      key_flat[stream * width, width]
    end
    normalized_key = normalize_streams(key, key_gamma, epsilon)
    normalized_query = normalize_streams(streams, query_gamma, epsilon)

    Array(Array(Float32)).new(count) do |stream|
      dot = 0.0_f32
      width.times do |channel|
        dot += normalized_key[stream][channel] * normalized_query[stream][channel]
      end
      score = dot / Math.sqrt(width.to_f64).to_f32
      signed_root = (score < 0.0_f32 ? -1.0_f32 : score > 0.0_f32 ? 1.0_f32 : 0.0_f32) *
                    Math.sqrt({score.abs, 1.0e-6_f32}.max.to_f64).to_f32
      gate = sigmoid(signed_root)
      Array(Float32).new(width) { |channel| value[channel] * gate }
    end
  end

  # Streaming one-token PLE transform. History stores the normalized gated value
  # consumed by the reference depthwise causal convolution, independently per
  # sequence; call reset between sequences.
  class PleTransform
    @key_projection : DenseOp
    @value_projection : DenseOp
    @key_gamma : Streams
    @query_gamma : Streams
    @conv_gamma : Streams
    @conv_weights : Array(Array(Float32))
    @ngram_size : Int32
    @epsilon : Float32
    @history : Array(Array(Float32))
    @width : Int32
    @channels : Int32

    def initialize(
      @key_projection : DenseOp,
      @value_projection : DenseOp,
      @key_gamma : Streams,
      @query_gamma : Streams,
      @conv_gamma : Streams,
      @conv_weights : Array(Array(Float32)),
      @ngram_size : Int32,
      @epsilon : Float32,
    )
      unless @epsilon > 0.0_f32
        raise ArgumentError.new("RMSNorm epsilon must be positive")
      end
      if @conv_gamma.empty? || @conv_gamma.first.empty? || !@conv_gamma.all? { |row| row.size == @conv_gamma.first.size }
        raise ArgumentError.new("PLE convolution gamma must contain equally sized nonempty streams")
      end
      @width = @conv_gamma.first.size.to_i32
      @channels = (@conv_gamma.size * @width).to_i32
      validate_layer_streams!(@key_gamma, "PLE key gamma")
      validate_layer_streams!(@query_gamma, "PLE query gamma")
      unless @ngram_size > 0
        raise ArgumentError.new("PLE n-gram dilation must be positive")
      end
      if @conv_weights.empty?
        raise ArgumentError.new("PLE convolution must contain at least one kernel row")
      end
      @conv_weights.each do |row|
        unless row.size == @channels
          raise ArgumentError.new("PLE convolution rows must contain #{@channels} channel weights")
        end
      end

      history_length = (@conv_weights.size - 1).to_i64 * @ngram_size
      if history_length > Int32::MAX
        raise ArgumentError.new("PLE convolution history is too large")
      end
      @history = Array(Array(Float32)).new(history_length.to_i32) do
        Array(Float32).new(@channels, 0.0_f32)
      end
    end

    # Return hidden + gated-value + SiLU(depthwise causal convolution).
    def apply(embedding : Array(Float32), streams : Streams) : Streams
      validate_layer_streams!(streams, "PLE residual")
      gated = Mixing.ple_gated_value(
        embedding, streams, @key_gamma, @query_gamma,
        @key_projection, @value_projection, @epsilon
      )
      normalized = Mixing.normalize_streams(gated, @conv_gamma, @epsilon).flatten
      conv = convolve_and_advance(normalized)

      Array(Array(Float32)).new(streams.size) do |stream|
        Array(Float32).new(@width) do |channel|
          index = stream * @width + channel
          streams[stream][channel] + gated[stream][channel] + Mixing.silu(conv[index])
        end
      end
    end

    def reset : Nil
      @history.each { |row| row.fill(0.0_f32) }
    end

    private def validate_layer_streams!(streams : Streams, label : String) : Nil
      unless streams.size == @conv_gamma.size && streams.all? { |row| row.size == @width }
        raise ArgumentError.new("#{label} must have shape [#{@conv_gamma.size}, #{@width}]")
      end
    end

    private def convolve_and_advance(current : Array(Float32)) : Array(Float32)
      output = Array(Float32).new(@channels, 0.0_f32)
      @channels.times do |channel|
        acc = 0.0_f32
        @conv_weights.each_with_index do |weights, kernel_index|
          delay = (@conv_weights.size - 1 - kernel_index) * @ngram_size
          sample = if delay == 0
                     current[channel]
                   else
                     @history[@history.size - delay][channel]
                   end
          acc += weights[channel] * sample
        end
        output[channel] = acc
      end

      unless @history.empty?
        @history.shift
        @history << current.dup
      end
      output
    end
  end

  private def self.mix_gated_streams(normalized : Streams, gate : Array(Float32)) : Array(Float32)
    count = normalized.size
    width = normalized.first.size
    mixed = Array(Float32).new(width, 0.0_f32)
    count.times do |stream|
      width.times do |channel|
        index = stream * width + channel
        mixed[channel] += normalized[stream][channel] * sigmoid(gate[index])
      end
    end
    mixed.map! { |value| value / count.to_f32 }
    mixed
  end

  def self.normalize_streams(streams : Streams, gamma : Streams, epsilon : Float32) : Streams
    validate_streams!(streams, gamma, epsilon, "RMSNorm")
    Array(Array(Float32)).new(streams.size) do |stream|
      row = streams[stream]
      mean_square = row.sum(0.0_f64) { |value| value.to_f64 * value.to_f64 } / row.size
      inverse_rms = 1.0 / Math.sqrt(mean_square + epsilon)
      Array(Float32).new(row.size) do |channel|
        (row[channel].to_f64 * inverse_rms * gamma[stream][channel]).to_f32
      end
    end
  end

  private def self.validate_streams!(streams : Streams, gamma : Streams, epsilon : Float32, label : String) : Int32
    width = validate_nonempty_streams!(streams, label)
    validate_positive_epsilon!(epsilon)
    validate_stream_shape!(gamma, streams.size, width, "#{label} gamma")
    width
  end

  private def self.validate_nonempty_streams!(streams : Streams, label : String) : Int32
    if streams.empty? || streams.first.empty?
      raise ArgumentError.new("#{label} must contain at least one nonempty stream")
    end
    width = streams.first.size
    unless streams.all? { |stream| stream.size == width }
      raise ArgumentError.new("#{label} streams must have equal width")
    end
    width.to_i32
  end

  private def self.validate_stream_shape!(streams : Streams, count : Int32, width : Int32, label : String) : Nil
    unless streams.size == count && streams.all? { |stream| stream.size == width }
      raise ArgumentError.new("#{label} must have shape [#{count}, #{width}]")
    end
  end

  private def self.validate_positive_epsilon!(epsilon : Float32) : Nil
    unless epsilon > 0.0_f32
      raise ArgumentError.new("RMSNorm epsilon must be positive")
    end
  end

  def self.silu(value : Float32) : Float32
    value * sigmoid(value)
  end

  private def self.sigmoid(value : Float32) : Float32
    z = Math.exp(-value.abs)
    value >= 0_f32 ? 1.0_f32 / (1.0_f32 + z) : z / (1.0_f32 + z)
  end
end
