module ML::Dory2::GDP
  # Dimensions and storage order of the Dory 2 gated delta product.
  struct Config
    getter key_size : Int32
    getter key_heads : Int32
    getter value_size : Int32
    getter value_heads : Int32
    getter steps : Int32
    getter conv_width : Int32
    getter norm_eps : Float32

    def initialize(@key_size : Int32 = 64, @key_heads : Int32 = 8,
                   @value_size : Int32 = 32, @value_heads : Int32 = 96,
                   @steps : Int32 = 3, @conv_width : Int32 = 4,
                   @norm_eps : Float32 = 1.0e-5_f32)
      unless {@key_size, @key_heads, @value_size, @value_heads}.all? { |v| v > 0 && v <= 4096 }
        raise ArgumentError.new("Invalid GDP head dimensions")
      end
      unless @steps.in?(1..16) && @conv_width.in?(2..16) && @value_heads % @key_heads == 0
        raise ArgumentError.new("Invalid GDP steps, convolution width, or head grouping")
      end
      unless @norm_eps > 0 && @norm_eps.finite?
        raise ArgumentError.new("Invalid GDP normalization epsilon")
      end
      kd = @key_size.to_i64 * @key_heads
      vd = @value_size.to_i64 * @value_heads
      mixed = @steps * vd + (@steps + 1) * kd
      state = @value_heads.to_i64 * @value_size * @key_size
      if (state + (@conv_width - 1) * mixed) * sizeof(Float32) > 64_i64 * 1024 * 1024 ||
         mixed + vd > Int32::MAX
        raise ArgumentError.new("GDP state exceeds the 64 MiB bound")
      end
    end

    def key_dim : Int32
      @key_size * @key_heads
    end

    def value_dim : Int32
      @value_size * @value_heads
    end

    def mixed_dim : Int32
      @steps * value_dim + (@steps + 1) * key_dim
    end

    def history_elements : Int32
      (@conv_width - 1) * mixed_dim
    end

    # Each value head stores S[value, key], with key contiguous.
    def state_elements : Int32
      @value_heads * @value_size * @key_size
    end

    def workspace_elements : Int32
      mixed_dim + value_dim
    end
  end

  # Optional scalar trace for inspecting the first diverging stage. All arrays
  # are copies, so subsequent tokens cannot alter earlier observations.
  class Trace
    property convolution_raw = [] of Float32
    property convolution_silu = [] of Float32
    property convolution = [] of Float32
    property query = [] of Float32
    property keys = [] of Float32
    property states = [] of Array(Float32)
    property raw_outputs = [] of Array(Float32)
    property decay_log = [] of Float32
    property beta = [] of Float32
    property core = [] of Float32
    property gated = [] of Float32
  end

  # Independent scalar FP32 reference. The production Metal path does not call
  # this class. The caller supplies projections in V,K,Q order.
  class Scalar
    getter config : Config
    getter history : Array(Float32)
    getter state : Array(Float32)

    def initialize(@config : Config = Config.new)
      @history = Array(Float32).new(@config.history_elements, 0.0_f32)
      @state = Array(Float32).new(@config.state_elements, 0.0_f32)
    end

    def reset! : Nil
      @history.fill(0.0_f32)
      @state.fill(0.0_f32)
    end

    def restore!(history : Array(Float32), state : Array(Float32)) : Nil
      check_size(history, @config.history_elements, "history")
      check_size(state, @config.state_elements, "state")
      @history = history.dup
      @state = state.dup
    end

    # alpha and beta are the raw projections. beta is step-major, with one
    # value per value head per step. norm has one scale per value channel.
    def step(mixed : Array(Float32), z : Array(Float32), alpha : Array(Float32),
             beta : Array(Float32), conv_weights : Array(Float32),
             dt_bias : Array(Float32), ssm_a : Array(Float32), norm : Array(Float32),
             trace : Trace? = nil) : Array(Float32)
      c = @config
      check_size(mixed, c.mixed_dim, "mixed")
      check_size(z, c.value_dim, "z")
      check_size(alpha, c.value_heads, "alpha")
      check_size(beta, c.steps * c.value_heads, "beta")
      check_size(conv_weights, c.mixed_dim * c.conv_width, "convolution weights")
      check_size(dt_bias, c.value_heads, "time bias")
      check_size(ssm_a, c.value_heads, "decay weights")
      check_size(norm, c.value_dim, "normalization weights")

      conv_raw = Array(Float32).new(c.mixed_dim) do |ch|
        acc = 0.0_f32
        (c.conv_width - 1).times do |t|
          acc += @history[ch * (c.conv_width - 1) + t] * conv_weights[ch * c.conv_width + t]
        end
        acc += mixed[ch] * conv_weights[ch * c.conv_width + c.conv_width - 1]
        acc
      end
      conv = conv_raw.map { |x| silu(x) }
      if trace
        trace.convolution_raw = conv_raw
        trace.convolution_silu = conv.dup
      end
      # Match ggml's [time, channel] tensor: time is contiguous.
      c.mixed_dim.times do |ch|
        base = ch * (c.conv_width - 1)
        (c.conv_width - 2).times { |t| @history[base + t] = @history[base + t + 1] }
        @history[base + c.conv_width - 2] = mixed[ch]
      end

      key_offset = c.steps * c.value_dim
      query_offset = key_offset + c.steps * c.key_dim
      # The reference uses RMSNorm(eps / key_size) / sqrt(key_size).
      # This is x / sqrt(sum(x*x) + eps).
      ((c.steps + 1) * c.key_heads).times do |h|
        off = key_offset + h * c.key_size
        sum = 0.0_f32
        c.key_size.times { |i| sum += conv[off + i] * conv[off + i] }
        inv = 1.0_f32 / Math.sqrt(sum + 1.0e-6_f32)
        c.key_size.times { |i| conv[off + i] *= inv }
      end
      if trace
        trace.convolution = conv.dup
        trace.keys = conv[key_offset, c.steps * c.key_dim]
        trace.query = conv[query_offset, c.key_dim]
        trace.states = [] of Array(Float32)
      end

      decay_log = Array(Float32).new(c.value_heads) { |h| softplus(alpha[h] + dt_bias[h]) * ssm_a[h] }
      beta_sigmoid = beta.map { |x| sigmoid(x) }
      if trace
        trace.decay_log = decay_log
        trace.beta = beta_sigmoid
        trace.raw_outputs = [] of Array(Float32)
      end
      core = Array(Float32).new(c.value_dim, 0.0_f32)
      scale = 1.0_f32 / Math.sqrt(c.key_size.to_f32)
      c.steps.times do |step|
        c.value_heads.times do |head|
          kh = head // (c.value_heads // c.key_heads)
          k = key_offset + step * c.key_dim + kh * c.key_size
          q = query_offset + kh * c.key_size
          v = step * c.value_dim + head * c.value_size
          b = beta_sigmoid[step * c.value_heads + head]
          decay = step == 0 ? Math.exp(decay_log[head]) : 1.0_f32
          c.value_size.times do |j|
            row = (head * c.value_size + j) * c.key_size
            dot = 0.0_f32
            c.key_size.times do |i|
              @state[row + i] *= decay
              dot += @state[row + i] * conv[k + i]
            end
            delta = (conv[v + j] - dot) * b
            out = 0.0_f32
            c.key_size.times do |i|
              @state[row + i] += conv[k + i] * delta
              out += @state[row + i] * conv[q + i]
            end
            core[head * c.value_size + j] = out * scale
          end
        end
        if trace
          trace.states << @state.dup
          trace.raw_outputs << core.dup
        end
      end
      trace.core = core.dup if trace
      gated = Array(Float32).new(c.value_dim) { |i| core[i] * silu(z[i]) }
      trace.gated = gated.dup if trace
      # RMS groups correspond to Q/K heads, each containing value_heads/key_heads
      # adjacent value heads. The scale vector is per channel.
      group_width = c.value_dim // c.key_heads
      c.key_heads.times do |group|
        off = group * group_width
        sum = 0.0_f32
        group_width.times { |i| sum += gated[off + i] * gated[off + i] }
        inv = 1.0_f32 / Math.sqrt(sum / group_width + c.norm_eps)
        group_width.times { |i| gated[off + i] = gated[off + i] * inv * norm[off + i] }
      end
      gated
    end

    private def check_size(values : Array(Float32), expected : Int32, name : String) : Nil
      raise ArgumentError.new("GDP #{name} has #{values.size} elements, expected #{expected}") unless values.size == expected
    end

    private def sigmoid(x : Float32) : Float32
      if x >= 0
        1.0_f32 / (1.0_f32 + Math.exp(-x))
      else
        e = Math.exp(x)
        e / (1.0_f32 + e)
      end
    end

    private def silu(x : Float32) : Float32
      x * sigmoid(x)
    end

    private def softplus(x : Float32) : Float32
      return x if x > 20.0_f32
      return Math.exp(x) if x < -20.0_f32
      Math.log(1.0_f32 + Math.exp(x))
    end
  end
end
