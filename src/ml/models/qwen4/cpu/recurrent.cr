require "../../qwen35/cpu/engine"

module ML::GGUF::Qwen4::Recurrent
  # Metadata for one Qwen4 Gated Delta Net layer. Qwen4 uses one state size for
  # both key and value head dimensions.
  struct Config
    getter state_size : Int32
    getter group_count : Int32
    getter time_step_rank : Int32
    getter inner_size : Int32
    getter conv_kernel : Int32
    getter rms_eps : Float32

    def initialize(@state_size : Int32,
                   @group_count : Int32,
                   @time_step_rank : Int32,
                   @inner_size : Int32,
                   @conv_kernel : Int32,
                   @rms_eps : Float32 = 1.0e-6_f32)
      raise ArgumentError.new("state_size must be positive") unless @state_size > 0
      raise ArgumentError.new("group_count must be positive") unless @group_count > 0
      raise ArgumentError.new("time_step_rank must be positive") unless @time_step_rank > 0
      raise ArgumentError.new("conv_kernel must be positive") unless @conv_kernel > 0
      raise ArgumentError.new("rms_eps must be positive") unless @rms_eps > 0.0_f32
      unless @state_size <= MAX_COMPONENT_DIM && @group_count <= MAX_COMPONENT_DIM &&
             @time_step_rank <= MAX_COMPONENT_DIM && @inner_size <= MAX_COMPONENT_DIM &&
             @conv_kernel <= MAX_COMPONENT_DIM
        raise ArgumentError.new("Qwen4 recurrent dimensions exceed the supported bound")
      end
      unless @time_step_rank % @group_count == 0
        raise ArgumentError.new("time_step_rank must be divisible by group_count")
      end
      value_dim = @time_step_rank.to_i64 * @state_size
      unless @inner_size.to_i64 == value_dim
        raise ArgumentError.new("inner_size must equal time_step_rank * state_size")
      end

      # The recurrent matrix and convolution history have fixed capacities.
      # Validate their combined size before allocating arrays from checkpoint
      # metadata so an accidental or malformed shape cannot request unbounded
      # process memory.
      qkv_dim = 2_i64 * @group_count * @state_size + @inner_size
      qkv_gate_dim = qkv_dim + @inner_size
      beta_alpha_dim = 2_i64 * @time_step_rank
      conv_weight_elements = qkv_dim * @conv_kernel
      conv_elements = (@conv_kernel - 1).to_i64 * qkv_dim
      recurrent_elements = @time_step_rank.to_i64 * @state_size * @state_size
      state_bytes = (conv_elements + recurrent_elements) * sizeof(Float32)
      unless qkv_dim <= Int32::MAX && qkv_gate_dim <= Int32::MAX && beta_alpha_dim <= Int32::MAX &&
             conv_weight_elements <= Int32::MAX && conv_elements <= Int32::MAX &&
             recurrent_elements <= Int32::MAX && state_bytes <= MAX_STATE_BYTES
        raise ArgumentError.new("Qwen4 recurrent state exceeds the 64 MiB per-layer bound")
      end
    end

    def key_dim : Int32
      @group_count * @state_size
    end

    def value_dim : Int32
      @inner_size
    end

    def qkv_dim : Int32
      2 * key_dim + value_dim
    end

    def qkv_gate_dim : Int32
      qkv_dim + value_dim
    end

    def state_elements : Int32
      (@conv_kernel - 1) * qkv_dim + @time_step_rank * @state_size * @state_size
    end

    private MAX_COMPONENT_DIM = 65_536_i32
    private MAX_STATE_BYTES   = 64_i64 * 1024_i64 * 1024_i64
  end

  # Stateful single-token Qwen4 recurrent-attention block. The caller supplies
  # weights already bound to one `blk.N`; names below are suffixes relative to
  # that layer. State is fixed to the model dimensions and does not grow with
  # sequence length.
  class Block
    getter config : Config

    @conv_state : Array(Float32)
    @recurrent_state : Array(Float32)

    def initialize(@config : Config)
      @conv_state = Array(Float32).new((@config.conv_kernel - 1) * @config.qkv_dim, 0.0_f32)
      @recurrent_state = Array(Float32).new(@config.time_step_rank * @config.state_size * @config.state_size, 0.0_f32)
    end

    def state_bytes : Int64
      (@conv_state.size.to_i64 + @recurrent_state.size.to_i64) * sizeof(Float32)
    end

    def reset! : Nil
      @conv_state.fill(0.0_f32)
      @recurrent_state.fill(0.0_f32)
    end

    # Returns the linear-attention projection. The surrounding Qwen4 block
    # owns residual and HC mixing.
    def forward(input : Array(Float32), weights : W) : Array(Float32) forall W
      unless input.size > 0
        raise ArgumentError.new("Qwen4 recurrent input must not be empty")
      end

      # Qwen4's mHC path prepares `cur` before this function. The pinned
      # recurrent graph has no per-layer attention norm; both projections read
      # that `cur` directly.
      qkvz = weights.project("attn_qkv_gate.weight", input)
      require_size!(qkvz, @config.qkv_gate_dim, "attn_qkv_gate.weight")
      qkv_mixed = qkvz[0, @config.qkv_dim]
      z = qkvz[@config.qkv_dim, @config.value_dim]

      beta_alpha = weights.project("ssm_beta_alpha.weight", input)
      require_size!(beta_alpha, 2 * @config.time_step_rank, "ssm_beta_alpha.weight")

      conv_weights = weights.vector("ssm_conv1d.weight")
      require_size!(conv_weights, @config.qkv_dim * @config.conv_kernel, "ssm_conv1d.weight")
      conv_output = convolve(qkv_mixed, conv_weights)
      Qwen35CPU.silu!(conv_output)
      shift_conv_state!(qkv_mixed)

      query = conv_output[0, @config.key_dim]
      key = conv_output[@config.key_dim, @config.key_dim]
      value = conv_output[2 * @config.key_dim, @config.value_dim]
      @config.group_count.times do |head|
        offset = head * @config.state_size
        Qwen35CPU.l2_norm_slice!(query, offset, @config.state_size, @config.rms_eps)
        Qwen35CPU.l2_norm_slice!(key, offset, @config.state_size, @config.rms_eps)
      end

      dt_bias = weights.vector("ssm_dt.bias")
      ssm_a = weights.vector("ssm_a")
      require_size!(dt_bias, @config.time_step_rank, "ssm_dt.bias")
      require_size!(ssm_a, @config.time_step_rank, "ssm_a")
      beta = Array(Float32).new(@config.time_step_rank) do |head|
        Qwen35CPU.sigmoid(beta_alpha[head])
      end
      decay = Array(Float32).new(@config.time_step_rank) do |head|
        alpha = beta_alpha[@config.time_step_rank + head]
        softplus(alpha + dt_bias[head]) * ssm_a[head]
      end
      decay.map! { |log_decay| Math.exp(log_decay.to_f64).to_f32 }

      # The pinned GGUF converter permutes V and its per-head parameters from
      # HF grouped order into tiled order. The GDN kernel therefore broadcasts
      # K/Q by value_head % group_count, as the shared primitive does when
      # given the original key and query head counts.
      core_output = Array(Float32).new(@config.value_dim, 0.0_f32)
      Qwen35CPU.delta_net_step!(
        @recurrent_state,
        query,
        key,
        value,
        decay,
        beta,
        core_output,
        @config.group_count,
        @config.time_step_rank,
        @config.state_size,
        (1.0 / Math.sqrt(@config.state_size.to_f64)).to_f32,
      )

      norm = weights.vector("ssm_norm.weight")
      require_size!(norm, @config.state_size, "ssm_norm.weight")
      @config.time_step_rank.times do |head|
        offset = head * @config.state_size
        Qwen35CPU.rms_norm_slice!(core_output, offset, @config.state_size, norm, @config.rms_eps)
      end
      core_output.size.times do |i|
        core_output[i] *= Qwen35CPU.sigmoid(z[i])
      end

      output = weights.project("ssm_out.weight", core_output)
      require_size!(output, input.size, "ssm_out.weight")
      output
    end

    private def convolve(qkv_mixed : Array(Float32), weights : Array(Float32)) : Array(Float32)
      qkv_dim = @config.qkv_dim
      kernel = @config.conv_kernel
      Array(Float32).new(qkv_dim) do |channel|
        acc = 0.0_f32
        weight_base = channel * kernel
        (kernel - 1).times do |time|
          acc += @conv_state[time * qkv_dim + channel] * weights[weight_base + time]
        end
        acc += qkv_mixed[channel] * weights[weight_base + kernel - 1]
        acc
      end
    end

    private def shift_conv_state!(qkv_mixed : Array(Float32)) : Nil
      history = @config.conv_kernel - 1
      return if history == 0

      qkv_dim = @config.qkv_dim
      if history > 1
        (history - 1).times do |time|
          source = (time + 1) * qkv_dim
          destination = time * qkv_dim
          qkv_dim.times { |channel| @conv_state[destination + channel] = @conv_state[source + channel] }
        end
      end
      destination = (history - 1) * qkv_dim
      qkv_dim.times { |channel| @conv_state[destination + channel] = qkv_mixed[channel] }
    end

    private def softplus(value : Float32) : Float32
      return value if value > 20.0_f32
      return Math.exp(value).to_f32 if value < -20.0_f32

      Math.log(1.0_f32 + Math.exp(value)).to_f32
    end

    private def require_size!(values : Array(Float32), expected : Int32, name : String) : Nil
      unless values.size == expected
        raise ArgumentError.new("Qwen4 #{name} has #{values.size} values; expected #{expected}")
      end
    end
  end
end
