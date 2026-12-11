# Ideogram 4.6's resolution-aware logit-normal flow schedule and Euler update.
# The defaults follow the pinned V4_6_TURBO_12 preset in the released pipeline.

module ML::Ideogram46
  enum TimestepPrecision
    Float32
    BFloat16
  end

  class FlowMatchSchedule
    getter timesteps : Array(Float32)
    getter step_deltas : Array(Float32)
    getter terminal_timestep : Float32
    getter mean : Float64

    def initialize(
      @timesteps : Array(Float32),
      @step_deltas : Array(Float32),
      @terminal_timestep : Float32,
      @mean : Float64,
    )
      unless @timesteps.size == @step_deltas.size
        raise ArgumentError.new("timestep and Euler interval counts differ")
      end
      unless @timesteps.all?(&.finite?) && @step_deltas.all?(&.finite?) &&
             @terminal_timestep.finite? && @mean.finite?
        raise ArgumentError.new("flow schedule values must be finite")
      end
    end

    def step_count : Int32
      @timesteps.size
    end

    # Matches the model input cast in the upstream transformer: the pipeline
    # creates t as Float32 and the transformer casts it to its parameter dtype.
    def model_timestep(index : Int32,
                       precision : TimestepPrecision = TimestepPrecision::Float32) : Float32
      check_index(index)
      timestep = @timesteps[index]
      case precision
      when .float32?
        timestep
      when .b_float16?
        round_to_bfloat16(timestep)
      else
        raise ArgumentError.new("unsupported timestep precision")
      end
    end

    # The official pipeline updates z with `z = z + v * (s_val - t_val)`.
    # Keeping the multiply and add as separate Float32 operations matches its
    # CPU tensor path and preserves the sign/order of the schedule interval.
    def step(sample : Array(Float32), velocity : Array(Float32), index : Int32) : Array(Float32)
      check_index(index)
      unless sample.size == velocity.size
        raise ArgumentError.new("sample and velocity sizes differ")
      end

      delta = @step_deltas[index]
      Array(Float32).new(sample.size) do |value_index|
        sample[value_index] + velocity[value_index] * delta
      end
    end

    private def check_index(index : Int32) : Nil
      unless index >= 0 && index < step_count
        raise IndexError.new("flow step #{index} is outside 0...#{step_count}")
      end
    end

    private def round_to_bfloat16(value : Float32) : Float32
      raise ArgumentError.new("BF16 timestep conversion requires a finite value") unless value.finite?

      bits = value.unsafe_as(UInt32)
      least_significant_bit = (bits >> 16) & 1_u32
      rounding_bias = 0x7fff_u32 &+ least_significant_bit
      rounded = ((bits &+ rounding_bias) & 0xffff0000_u32).unsafe_as(Float32)
      raise ArgumentError.new("BF16 timestep conversion produced a non-finite value") unless rounded.finite?
      rounded
    end
  end

  module FlowMatch
    DEFAULT_NUM_STEPS    =       12
    DEFAULT_MU           = 1.25_f64
    DEFAULT_STD          = 2.25_f64
    DEFAULT_ALPHA        = 0.25_f64
    DEFAULT_KNOWN_HEIGHT =      512
    DEFAULT_KNOWN_WIDTH  =      512

    # Returns model-facing timesteps and Euler intervals in inference order.
    # `height` and `width` match the upstream (height, width) call; only their
    # product affects the resolution shift.
    def self.schedule(
      height : Int32,
      width : Int32,
      num_steps : Int32 = DEFAULT_NUM_STEPS,
      mu : Float64 = DEFAULT_MU,
      std : Float64 = DEFAULT_STD,
      alpha : Float64 = DEFAULT_ALPHA,
      known_height : Int32 = DEFAULT_KNOWN_HEIGHT,
      known_width : Int32 = DEFAULT_KNOWN_WIDTH,
    ) : FlowMatchSchedule
      raise ArgumentError.new("image height and width must be positive") unless height > 0 && width > 0
      raise ArgumentError.new("known height and width must be positive") unless known_height > 0 && known_width > 0
      raise ArgumentError.new("num_steps must be positive") unless num_steps > 0
      unless mu.finite? && std.finite? && alpha.finite? && std > 0.0_f64
        raise ArgumentError.new("flow sampler parameters must be finite and std must be positive")
      end

      image_pixels = height.to_i64 * width
      known_pixels = known_height.to_i64 * known_width
      mean = mu + alpha * Math.log(image_pixels.to_f64 / known_pixels.to_f64)
      unless mean.finite?
        raise ArgumentError.new("resolution-adjusted schedule mean must be finite")
      end

      # The official pipeline passes torch.linspace(..., dtype=float32) values
      # into a schedule that first widens each value to Float64. Construct the
      # same Float32 grid values before applying the logit-normal transform.
      intervals = Array(Float32).new(num_steps + 1) do |index|
        (index.to_f64 / num_steps).to_f32
      end

      model_timesteps = [] of Float32
      step_deltas = [] of Float32
      num_steps.times do |step_index|
        interval_index = num_steps - step_index
        timestep = logit_normal(intervals[interval_index], mean, std)
        previous_timestep = logit_normal(intervals[interval_index - 1], mean, std)
        model_timesteps << timestep
        step_deltas << (previous_timestep - timestep)
      end

      terminal_timestep = logit_normal(intervals[0], mean, std)
      FlowMatchSchedule.new(model_timesteps, step_deltas, terminal_timestep, mean)
    end

    private def self.logit_normal(t : Float32, mean : Float64, std : Float64) : Float32
      minimum = 1.0_f64 / (1.0_f64 + Math.exp(9.0_f64))  # logsnr_max = 18
      maximum = 1.0_f64 / (1.0_f64 + Math.exp(-7.5_f64)) # logsnr_min = -15
      return maximum.to_f32 if t <= 0.0_f32
      return minimum.to_f32 if t >= 1.0_f32

      z = inverse_standard_normal(t.to_f64)
      y = mean + std * z
      logistic = if y >= 0.0_f64
                   1.0_f64 / (1.0_f64 + Math.exp(-y))
                 else
                   exp_y = Math.exp(y)
                   exp_y / (1.0_f64 + exp_y)
                 end
      (1.0_f64 - logistic).clamp(minimum, maximum).to_f32
    end

    # Peter J. Acklam's rational inverse-normal approximation. Schedule inputs
    # are Float32 grid points, and this double-precision approximation is more
    # accurate than the final Float32 schedule values need.
    private def self.inverse_standard_normal(p : Float64) : Float64
      if p <= 0.0_f64 || p >= 1.0_f64
        raise ArgumentError.new("normal quantile input must be in (0, 1)")
      end

      a1 = -3.969683028665376e+01_f64
      a2 = 2.209460984245205e+02_f64
      a3 = -2.759285104469687e+02_f64
      a4 = 1.383577518672690e+02_f64
      a5 = -3.066479806614716e+01_f64
      a6 = 2.506628277459239e+00_f64
      b1 = -5.447609879822406e+01_f64
      b2 = 1.615858368580409e+02_f64
      b3 = -1.556989798598866e+02_f64
      b4 = 6.680131188771972e+01_f64
      b5 = -1.328068155288572e+01_f64
      c1 = -7.784894002430293e-03_f64
      c2 = -3.223964580411365e-01_f64
      c3 = -2.400758277161838e+00_f64
      c4 = -2.549732539343734e+00_f64
      c5 = 4.374664141464968e+00_f64
      c6 = 2.938163982698783e+00_f64
      d1 = 7.784695709041462e-03_f64
      d2 = 3.224671290700398e-01_f64
      d3 = 2.445134137142996e+00_f64
      d4 = 3.754408661907416e+00_f64

      if p < 0.02425_f64
        q = Math.sqrt(-2.0_f64 * Math.log(p))
        numerator = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6)
        denominator = ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0_f64)
        numerator / denominator
      elsif p > 1.0_f64 - 0.02425_f64
        q = Math.sqrt(-2.0_f64 * Math.log(1.0_f64 - p))
        numerator = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6)
        denominator = ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0_f64)
        -numerator / denominator
      else
        q = p - 0.5_f64
        r = q * q
        numerator = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q
        denominator = (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0_f64)
        numerator / denominator
      end
    end
  end
end
