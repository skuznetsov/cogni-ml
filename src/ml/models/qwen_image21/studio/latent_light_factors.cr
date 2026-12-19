module ML::QwenImage21::Studio
  # Experimental two-stage supervised factorization of aligned HWC VAE tokens.
  # The scalar field is relative log illumination. The residual still contains
  # absolute exposure and any texture-light interactions the model cannot fit.
  class LatentLightFactors
    alias Field = Array(Float32)
    record Example, neutral : Field, lit : Field, log_gain : Field

    # Accumulate normal equations without holding the patch matrix in memory.
    # Positive ridge (scaled by mean feature energy) permits duplicate channels.
    private class Ridge
      @gram : Array(Float64)
      @rhs : Array(Float64)

      def initialize(@n : Int32, @outputs : Int32)
        @gram = Array.new(@n * @n, 0.0)
        @rhs = Array.new(@n * @outputs, 0.0)
      end

      def add(x : Array(Float64), y : Array(Float64))
        @n.times do |i|
          v = x[i]
          (i + 1).times { |j| @gram[i * @n + j] += v * x[j] }
          @outputs.times { |j| @rhs[i * @outputs + j] += v * y[j] }
        end
      end

      def solve(ridge : Float64)
        a, b, n, m = @gram, @rhs, @n, @outputs
        scale = n.times.sum(0.0) { |i| a[i * n + i] } / n
        raise ArgumentError.new("no spatial variation in training features") unless scale > 0
        n.times do |i|
          a[i * n + i] += ridge * scale
          (i + 1).times do |j|
            v = a[i * n + j]
            j.times { |k| v -= a[i * n + k] * a[j * n + k] }
            if i == j
              raise ArgumentError.new("unstable ridge fit") unless v.finite? && v > 0
              a[i * n + i] = Math.sqrt(v)
            else
              a[i * n + j] = v / a[j * n + j]
            end
          end
        end
        m.times do |c|
          n.times do |i|
            v = b[i * m + c]
            i.times { |k| v -= a[i * n + k] * b[k * m + c] }
            b[i * m + c] = v / a[i * n + i]
          end
          (n - 1).downto(0) do |i|
            v = b[i * m + c]
            (i + 1...n).each { |k| v -= a[k * n + i] * b[k * m + c] }
            b[i * m + c] = v / a[i * n + i]
          end
        end
        raise ArgumentError.new("non-finite coefficients") unless b.all?(&.finite?)
        b
      end
    end

    @count : Int32
    @encoder : Array(Float64)?
    @decoder : Array(Float64)?

    def initialize(@width : Int32, @height : Int32, @channels : Int32)
      unless @width > 0 && @height > 0 && (1..1024).includes?(@channels) &&
             @width.to_i64 * @height <= Int32::MAX // @channels
        raise ArgumentError.new("invalid latent shape")
      end
      @count = @width * @height
    end

    # Fit a probe for log gain and a separate 5x5 synthesis kernel for
    # material-matched latent differences. Only training uses neutral pairs.
    def fit(examples : Enumerable(Example), ridge : Float64 = 0.005)
      raise ArgumentError.new("invalid ridge") unless ridge.finite? && ridge > 0
      probe, synthesis = Ridge.new(2 * @channels, 1), Ridge.new(25, @channels)
      x, patch = Array.new(2 * @channels, 0.0), Array.new(25, 0.0)
      y, delta = [0.0], Array.new(@channels, 0.0)
      examples.each do |ex|
        z = centered(ex.lit, @channels)
        base = centered(ex.neutral, @channels)
        gain = centered(ex.log_gain, 1)
        @count.times do |i|
          features(z, i, x)
          y[0] = gain[i]
          probe.add(x, y)
          neighborhood(gain, i, patch)
          @channels.times do |c|
            j = i * @channels + c
            delta[c] = z[j] - base[j]
          end
          synthesis.add(patch, delta)
        end
      end
      encoder, decoder = probe.solve(ridge), synthesis.solve(ridge)
      @encoder, @decoder = encoder, decoder
      self
    end

    def light(z : Field) : Field
      w = @encoder || raise ArgumentError.new("fit first")
      values = centered(z, @channels)
      x = Array.new(2 * @channels, 0.0)
      result = Field.new(@count) do |i|
        features(values, i, x)
        x.size.times.sum(0.0) { |k| x[k] * w[k] }.to_f32
      end
      centered(result, 1).map(&.to_f32)
    end

    # With source and donor log gain estimates s and d, the residual is
    # z - D(s). Linearity lets us synthesize z + D(d - s) in one pass.
    def swap(source : Field, donor : Field) : Field
      relight(source, light(source), light(donor))
    end

    def relight(source : Field, from : Field, to : Field) : Field
      w = @decoder || raise ArgumentError.new("fit first")
      validate(source, @count * @channels)
      a, b = centered(from, 1), centered(to, 1)
      change = Array.new(@count) { |i| b[i] - a[i] }
      patch = Array.new(25, 0.0)
      result = source.dup
      @count.times do |i|
        neighborhood(change, i, patch)
        @channels.times do |c|
          v = 25.times.sum(0.0) { |k| patch[k] * w[k * @channels + c] }
          j = i * @channels + c
          result[j] = (source[j] + v).to_f32 unless v.zero?
        end
      end
      validate(result, source.size)
      result
    end

    private def validate(values, size)
      raise ArgumentError.new("invalid field") unless values.size == size && values.all?(&.finite?)
    end

    private def centered(values, channels)
      validate(values, @count * channels)
      means = Array.new(channels, 0.0)
      values.each_with_index { |v, i| means[i % channels] += v }
      means.map! { |v| v / @count }
      Array.new(values.size) { |i| values[i].to_f64 - means[i % channels] }
    end

    private def index(x, y)
      y.clamp(0, @height - 1) * @width + x.clamp(0, @width - 1)
    end

    private def neighborhood(gain, i, patch)
      y, x = i.divmod(@width)
      5.times do |dy|
        5.times { |dx| patch[dy * 5 + dx] = gain[index(x + dx - 2, y + dy - 2)] }
      end
    end

    # Local features plus a separable [1 2 1] blur of each latent channel.
    private def features(z, i, out_features)
      y, x = i.divmod(@width)
      @channels.times do |c|
        out_features[c] = z[i * @channels + c]
        out_features[@channels + c] = 0.0
      end
      (-1..1).each do |dy|
        (-1..1).each do |dx|
          weight = (dx.zero? ? 2 : 1) * (dy.zero? ? 2 : 1) / 16.0
          offset = index(x + dx, y + dy) * @channels
          @channels.times { |c| out_features[@channels + c] += weight * z[offset + c] }
        end
      end
    end
  end
end
