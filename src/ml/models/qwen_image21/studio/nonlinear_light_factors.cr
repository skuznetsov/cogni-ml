require "./latent_light_factors"

module ML::QwenImage21::Studio
  class LatentLightFactors
    # A supervised nonlinear extension for controlled, aligned surfaces.
    # The input and output of the swap are ordinary packed VAE tensors.
    class Nonlinear
      private record Fit, probe : LatentLightFactors, knots : Array(Float64), response : Array(Array(Float64))
      @fit : Fit?
      @count : Int32

      def initialize(@width : Int32, @height : Int32, @channels : Int32)
        LatentLightFactors.new(@width, @height, @channels)
        @count = @width * @height
      end

      # Learn a multiscale spline of the first-stage light probe. The targets
      # are shared across materials. Learn channel response against paired
      # neutral tensors, including a gain term for material-dependent contrast.
      def fit(examples : Array(Example))
        probe = LatentLightFactors.new(@width, @height, @channels).fit(examples)
        reg = Ridge.new(FEATURES, 1)
        responses = Array.new(@channels) { Ridge.new(4, 1) }
        row = Array.new(4, 0.0)
        y = [0.0]
        zero = Field.new(@count, 0_f32)
        blank = Field.new(@count * @channels, 0_f32)
        examples.each do |ex|
          gain = relative(ex.log_gain)
          each_feature(probe.light(ex.lit)) do |i, x|
            y[0] = gain[i]
            reg.add(x, y)
          end
          basis = probe.relight(blank, zero, gain)
          means = Array.new(@channels, 0.0)
          ex.lit.each_with_index { |v, j| means[j % @channels] += v.to_f64 - ex.neutral[j] }
          means.map! { |v| v / @count }
          ex.lit.each_with_index do |v, j|
            c = j % @channels
            s = gain[j // @channels].to_f64
            row[0] = basis[j].to_f64
            row[1] = s
            row[2] = s * s
            row[3] = s * ex.neutral[j]
            y[0] = v.to_f64 - ex.neutral[j] - means[c] - basis[j]
            responses[c].add(row, y)
          end
        end
        weights = reg.solve(0.001)
        response = responses.map { |r| r.solve(0.02) }
        @fit = Fit.new(probe, weights, response)
        self
      end

      def light(z : Field) : Field
        fit = trained
        result = Field.new(@count, 0_f32)
        each_feature(fit.probe.light(z)) do |i, x|
          result[i] = FEATURES.times.sum(0.0) { |j| x[j] * fit.knots[j] }.to_f32
        end
        relative(result)
      end

      def swap(source : Field, donor : Field) : Field
        relight(source, light(source), light(donor))
      end

      # z = gain(light) * texture + bias(light). Invert the affine response
      # at the source light and evaluate the same texture at the new light.
      # The gain floor prevents division by zero outside the training range.
      def relight(source : Field, from : Field, to : Field) : Field
        fit = trained
        validate(source, @count * @channels)
        a, b = relative(from), relative(to)
        return source.dup if a == b
        zero = Field.new(@count, 0_f32)
        blank = Field.new(source.size, 0_f32)
        da = fit.probe.relight(blank, zero, a)
        db = fit.probe.relight(blank, zero, b)
        result = Field.new(source.size) do |j|
          w = fit.response[j % @channels]
          u, v = a[j // @channels].to_f64, b[j // @channels].to_f64
          bias_a = (1.0 + w[0]) * da[j] + w[1] * u + w[2] * u * u
          bias_b = (1.0 + w[0]) * db[j] + w[1] * v + w[2] * v * v
          t = (source[j] - bias_a) / (1.0 + w[3] * u).clamp(0.5, 2.0)
          (t * (1.0 + w[3] * v).clamp(0.5, 2.0) + bias_b).to_f32
        end
        validate(result, source.size)
        result
      end

      private def trained
        @fit || raise ArgumentError.new("fit first")
      end

      private def validate(field, n)
        raise ArgumentError.new("invalid field") unless field.size == n && field.all?(&.finite?)
      end

      private def relative(s)
        validate(s, @count)
        mean = s.sum(0.0) { |v| v.to_f64 } / @count
        s.map { |v| (v - mean).to_f32 }
      end

      # Fixed hinge locations on log-gain values. Spline coefficients at
      # every scale and the interactions between scales are learned jointly.
      private RADII    = {0, 1, 2, 4}
      private FEATURES = RADII.size * 12

      private def each_feature(values, &)
        row = Array.new(FEATURES, 0.0)
        @count.times do |i|
          y, x = i.divmod(@width)
          RADII.each_with_index do |r, level|
            sum = 0.0
            n = 0
            (Math.max(y - r, 0)..Math.min(y + r, @height - 1)).each do |ny|
              (Math.max(x - r, 0)..Math.min(x + r, @width - 1)).each do |nx|
                sum += values[ny * @width + nx]
                n += 1
              end
            end
            s = sum / n
            k = level * 12
            row[k] = s
            row[k + 1] = s * values[i]
            row[k + 2] = (s - values[i]).abs
            9.times { |j| row[k + 3 + j] = Math.max(0.0, s - (j - 5) * 0.1) }
          end
          yield i, row
        end
      end
    end
  end
end
