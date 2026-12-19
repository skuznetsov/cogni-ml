require "./latent_light_factors"

module ML::QwenImage21::Studio
  class LatentLightFactors
    # Reversible lifting on aligned VAE surfaces. A fitted transform and
    # support define one coordinate system. Exchange factors only within it.
    class Invertible
      alias Coordinates = Array(Float64)
      record Parts, texture : Coordinates, light : Coordinates
      private record Fit, probe : Coordinates, response : Coordinates, pivot : Int32, norm2 : Float64

      @size : Int32
      @blocks : Array(Array(Int32))
      @fit : Fit?

      def initialize(@width : Int32, @height : Int32, @channels : Int32, support : Array(Bool)? = nil)
        LatentLightFactors.new(@width, @height, @channels)
        n = @width * @height
        raise ArgumentError.new("invalid support") if support && support.size != n
        @size = n * @channels
        @blocks = blocks(support)
        raise ArgumentError.new("need two active blocks") if @blocks.size < 2
      end

      # Train on entire aligned surfaces. The edit support never selects
      # training data. Mean exposure belongs to texture, not relative light.
      def fit(examples : Enumerable(Example), ridge : Float64 = 0.005)
        raise ArgumentError.new("invalid ridge") unless ridge.finite? && ridge > 0
        probe, response = Ridge.new(@channels, 1), Ridge.new(3, @channels)
        grid = blocks(nil)
        examples.each do |ex|
          check(ex.lit, @size)
          check(ex.neutral, @size)
          check(ex.log_gain, @width * @height)
          x = grid.map { |ids| average(ex.lit, ids) }
          base = grid.map { |ids| average(ex.neutral, ids) }
          gain = grid.map { |ids| ids.sum(0.0) { |i| ex.log_gain[i].to_f64 } / ids.size }
          mean = gain.sum / grid.size
          [x, base].each do |rows|
            @channels.times do |c|
              mu = rows.sum(0.0) { |r| r[c] } / grid.size
              rows.each { |r| r[c] -= mu }
            end
          end
          grid.size.times do |i|
            s = gain[i] - mean
            probe.add(x[i], [s])
            response.add(basis(s), Coordinates.new(@channels) { |c| x[i][c] - base[i][c] })
          end
        end
        w = probe.solve(ridge)
        norm2 = w.sum { |v| v * v }
        raise ArgumentError.new("degenerate light projection") unless norm2.finite? && norm2 > 1e-18
        @fit = Fit.new(w, response.solve(ridge), w.each_index.max_by { |i| w[i].abs }, norm2)
        self
      end

      # For B blocks, keep B-1 centered projections and one shared DC.
      # Subtracting D(s) makes the mean projection of each residual equal
      # to DC, so we can omit one pivot per block. No original is cached.
      def encode(z : Field | Coordinates) : Parts
        fit = trained
        check(z, @size)
        s = @blocks.map { |ids| dot(average(z, ids), fit.probe) }
        dc = s.sum / s.size
        s.map! { |v| v - dc }
        residual = z.map(&.to_f64)
        @blocks.each_with_index do |ids, b|
          d = lift(s[b], fit)
          ids.each do |i|
            @channels.times { |c| residual[i * @channels + c] -= d[c] }
          end
        end
        texture = Coordinates.new(@size - s.size + 1)
        texture << dc
        each_free { |j| texture << residual[j] }
        s.pop
        check(texture, @size - s.size)
        check(s, @blocks.size - 1)
        Parts.new(texture, s)
      end

      def decode(texture : Coordinates, light : Coordinates) : Field
        result = decode64(texture, light).map(&.to_f32)
        check(result, @size)
        result
      end

      # Keep intermediate edits wide until the final VAE handoff. Rounding
      # an exchanged tensor to Float32 can lose bits before the inverse swap.
      def decode64(texture : Coordinates, light : Coordinates) : Coordinates
        fit = trained
        check(texture, @size - @blocks.size + 1)
        check(light, @blocks.size - 1)
        s = light + [-light.sum]
        z = Coordinates.new(@size, 0.0)
        k = 0
        each_free do |j|
          k += 1
          z[j] = texture[k]
        end
        @blocks.each_with_index do |ids, b|
          missing = (texture[0] - dot(average(z, ids), fit.probe)) * ids.size
          z[ids.first * @channels + fit.pivot] = missing / fit.probe[fit.pivot]
          d = lift(s[b], fit)
          ids.each do |i|
            @channels.times { |c| z[i * @channels + c] += d[c] }
          end
        end
        check(z, @size)
        z
      end

      def swap(source : Field, donor : Field) : Field
        decode(encode(source).texture, encode(donor).light)
      end

      # With two aligned observations of the donor, cancel the part of its
      # projected light that is constant across both material observations.
      def shift(light : Coordinates, from : Coordinates, to : Coordinates) : Coordinates
        trained
        n = @blocks.size - 1
        check(light, n)
        check(from, n)
        check(to, n)
        result = Coordinates.new(n) { |i| light[i] + (to[i] - from[i]) }
        check(result, n)
        result
      end

      private def trained
        @fit || raise ArgumentError.new("fit first")
      end

      private def check(values, size)
        raise ArgumentError.new("invalid factor field") unless values.size == size && values.all?(&.finite?)
      end

      private def blocks(support)
        grid = [] of Array(Int32)
        0.step(to: @height - 1, by: 2) do |y|
          0.step(to: @width - 1, by: 2) do |x|
            ids = [] of Int32
            (y...Math.min(y + 2, @height)).each do |v|
              (x...Math.min(x + 2, @width)).each do |u|
                i = v * @width + u
                ids << i if support.nil? || support[i]
              end
            end
            grid << ids unless ids.empty?
          end
        end
        grid
      end

      # Partial blocks may put pivots out of raster order.
      private def each_free(&)
        pivot = trained.pivot
        skip = @blocks.map { |ids| ids.first * @channels + pivot }.sort!
        k = 0
        @size.times do |i|
          if k < skip.size && skip[k] == i
            k += 1
          else
            yield i
          end
        end
      end

      private def average(z, ids)
        Coordinates.new(@channels) do |c|
          ids.sum(0.0) { |i| z[i * @channels + c].to_f64 } / ids.size
        end
      end

      private def basis(s)
        [s, s * s, s * s.abs]
      end

      private def dot(a, b)
        @channels.times.sum(0.0) { |c| a[c] * b[c] }
      end

      # Project the learned nonlinear response onto w.D(s) = s. This
      # constraint, not the regression accuracy, guarantees invertibility.
      private def lift(s, fit)
        x = basis(s)
        d = Coordinates.new(@channels) do |c|
          x.size.times.sum(0.0) { |k| x[k] * fit.response[k * @channels + c] }
        end
        correction = (s - dot(d, fit.probe)) / fit.norm2
        @channels.times { |c| d[c] += correction * fit.probe[c] }
        d
      end
    end
  end
end
