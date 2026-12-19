module ML::QwenImage21::Studio
  # Experimental local lighting transfer on aligned, normalized HWC tokens.
  # The caller supplies a confidence field for surfaces seen in both views.
  # Keep the generator's own tokens for changed geometry and occlusions.
  class LatentLighting
    alias Field = Array(Float32)

    @count : Int32
    @size : Int32

    def initialize(@width : Int32, @height : Int32, @channels : Int32)
      unless @width > 0 && @height > 0 && @channels > 0 && @width.to_i64 * @height <= Int32::MAX // @channels
        raise ArgumentError.new("invalid latent dimensions")
      end
      @count = @width * @height
      @size = @count * @channels
    end

    # Learn one direction per codec from paired calibration latents.
    # All positions within a packed token retain their own coefficients.
    def calibrate(source : Field, dimmed : Field, coverage : Field) : Field
      validate(source, dimmed, coverage)
      total = coverage.sum(0.0) { |v| v.to_f64 }
      raise ArgumentError.new("empty calibration region") unless total > 0
      direction = Field.new(@channels) do |c|
        sum = 0.0
        @count.times do |i|
          j = i * @channels + c
          sum += coverage[i] * (dimmed[j].to_f64 - source[j])
        end
        (sum / total).to_f32
      end
      norm_squared(direction)
      direction
    end

    # Per-cell energy of the residual from a local 3x3 mean, normalized by
    # the RMS across the grid. Only this scalar crosses codec boundaries.
    # An edge can be a texture change, a shadow or a silhouette.
    def residual_guide(field : Field) : Field
      validate_field(field, @size)
      energy = Array(Float64).new(@count) do |i|
        y, x = i.divmod(@width)
        sum = 0.0
        @channels.times do |c|
          delta = 0.0
          n = 0
          (Math.max(0, y - 1)..Math.min(@height - 1, y + 1)).each do |ny|
            (Math.max(0, x - 1)..Math.min(@width - 1, x + 1)).each do |nx|
              delta += field[i * @channels + c].to_f64 - field[(ny * @width + nx) * @channels + c]
              n += 1
            end
          end
          sum += (delta / n)**2
        end
        sum
      end
      mean = energy.sum / @count
      return Field.new(@count, 0_f32) if mean.zero?
      energy.map { |v| Math.sqrt(v / mean).to_f32 }
    end

    # Conservative option for pose edits. A large change in a token or
    # its immediate neighbors may indicate newly visible geometry. Reduce
    # transfer there, using the median change on the proposed surface for
    # scale. Strong shadows can also trigger this guard.
    def stable_coverage(source : Field, edited : Field, coverage : Field) : Field
      validate(source, edited, coverage)
      magnitude = Array(Float64).new(@count) do |i|
        s = 0.0
        @channels.times do |c|
          k = i * @channels + c
          s += (source[k].to_f64 - edited[k])**2
        end
        Math.sqrt(s / @channels)
      end
      samples = [] of Float64
      magnitude.each_with_index { |v, i| samples << v if coverage[i] > 0 }
      return coverage.dup if samples.empty?
      samples.sort!
      scale = Math.max(samples[(samples.size - 1) // 2], 1e-10)
      Field.new(@count) do |i|
        y, x = i.divmod(@width)
        peak = magnitude[i]
        (Math.max(0, y - 1)..Math.min(@height - 1, y + 1)).each do |ny|
          (Math.max(0, x - 1)..Math.min(@width - 1, x + 1)).each do |nx|
            peak = Math.max(peak, magnitude[ny * @width + nx])
          end
        end
        t = (2.25 - peak / scale).clamp(0.0, 1.0)
        (coverage[i] * t * t * (3.0 - 2.0 * t)).to_f32
      end
    end

    # The low-pass baseline returns source + smooth(edit - source). An
    # optional direction restricts this increment to one calibrated axis.
    # A scalar guide modulates support without mixing different VAE channels.
    # No decoding, implicit rescaling or in-place changes to input latents.
    def transfer(source : Field, edited : Field, coverage : Field,
                 direction : Field? = nil, guide : Field? = nil) : Field
      validate(source, edited, coverage)
      norm = direction ? norm_squared(direction) : 1.0
      validate_field(guide, @count) if guide
      result = edited.dup
      pooled = Array(Float64).new(@channels, 0.0)
      coverage.each_with_index do |a, i|
        next if a.zero?
        pooled.fill(0.0)
        total = 0.0
        y, x = i.divmod(@width)
        (Math.max(y - 2, 0)..Math.min(y.to_i64 + 2, @height - 1).to_i).each do |ny|
          (Math.max(x - 2, 0)..Math.min(x.to_i64 + 2, @width - 1).to_i).each do |nx|
            j = ny * @width + nx
            next if coverage[j].zero?
            distance = (ny - y)**2 + (nx - x)**2
            w = coverage[j] * Math.exp(-distance / (2.0 * 1.25**2))
            w /= 1.0 + 4.0 * (guide[i].to_f64 - guide[j])**2 if guide
            total += w
            @channels.times do |c|
              k = j * @channels + c
              pooled[c] += w * (edited[k].to_f64 - source[k])
            end
          end
        end
        if direction
          dot = 0.0
          @channels.times { |c| dot += pooled[c] * direction[c] }
          @channels.times { |c| pooled[c] = direction[c] * (dot / norm) }
        end
        @channels.times do |c|
          k = i * @channels + c
          estimate = source[k].to_f64 + pooled[c] / total
          value = (edited[k].to_f64 * (1.0 - a) + estimate * a).to_f32
          raise ArgumentError.new("latent transfer overflow") unless value.finite?
          result[k] = value
        end
      end
      result
    end

    private def norm_squared(direction : Field) : Float64
      validate_field(direction, @channels)
      norm = direction.sum(0.0) { |v| v.to_f64**2 }
      raise ArgumentError.new("degenerate illumination direction") unless norm > 1e-16
      norm
    end

    private def validate_field(field : Field, size : Int32) : Nil
      raise ArgumentError.new("invalid latent field") unless field.size == size && field.all?(&.finite?)
    end

    private def validate(source : Field, edited : Field, coverage : Field) : Nil
      validate_field(source, @size)
      validate_field(edited, @size)
      validate_field(coverage, @count)
      raise ArgumentError.new("invalid coverage") unless coverage.all? { |w| 0 <= w <= 1 }
    end
  end
end
