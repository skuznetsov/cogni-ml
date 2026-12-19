module ML::QwenImage21::Studio
  # Experimental motion of an observed rigid face at fixed orientation.
  # Support and displacement contain geometry only. All colors come from
  # the source encoding or the unmarked calibration set.
  class MarkedTransport
    GRID  = 12
    SITES = GRID * GRID

    record Support, object : Array(Float32), slab : Array(Float32), table : Array(Float32), bar : Array(Float32) = Array(Float32).new(SITES, 0_f32) do
      def self.pool(features : Array(Float32), visibility : Array(Float32))
        unless features.size == 96*96*6 && visibility.size == 96*96*2
          raise ArgumentError.new("Invalid field size")
        end
        obj, slab, table, bar = {0, 1, 2, 3}.map { Array(Float32).new(SITES, 0_f32) }
        (96*96).times do |i|
          site = (i//768)*GRID + (i % 96)//8
          obj[site] += features[6*i]/64
          bar[site] += features[6*i + 2]/64
          slab[site] += visibility[2*i]/64
          table[site] += visibility[2*i + 1]/64
        end
        new(obj, slab, table, bar)
      end

      def validate
        {object, slab, table, bar}.each do |field|
          unless field.size == SITES && field.all? { |p| 0 <= p <= 1.00001 }
            raise ArgumentError.new("Invalid support")
          end
        end
      end

      def shadow(i)
        slab[i] + table[i]
      end
    end

    def initialize(@a : Support, @b : Support, @dx : Int32, @dy : Int32,
                   @shadow_dx : Float64, @shadow_dy : Float64)
      @a.validate
      @b.validate
      unless @shadow_dx.finite? && @shadow_dy.finite? && @shadow_dx.abs <= 384 && @shadow_dy.abs <= 384 &&
             -192 <= @dx <= 192 && -192 <= @dy <= 192
        raise ArgumentError.new("Invalid motion")
      end
    end

    # Backproject token centers. Missing samples contribute zero residual.
    private def samples(site, dx, dy)
      x = site % GRID - dx/16.0
      y = site//GRID - dy/16.0
      left, top = x.floor.to_i, y.floor.to_i
      result = [] of Tuple(Int32, Float32)
      2.times do |j|
        2.times do |i|
          u, v = left + i, top + j
          next unless 0 <= u < GRID && 0 <= v < GRID
          weight = (1 - (x - u).abs)*(1 - (y - v).abs)
          result << {v*GRID + u, weight.to_f32} if weight > 0
        end
      end
      result
    end

    # A partially covered site can carry details anywhere in its receptive field.
    private def gate(coverage)
      Math.min(1_f32, coverage*8_f32)
    end

    private def mix(a, b, weight)
      return a if weight <= 0
      return b if weight >= 1
      a + weight*(b - a)
    end

    # Probe whether neighboring context, including tokens with no visible
    # face coverage, is needed to decode the observed colors coherently.
    private def neighborhood(site)
      x, y = site % GRID, site//GRID
      coverage = support = 0_f32
      (Math.max(0, y - 1)..Math.min(GRID - 1, y + 1)).each do |v|
        (Math.max(0, x - 1)..Math.min(GRID - 1, x + 1)).each do |u|
          j = v*GRID + u
          coverage = Math.max(coverage, @b.object[j])
          support = Math.max(support, @a.object[j] + @b.object[j] + @a.shadow(j) + @b.shadow(j))
        end
      end
      {Math.max(coverage*0.9_f32, Math.min(1_f32, @b.object[site]*16_f32)), gate(support)}
    end

    def predict(source : Array(Float32), background : Array(Float32),
                predicted_a : Array(Float32), predicted_b : Array(Float32))
      unless source.size > 0 && source.size % SITES == 0 &&
             {source, background, predicted_a, predicted_b}.all? { |z| z.size == source.size && z.all?(&.finite?) }
        raise ArgumentError.new("Invalid latent tensor")
      end
      shift, geometry, residual = source.dup, source.dup, source.dup
      context = source.dup
      outputs = {"shift" => shift, "geometry" => geometry, "residual" => residual, "context" => context}
      return outputs if @dx == 0 && @dy == 0 && @shadow_dx == 0 && @shadow_dy == 0 && @a == @b && predicted_a == predicted_b
      channels = source.size//SITES
      SITES.times do |i|
        old = gate(@a.object[i])
        dest = gate(@b.object[i])
        changed = gate(@a.object[i] + @b.object[i] + @a.shadow(i) + @b.shadow(i))
        observed, expanded = neighborhood(i)
        next if expanded.zero?
        face = samples(i, @dx, @dy)
        # Avoid carrying a stationary bar to the other side of the scene.
        carried_bar = face.sum(0_f32) { |j, w| @a.bar[j]*w }
        observed *= 1_f32 - gate((carried_bar - @b.bar[i]).abs)
        observed = 0_f32 if face.empty?
        # A shadow can cross the step. Only reuse attenuation observed on
        # the same material, and never borrow the face as a shadow sample.
        shadow = samples(i, @shadow_dx, @shadow_dy).map do |j, w|
          common = Math.min(@b.slab[i], @a.slab[j]) + Math.min(@b.table[i], @a.table[j])
          {j, w*(1_f32 - gate(@a.object[j]))*common/Math.max(0.125_f32, @a.shadow(j))}
        end
        channels.times do |ch|
          k = i*channels + ch
          raw = detail = shade = 0_f32
          face.each do |j, w|
            p = j*channels + ch
            raw += w*source[p]
            detail += w*(source[p] - predicted_a[p])
          end
          shadow.each do |j, w|
            p = j*channels + ch
            shade += w*(source[p] - background[p])
          end
          shift[k] = mix(mix(source[k], background[k], old), raw, dest)
          geometry[k] = mix(source[k], mix(background[k] + shade, raw, dest), changed)
          residual[k] = mix(source[k], predicted_b[k] + dest*detail, changed)
          context[k] = mix(source[k], mix(predicted_b[k], raw, observed), expanded)
        end
      end
      raise ArgumentError.new("Nonfinite transport") unless outputs.values.all?(&.all?(&.finite?))
      outputs
    end
  end
end
