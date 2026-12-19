require "./latent_light_factors"

module ML::QwenImage21::Studio
  class LatentLightFactors
    # Linear, supervised responses in aligned portrait VAE tokens. Controls
    # retain their absolute log gains and their 4x spatial sampling grid.
    # Training examples are cumulative stages, from the unlit approximation
    # to neutral shape shading, directional diffuse light and added highlights.
    # Material is a residual. It includes any light the responses missed.
    class Portrait
      alias Parameters = NamedTuple(width: Int32, height: Int32, channels: Int32,
        forward: Array(Array(Float64)), inverse: Array(Float64))

      record Example, material : Field, shaped : Field, diffuse : Field, full : Field,
        geometry_field : Field, diffuse_field : Field, specular_field : Field

      record Controls, geometry : Field, diffuse : Field, specular : Field

      record Parts, material : Array(Float64), geometry : Array(Float64),
        diffuse : Array(Float64), specular : Array(Float64), controls : Controls

      @forward : Array(Array(Float64))?
      @inverse : Array(Float64)?

      def initialize(@width : Int32, @height : Int32, @channels : Int32)
        unless @width > 0 && @height > 0 && (1..1024).includes?(@channels) &&
               @width.to_i64 * @height <= Int32::MAX // Math.max(16, @channels)
          raise ArgumentError.new("invalid portrait shape")
        end
        @count = @width * @height
        @size = @count * @channels
        @field_size = @count * 16
      end

      def self.from_parameters(parameters : Parameters)
        new(parameters[:width], parameters[:height], parameters[:channels])
          .restore(parameters[:forward], parameters[:inverse])
      end

      protected def restore(forward, inverse)
        raise ArgumentError.new("expected three portrait responses") unless forward.size == 3
        forward.each { |head| validate(head, 64 * @channels) }
        validate(inverse, (2 * @channels + 1) * 48)
        @forward, @inverse = forward.map(&.dup), inverse.dup
        self
      end

      def fit(examples : Enumerable(Example), ridge : Float64 = 0.005)
        raise ArgumentError.new("invalid ridge") unless ridge.finite? && ridge > 0
        heads = Array.new(3) { Ridge.new(64, @channels) }
        probe = Ridge.new(2 * @channels + 1, 48)
        patch = Array.new(64, 0.0)
        delta = Array.new(@channels, 0.0)
        features = Array.new(2 * @channels + 1, 0.0)
        targets = Array.new(48, 0.0)
        examples.each do |ex|
          [ex.material, ex.shaped, ex.diffuse, ex.full].each { |z| validate(z, @size) }
          fields = [ex.geometry_field, ex.diffuse_field, ex.specular_field]
          fields.each { |f| validate(f, @field_size) }
          stages = [ex.material, ex.shaped, ex.diffuse, ex.full]
          @count.times do |i|
            3.times do |head|
              neighborhood(fields[head], i, patch)
              @channels.times do |c|
                j = i * @channels + c
                delta[c] = stages[head + 1][j].to_f64 - stages[head][j]
              end
              heads[head].add(patch, delta)
            end
            features_at(ex.full, i, features)
            3.times do |head|
              16.times { |k| targets[head * 16 + k] = fields[head][field_index(i, k)] }
            end
            probe.add(features, targets)
          end
        end
        forward = heads.map { |head| head.solve(ridge) }
        inverse = probe.solve(ridge)
        @forward, @inverse = forward, inverse
        self
      end

      def parameters : Parameters
        forward, inverse = weights
        {width: @width, height: @height, channels: @channels, forward: forward.map(&.dup), inverse: inverse.dup}
      end

      def estimate(z : Field) : Controls
        _, w = weights
        validate(z, @size)
        x = Array.new(2 * @channels + 1, 0.0)
        fields = Array.new(3) { Array.new(@field_size, 0_f32) }
        @count.times do |i|
          features_at(z, i, x)
          3.times do |head|
            16.times do |k|
              out = head * 16 + k
              v = x.size.times.sum(0.0) { |j| x[j] * w[j * 48 + out] }.to_f32
              raise ArgumentError.new("non-finite estimate") unless v.finite?
              fields[head][field_index(i, k)] = v
            end
          end
        end
        Controls.new(fields[0], fields[1], fields[2])
      end

      def decompose(z : Field, controls : Controls) : Parts
        forward, _ = weights
        validate(z, @size)
        fields = [controls.geometry, controls.diffuse, controls.specular]
        fields.each { |f| validate(f, @field_size) }
        parts = fields.map_with_index { |f, head| response(f, forward[head]) }
        material = Array.new(@size) { |j| z[j].to_f64 - parts[0][j] - parts[1][j] - parts[2][j] }
        Parts.new(material, parts[0], parts[1], parts[2], copy_controls(controls))
      end

      def compose64(parts : Parts) : Array(Float64)
        weights
        validate_parts(parts)
        Array.new(@size) { |j| parts.material[j] + parts.geometry[j] + parts.diffuse[j] + parts.specular[j] }
      end

      def compose(parts : Parts) : Field
        result = compose64(parts).map(&.to_f32)
        validate(result, @size)
        result
      end

      # This intervention keeps shape shading fixed. Its contribution cancels
      # in the edit delta, so edit accuracy alone cannot validate shape recovery.
      # Keep the wide parts for undo. Decomposing a rounded edit loses bits.
      def relight(parts : Parts, target : Controls) : Parts
        forward, _ = weights
        validate_parts(parts)
        [target.geometry, target.diffuse, target.specular].each { |f| validate(f, @field_size) }
        Parts.new(parts.material, parts.geometry, response(target.diffuse, forward[1]),
          response(target.specular, forward[2]),
          Controls.new(parts.controls.geometry.dup, target.diffuse.dup, target.specular.dup))
      end

      private def validate_parts(parts : Parts)
        [parts.material, parts.geometry, parts.diffuse, parts.specular].each { |p| validate(p, @size) }
        [parts.controls.geometry, parts.controls.diffuse, parts.controls.specular].each { |f| validate(f, @field_size) }
      end

      private def copy_controls(c : Controls)
        Controls.new(c.geometry.dup, c.diffuse.dup, c.specular.dup)
      end

      private def weights
        forward = @forward || raise ArgumentError.new("fit first")
        inverse = @inverse || raise ArgumentError.new("fit first")
        {forward, inverse}
      end

      private def validate(values, size)
        raise ArgumentError.new("invalid portrait field") unless values.size == size && values.all?(&.finite?)
      end

      private def index(x, y)
        y.clamp(0, @height - 1) * @width + x.clamp(0, @width - 1)
      end

      private def field_index(i, k)
        y, x = i.divmod(@width)
        dy, dx = k.divmod(4)
        (4 * y + dy) * (4 * @width) + 4 * x + dx
      end

      private def neighborhood(field, i, patch)
        y, x = i.divmod(@width)
        8.times do |dy|
          8.times do |dx|
            yy = (4 * y - 2 + dy).clamp(0, 4 * @height - 1)
            xx = (4 * x - 2 + dx).clamp(0, 4 * @width - 1)
            patch[dy * 8 + dx] = field[yy * (4 * @width) + xx]
          end
        end
      end

      private def response(field, w)
        patch = Array.new(64, 0.0)
        result = Array.new(@size, 0.0)
        @count.times do |i|
          neighborhood(field, i, patch)
          @channels.times do |c|
            result[i * @channels + c] = 64.times.sum(0.0) { |k| patch[k] * w[k * @channels + c] }
          end
        end
        raise ArgumentError.new("non-finite response") unless result.all?(&.finite?)
        result
      end

      # Token channels and a clamped 3x3 binomial pool share one probe Gram.
      private def features_at(z, i, x)
        y, col = i.divmod(@width)
        @channels.times do |c|
          x[c] = z[i * @channels + c]
          x[@channels + c] = 0.0
        end
        (-1..1).each do |dy|
          (-1..1).each do |dx|
            weight = (dx.zero? ? 2 : 1) * (dy.zero? ? 2 : 1) / 16.0
            offset = index(col + dx, y + dy) * @channels
            @channels.times { |c| x[@channels + c] += weight * z[offset + c] }
          end
        end
        x[2 * @channels] = 1.0
      end
    end
  end
end
