require "json"

{% if flag?(:darwin) %}
  @[Link(framework: "Accelerate")]
  lib LibLatentPreviewAccelerate
    fun cblas_sgemm(layout : Int32, trans_a : Int32, trans_b : Int32,
                    m : Int32, n : Int32, k : Int32,
                    alpha : Float32, a : Float32*, lda : Int32,
                    b : Float32*, ldb : Int32, beta : Float32,
                    c : Float32*, ldc : Int32) : Void
  end
{% end %}

module ML::QwenImage21::Studio
  # Learned HWC preview decoder. Model weights are immutable after loading.
  class LatentPreviewDecoder
    private struct Layer
      getter kernel : Int32
      getter input : Int32
      getter output : Int32
      getter shuffle : Int32
      getter weights : Array(Float32)
      getter bias : Array(Float32)

      def initialize(@kernel, @input, @output, @shuffle, @weights, @bias)
      end
    end

    @mean : Array(Float32)
    @std : Array(Float32)
    @layers : Array(Layer)
    getter channels : Int32
    @ideogram : Bool

    def self.load(directory : String, codec : String) : self
      raise ArgumentError.new("unsupported preview codec") unless {"qwen", "ideogram"}.includes?(codec)
      begin
        model = JSON.parse(File.read(File.join(directory, "model.json")))
        raise ArgumentError.new("invalid preview model version or codec") unless model["version"].as_i == 1 && model["codec"].as_s == codec
        widths = model["widths"].as_a.map(&.as_i)
        raise ArgumentError.new("invalid preview widths") unless widths.size == 3 && widths.all? { |w| (1..128).includes?(w) }
        new(directory, codec, widths)
      rescue ex : JSON::ParseException | TypeCastError | KeyError | File::Error | IO::Error | OverflowError
        raise ArgumentError.new("invalid preview model: #{ex.message}")
      end
    end

    private def initialize(directory : String, codec : String, widths : Array(Int32))
      @ideogram = codec == "ideogram"
      @channels = @ideogram ? 128 : 64
      shapes = [
        {1, @channels, widths[0], 1},
        {3, widths[0], 4 * widths[1], 2},
        {3, widths[1], 4 * widths[2], 2},
        {3, widths[2], 64, 4},
      ]
      expected = 2 * @channels + shapes.sum { |(k, i, o, _)| k * k * i * o + o }
      path = File.join(directory, "weights.f32")
      raise ArgumentError.new("invalid preview weights size") unless File.size(path) == expected.to_i64 * 4
      @mean, @std, @layers = File.open(path, "rb") do |io|
        read_values = ->(n : Int32) do
          Array(Float32).new(n) do
            v = io.read_bytes(Float32, IO::ByteFormat::LittleEndian)
            raise ArgumentError.new("non-finite preview weight") unless v.finite?
            v
          end
        end
        mean = read_values.call(@channels)
        std = read_values.call(@channels)
        raise ArgumentError.new("invalid preview standard deviation") unless std.all? { |v| v > 0 }
        layers = shapes.map do |(k, i, o, r)|
          Layer.new(k, i, o, r, read_values.call(k * k * i * o), read_values.call(o))
        end
        {mean, std, layers}
      end
    end

    def start(source : Array(Float32)) : Session
      Session.new(self, source)
    end

    def normalize(source : Array(Float32), dest : Array(Float32), positions : Array(Int32)) : Nil
      # Check before writing so a rejected update cannot alter the cache.
      positions.each do |p|
        @channels.times do |c|
          i = p * @channels + c
          raise ArgumentError.new("non-finite normalized preview input") unless ((source[i] - @mean[c]) / @std[c]).finite?
        end
      end
      positions.each do |p|
        @channels.times do |c|
          i = p * @channels + c
          dest[i] = (source[i] - @mean[c]) / @std[c]
        end
      end
    end

    # The returned positions refer to the input grid of this convolution.
    def affected(index : Int32, size : Int32, dirty : Array(Int32)) : Array(Int32)
      radius = @layers[index].kernel // 2
      return dirty if radius == 0
      flags = Array(Bool).new(size * size, false)
      dirty.each do |p|
        y, x = p.divmod(size)
        (Math.max(0, y - radius)..Math.min(size - 1, y + radius)).each do |ny|
          (Math.max(0, x - radius)..Math.min(size - 1, x + radius)).each do |nx|
            flags[ny * size + nx] = true
          end
        end
      end
      positions = [] of Int32
      flags.each_with_index { |v, i| positions << i if v }
      positions
    end

    def run_layer(index : Int32, size : Int32, input : Array(Float32),
                  output : Array(Float32), positions : Array(Int32)) : Nil
      return if positions.empty?
      layer = @layers[index]
      k = layer.kernel
      ci = layer.input
      co = layer.output
      r = layer.shuffle
      channels = co // (r * r)
      depth = k * k * ci
      unless size == {32, 32, 64, 128}[index] && input.size == size * size * ci &&
             output.size == size * size * co && positions.size <= size * size &&
             positions.all? { |p| 0 <= p < size * size }
        raise ArgumentError.new("invalid preview convolution geometry")
      end
      # Gather only requested rows. Padding is zero in normalized feature space.
      columns = Array(Float32).new(positions.size * depth, 0.0_f32)
      src = input.to_unsafe
      col = columns.to_unsafe
      positions.each_with_index do |p, row|
        y, x = p.divmod(size)
        k.times do |ky|
          iy = y + ky - k // 2
          next unless 0 <= iy < size
          k.times do |kx|
            ix = x + kx - k // 2
            next unless 0 <= ix < size
            (col + row * depth + (ky * k + kx) * ci).copy_from(src + (iy * size + ix) * ci, ci)
          end
        end
      end
      result = Array(Float32).new(positions.size * co, 0.0_f32)
      {% if flag?(:darwin) %}
        LibLatentPreviewAccelerate.cblas_sgemm(
          101, 111, 112, positions.size, co, depth, 1.0_f32,
          col, depth, layer.weights.to_unsafe, depth, 0.0_f32, result.to_unsafe, co)
      {% else %}
        raise NotImplementedError.new("preview decoder requires macOS Accelerate")
      {% end %}
      dst = output.to_unsafe
      res = result.to_unsafe
      positions.each_with_index do |p, row|
        y, x = p.divmod(size)
        (r * r).times do |s|
          sy, sx = s.divmod(r)
          target = ((y * r + sy) * (size * r) + x * r + sx) * channels
          channels.times do |c|
            o = s * channels + c
            v = res[row * co + o] + layer.bias[o]
            v = 0.1_f32 * v if index < 3 && v < 0
            dst[target + c] = v
          end
        end
      end
    end

    def write_pixels(output : Array(Float32), pixels : Bytes, positions : Array(Int32)) : Nil
      # Final convolution operates on 128x128 positions and shuffles by four.
      positions.each do |p|
        y, x = p.divmod(128)
        4.times do |dy|
          4.times do |dx|
            offset = (((y * 4 + dy) * 512) + x * 4 + dx) * 4
            4.times do |c|
              v = output[offset + c]
              pixels[offset + c] = if @ideogram && c == 3
                                     255_u8
                                   else
                                     ((v + 1.0_f32) * 127.5_f32).clamp(0.0_f32, 255.0_f32).round.to_u8
                                   end
            end
          end
        end
      end
    end

    class Session
      getter last_counts : Array(Int32)
      @source : Array(Float32)
      @normalized : Array(Float32)
      @activations : Array(Array(Float32))
      @pixels : Bytes
      @channels : Int32

      def initialize(@decoder : LatentPreviewDecoder, source : Array(Float32))
        @channels = @decoder.channels
        validate(source)
        @source = source.dup
        @normalized = Array(Float32).new(source.size, 0.0_f32)
        @activations = [
          Array(Float32).new(32 * 32 * @decoder.width(0), 0.0_f32),
          Array(Float32).new(64 * 64 * @decoder.width(1), 0.0_f32),
          Array(Float32).new(128 * 128 * @decoder.width(2), 0.0_f32),
          Array(Float32).new(512 * 512 * 4, 0.0_f32),
        ]
        @pixels = Bytes.new(512 * 512 * 4)
        @last_counts = [] of Int32
        positions = (0...1024).to_a
        @decoder.normalize(source, @normalized, positions)
        propagate(positions)
      end

      # Every returned byte buffer is an independent snapshot.
      def pixels : Bytes
        @pixels.dup
      end

      def update(latents : Array(Float32)) : Bytes
        validate(latents)
        dirty = [] of Int32
        1024.times do |p|
          offset = p * @channels
          @channels.times do |c|
            if latents[offset + c] != @source[offset + c]
              dirty << p
              break
            end
          end
        end
        @decoder.normalize(latents, @normalized, dirty)
        dirty.each do |p|
          offset = p * @channels
          (@source.to_unsafe + offset).copy_from(latents.to_unsafe + offset, @channels)
        end
        propagate(dirty)
        pixels
      end

      private def validate(source : Array(Float32)) : Nil
        raise ArgumentError.new("invalid preview input size") unless source.size == 1024 * @channels
        raise ArgumentError.new("non-finite preview input") unless source.all?(&.finite?)
      end

      private def propagate(dirty : Array(Int32)) : Nil
        @last_counts = [] of Int32
        size = 32
        input = @normalized
        4.times do |index|
          positions = @decoder.affected(index, size, dirty)
          @last_counts << positions.size
          @decoder.run_layer(index, size, input, @activations[index], positions)
          if index == 3
            @decoder.write_pixels(@activations[index], @pixels, positions)
          else
            r = index == 0 ? 1 : 2
            expanded = [] of Int32
            positions.each do |p|
              y, x = p.divmod(size)
              r.times do |dy|
                r.times { |dx| expanded << (y * r + dy) * (size * r) + x * r + dx }
              end
            end
            dirty = expanded
            size *= r
            input = @activations[index]
          end
        end
      end
    end

    def width(index : Int32) : Int32
      @layers[index].output // (@layers[index].shuffle ** 2)
    end
  end
end
