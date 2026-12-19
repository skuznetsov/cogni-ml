require "json"

module ML::QwenImage21::Studio
  # Experimental scalar lighting head. Tokens remain packed in HWC order.
  class SceneLightResponse
    SIDE   = 32
    TOKENS = SIDE * SIDE

    @mean : Array(Float32)
    @std : Array(Float32)
    @stem : Array(Float32)
    @stem_bias : Array(Float32)
    @convs : Array(Array(Float32))
    @conv_bias : Array(Array(Float32))
    @light_weight : Array(Float32)
    @light_bias : Float32
    @basis_weight : Array(Float32)
    @basis_bias : Array(Float32)

    class Scene
      getter light : Float32

      def initialize(original : Array(Float32), @light : Float32, basis : Array(Float32), @channels : Int32)
        @original = original.dup
        @basis = basis.dup
      end

      def original : Array(Float32)
        @original.dup
      end

      def render(target : Float32) : Array(Float32)
        render_subset(target, nil)
      end

      # Gather cached responses in caller order, with no spatial reanalysis.
      # This is exact for the same source scene. A changed source needs analyze.
      # A global light change generally requires every token for a full decode.
      def render_tokens(target : Float32, tokens : Array(Int32)) : Array(Float32)
        raise ArgumentError.new("invalid token") unless tokens.all? { |p| 0 <= p < TOKENS }
        render_subset(target, tokens)
      end

      private def render_subset(target : Float32, tokens : Array(Int32)?) : Array(Float32)
        raise ArgumentError.new("invalid light target") unless target.finite? && (-1_f32..1_f32).includes?(target)
        return original if tokens.nil? && target == @light
        d1 = target - @light
        d2 = target * target - @light * @light
        d3 = target * target * target - @light * @light * @light
        count = tokens ? tokens.size : TOKENS
        result = Array(Float32).new(count * @channels)
        count.times do |i|
          p = tokens ? tokens[i] : i
          src = p * @channels
          offset = 3 * src
          @channels.times do |c|
            v = @original[src + c]
            unless target == @light
              v += d1 * @basis[offset + c]
              v += d2 * @basis[offset + @channels + c]
              v += d3 * @basis[offset + 2 * @channels + c]
            end
            result << v
          end
        end
        raise ArgumentError.new("non-finite rendered scene") unless result.all?(&.finite?)
        result
      end

      def reverse : Array(Float32)
        render(-@light)
      end
    end

    private def initialize(@channels : Int32, @width : Int32, weights : Array(Float32))
      cursor = 0
      take = ->(n : Int32) do
        part = weights[cursor, n]
        cursor += n
        part
      end
      @mean = take.call(@channels)
      @std = take.call(@channels)
      raise ArgumentError.new("invalid standard deviation") unless @std.all? { |v| v > 0 }
      @stem = take.call(@width * @channels)
      @stem_bias = take.call(@width)
      @convs = [] of Array(Float32)
      @conv_bias = [] of Array(Float32)
      4.times do |i|
        @convs << take.call(@width * 9 * @width)
        @conv_bias << take.call(@width)
      end
      @light_weight = take.call(@width)
      @light_bias = take.call(1)[0]
      @basis_weight = take.call(3 * @channels * @width)
      @basis_bias = take.call(3 * @channels)
    end

    def self.load(directory : String, codec : String) : self
      channels = case codec
                 when "qwen"     then 64
                 when "ideogram" then 128
                 else                 raise ArgumentError.new("invalid codec")
                 end
      config = JSON.parse(File.read(File.join(directory, "model.json"))).as_h
      unless config.keys.sort == ["codec", "version", "width"] && config["version"].as_i == 1 && config["codec"].as_s == codec
        raise ArgumentError.new("invalid model configuration")
      end
      width = config["width"].as_i
      raise ArgumentError.new("invalid width") unless (1..128).includes?(width)
      count = 2 * channels + width * channels + width + 4 * (width * 9 * width + width) +
              width + 1 + 3 * channels * width + 3 * channels
      path = File.join(directory, "weights.f32")
      raise ArgumentError.new("invalid weight size") unless File.size(path) == count * 4
      bytes = File.read(path).to_slice
      raise ArgumentError.new("invalid weight size") unless bytes.size == count * 4
      weights = Array.new(count) { |i| IO::ByteFormat::LittleEndian.decode(Float32, bytes[i * 4, 4]) }
      raise ArgumentError.new("non-finite weights") unless weights.all?(&.finite?)
      new(channels, width, weights)
    rescue JSON::ParseException | TypeCastError | KeyError
      raise ArgumentError.new("invalid model configuration")
    end

    def analyze(source : Array(Float32)) : Scene
      unless source.size == TOKENS * @channels && source.all?(&.finite?)
        raise ArgumentError.new("invalid source")
      end
      original = source.dup
      x = Array.new(TOKENS * @width, 0_f32)
      TOKENS.times do |p|
        @width.times do |o|
          sum = @stem_bias[o]
          @channels.times do |c|
            sum += ((original[p * @channels + c] - @mean[c]) / @std[c]) * @stem[o * @channels + c]
          end
          x[p * @width + o] = silu(sum)
        end
      end
      [1, 2, 4, 1].each_with_index do |dilation, layer|
        y = Array.new(x.size, 0_f32)
        w = @convs[layer].to_unsafe
        xp = x.to_unsafe
        yp = y.to_unsafe
        SIDE.times do |row|
          SIDE.times do |col|
            p = row * SIDE + col
            @width.times do |o|
              sum = @conv_bias[layer][o]
              3.times do |ky|
                iy = row + (ky - 1) * dilation
                next unless (0...SIDE).includes?(iy)
                3.times do |kx|
                  ix = col + (kx - 1) * dilation
                  next unless (0...SIDE).includes?(ix)
                  wi = ((o * 3 + ky) * 3 + kx) * @width
                  xi = (iy * SIDE + ix) * @width
                  @width.times { |c| sum += w[wi + c] * xp[xi + c] }
                end
              end
              yp[p * @width + o] = xp[p * @width + o] + silu(sum)
            end
          end
        end
        x = y
      end
      light_sum = 0_f32
      basis = Array.new(TOKENS * 3 * @channels, 0_f32)
      TOKENS.times do |p|
        value = @light_bias
        @width.times { |c| value += x[p * @width + c] * @light_weight[c] }
        light_sum += value
        (3 * @channels).times do |o|
          sum = @basis_bias[o]
          @width.times { |c| sum += x[p * @width + c] * @basis_weight[o * @width + c] }
          basis[p * 3 * @channels + o] = sum
        end
      end
      raise ArgumentError.new("non-finite model output") unless light_sum.finite? && basis.all?(&.finite?)
      light = Math.tanh(light_sum / TOKENS).to_f32
      Scene.new(original, light, basis, @channels)
    end

    private def silu(x : Float32) : Float32
      if x >= 0
        x / (1_f32 + Math.exp(-x))
      else
        e = Math.exp(x)
        x * e / (1_f32 + e)
      end
    end
  end
end
