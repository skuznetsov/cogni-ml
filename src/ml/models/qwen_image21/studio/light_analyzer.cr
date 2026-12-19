require "json"

module ML::QwenImage21::Studio
  # One disk light, estimated from one packed 32x32 latent. Angles are in degrees.
  # RGB is linear with unit mean. EV is relative to the training exposure.
  module LightAnalyzer
    extend self

    def channels(codec : String) : Int32
      case codec
      when "qwen"     then 64
      when "ideogram" then 128
      else                 raise ArgumentError.new("unknown codec: #{codec}")
      end
    end

    def read_f32(path : String, count : Int32) : Array(Float32)
      raise ArgumentError.new("wrong byte length: #{path}") unless File.size(path) == count.to_i64 * 4
      File.open(path) do |io|
        Array(Float32).new(count) do
          value = io.read_bytes(Float32, IO::ByteFormat::LittleEndian)
          raise ArgumentError.new("nonfinite value: #{path}") unless value.finite?
          value
        end
      end
    end

    # HWC input. Blocks are ordered by row then column, with channels innermost.
    def descriptor(latent : Array(Float32), codec : String) : Array(Float64)
      c = channels(codec)
      raise ArgumentError.new("wrong latent length") unless latent.size == 1024 * c
      raise ArgumentError.new("nonfinite latent") unless latent.all?(&.finite?)
      means = Array(Float64).new(36 * c, 0.0)
      squares = Array(Float64).new(17 * c, 0.0)
      32.times do |y|
        32.times do |x|
          block = (y // 8) * 4 + x // 8
          c.times do |k|
            v = latent[(y * 32 + x) * c + k].to_f64
            means[block * c + k] += v
            means[32 * c + k] += v
            if x < 31
              means[34 * c + k] += (v - latent[(y * 32 + x + 1) * c + k].to_f64).abs
            end
            if y < 31
              means[35 * c + k] += (v - latent[((y + 1) * 32 + x) * c + k].to_f64).abs
            end
          end
        end
      end
      16.times do |block|
        c.times { |k| means[block * c + k] /= 64 }
      end
      c.times do |k|
        means[32 * c + k] /= 1024
        means[34 * c + k] /= 32 * 31
        means[35 * c + k] /= 31 * 32
      end
      # Center before squaring to retain precision for nearly constant channels.
      32.times do |y|
        32.times do |x|
          block = (y // 8) * 4 + x // 8
          c.times do |k|
            v = latent[(y * 32 + x) * c + k].to_f64
            i = block * c + k
            squares[i] += (v - means[i]) ** 2
            squares[16 * c + k] += (v - means[32 * c + k]) ** 2
          end
        end
      end
      16.times do |block|
        c.times do |k|
          i = block * c + k
          means[16 * c + i] = Math.sqrt(squares[i] / 64)
        end
      end
      c.times { |k| means[33 * c + k] = Math.sqrt(squares[16 * c + k] / 1024) }
      means
    end

    class Model
      getter codec : String
      @weights : Array(Float32)
      @features : Int32

      def initialize(dir : String, requested_codec : String)
        @codec = requested_codec
        @features = 36 * LightAnalyzer.channels(@codec)
        config = JSON.parse(File.read(File.join(dir, "model.json"))).as_h
        expected = {
          "version"  => JSON::Any.new(1_i64),
          "codec"    => JSON::Any.new(@codec),
          "hidden"   => JSON::Any.new(64_i64),
          "features" => JSON::Any.new(@features.to_i64),
          "outputs"  => JSON::Any.new(6_i64),
        }
        raise ArgumentError.new("invalid model metadata") unless config == expected
        size = 2 * @features + @features * 64 + 64 + 64 * 6 + 6 + 6 + 6
        @weights = LightAnalyzer.read_f32(File.join(dir, "weights.f32"), size)
        @features.times do |i|
          raise ArgumentError.new("nonpositive input inverse std") if @weights[@features + i] <= 0
        end
        6.times do |i|
          raise ArgumentError.new("nonpositive output std") if @weights[size - 6 + i] <= 0
        end
      end

      def predict(latent : Array(Float32)) : Array(Float64)
        x = LightAnalyzer.descriptor(latent, @codec)
        d = @features
        hidden = Array(Float64).new(64) { |j| @weights[2 * d + d * 64 + j].to_f64 }
        d.times do |i|
          normalized = (x[i] - @weights[i].to_f64) * @weights[d + i].to_f64
          64.times do |j|
            hidden[j] += normalized * @weights[2 * d + i * 64 + j].to_f64
          end
        end
        hidden.map! { |v| Math.max(0.0, v) }
        w2 = 2 * d + d * 64 + 64
        b2 = w2 + 64 * 6
        output = Array(Float64).new(6) do |j|
          v = @weights[b2 + j].to_f64
          64.times { |i| v += hidden[i] * @weights[w2 + i * 6 + j].to_f64 }
          v * @weights[b2 + 6 + 6 + j].to_f64 + @weights[b2 + 6 + j].to_f64
        end
        raise ArgumentError.new("nonfinite prediction") unless output.all?(&.finite?)
        output
      end
    end

    def result(file : String, raw : Array(Float64))
      raise ArgumentError.new("invalid prediction") unless raw.size == 6 && raw.all?(&.finite?)
      # Scale before exponentiation to keep RGB normalization stable.
      shift = Math.max(0.0, Math.max(raw[2], raw[3]))
      r = 2.0 ** (raw[2] - shift)
      g = 2.0 ** -shift
      b = 2.0 ** (raw[3] - shift)
      scale = 3.0 / (r + g + b)
      diameter = 2.0 ** raw[5]
      raise ArgumentError.new("invalid decoded prediction") unless diameter.finite? && diameter > 0 && scale.finite?
      {file: File.basename(file), raw: raw, az: raw[0], el: raw[1],
       rgb: [r * scale, g * scale, b * scale], ev: raw[4], diameter: diameter}
    end
  end
end
