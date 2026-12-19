module ML::QwenImage21::Studio
  # Fixed NHWC scene projection. Weights are exported by the offline MLX trainer.
  class SceneAdapter
    @w1 : Array(Float32)
    @b1 : Array(Float32)
    @w3 : Array(Float32)
    @b3 : Array(Float32)
    @wo : Array(Float32)
    @bo : Array(Float32)
    @baseline : Array(Float32)

    HIDDEN        = 64
    FEATURE_COUNT = 96 * 96 * 6

    def self.load(directory : String, codec : String) : self
      id = case codec
           when "qwen"     then 0_u32
           when "ideogram" then 1_u32
           else                 raise ArgumentError.new("Unknown scene codec")
           end
      channels = id == 0 ? 64 : 128
      counts = [HIDDEN * 384, HIDDEN, HIDDEN * 3 * 3 * HIDDEN, HIDDEN,
                channels * HIDDEN, channels, 12 * 12 * channels]
      path = File.join(directory, "scene_adapter_#{codec}.bin")
      raise ArgumentError.new("Invalid scene weight size") unless File.size(path) == 12 + counts.sum * 4
      File.open(path, "rb") do |io|
        magic = Bytes.new(8)
        io.read_fully(magic)
        raise ArgumentError.new("Invalid scene weight header") unless String.new(magic) == "SCNADP01"
        raise ArgumentError.new("Invalid scene codec") unless io.read_bytes(UInt32, IO::ByteFormat::LittleEndian) == id
        arrays = counts.map do |count|
          Array(Float32).new(count) do
            value = io.read_bytes(Float32, IO::ByteFormat::LittleEndian)
            raise ArgumentError.new("Nonfinite scene weight") unless value.finite?
            value
          end
        end
        new(channels, arrays)
      end
    end

    private def initialize(@channels : Int32, arrays : Array(Array(Float32)))
      @w1 = arrays[0]
      @b1 = arrays[1]
      @w3 = arrays[2]
      @b3 = arrays[3]
      @wo = arrays[4]
      @bo = arrays[5]
      @baseline = arrays[6]
    end

    # Offline geometry controls use the training-set median without the network.
    def baseline_copy : Array(Float32)
      @baseline.dup
    end

    private def silu(x : Float32) : Float32
      x / (1_f32 + Math.exp(-x))
    end

    def predict(features : Array(Float32)) : Array(Float32)
      raise ArgumentError.new("Invalid scene features") unless features.size == FEATURE_COUNT && features.all?(&.finite?)
      h = Array(Float32).new(12 * 12 * HIDDEN, 0_f32)
      12.times do |y|
        12.times do |x|
          pos = (y * 12 + x) * HIDDEN
          HIDDEN.times do |out_idx|
            sum = @b1[out_idx]
            8.times do |dy|
              8.times do |dx|
                src = (((y * 8 + dy) * 96 + x * 8 + dx) * 6)
                weight = out_idx * 384 + (dy * 8 + dx) * 6
                6.times { |c| sum += features[src + c] * @w1[weight + c] }
              end
            end
            h[pos + out_idx] = silu(sum)
          end
        end
      end
      activated = h.map { |v| silu(v) }
      result = Array(Float32).new(12 * 12 * @channels, 0_f32)
      12.times do |y|
        12.times do |x|
          pos = (y * 12 + x) * HIDDEN
          hidden = Array(Float32).new(HIDDEN) do |out_idx|
            sum = @b3[out_idx]
            3.times do |dy|
              sy = y + dy - 1
              next unless 0 <= sy < 12
              3.times do |dx|
                sx = x + dx - 1
                next unless 0 <= sx < 12
                src = (sy * 12 + sx) * HIDDEN
                weight = ((out_idx * 3 + dy) * 3 + dx) * HIDDEN
                HIDDEN.times { |c| sum += activated[src + c] * @w3[weight + c] }
              end
            end
            silu(h[pos + out_idx] + sum)
          end
          @channels.times do |out_idx|
            sum = @bo[out_idx]
            HIDDEN.times { |c| sum += hidden[c] * @wo[out_idx * HIDDEN + c] }
            i = (y * 12 + x) * @channels + out_idx
            result[i] = sum + @baseline[i]
          end
        end
      end
      raise ArgumentError.new("Nonfinite scene prediction") unless result.all?(&.finite?)
      result
    end
  end
end
