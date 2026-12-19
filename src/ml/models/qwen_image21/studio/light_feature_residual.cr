require "json"
require "../../../core/tensor"

{% if flag?(:darwin) %}
  @[Link(framework: "Accelerate")]
  lib LibLightResidualAccelerate
    fun cblas_sgemm(layout : Int32, trans_a : Int32, trans_b : Int32,
                    m : Int32, n : Int32, k : Int32,
                    alpha : Float32, a : Float32*, lda : Int32,
                    b : Float32*, ldb : Int32, beta : Float32,
                    c : Float32*, ldc : Int32) : Void
  end
{% end %}

module ML::QwenImage21::Studio
  # A frozen MLP evaluated once over the three native pre-SiLU anchors.
  class LightFeatureResidual
    getter deltas : ML::MetalBuffer

    def initialize(dir : String, anchors : Array(ML::Tensor), channels : Int32)
      hidden = self.class.hidden_size(dir, channels)
      unless anchors.size == 3 && anchors.all? { |a| a.on_gpu? && a.dtype.f32? && a.buffer && a.shape == ML::Shape.new(1, 512, 512, channels) }
        raise ArgumentError.new("invalid lighting residual anchors")
      end
      w1 = load_weights(dir, "w1.f32", 3 * channels * hidden)
      b1 = load_weights(dir, "b1.f32", hidden)
      w2 = load_weights(dir, "w2.f32", hidden * 2 * channels)
      b2 = load_weights(dir, "b2.f32", 2 * channels)
      @deltas = ML::MetalBuffer.new(512_i64 * 512 * 2 * channels * 4)
      # Shared buffers are read only after the anchor decoder has completed.
      sources = anchors.map { |a| a.buffer.not_nil!.contents.as(Float32*) }
      dst = @deltas.contents.as(Float32*)
      rows = 1024
      input = Array(Float32).new(rows * 3 * channels, 0_f32)
      mid = Array(Float32).new(rows * hidden, 0_f32)
      output = Array(Float32).new(rows * 2 * channels, 0_f32)
      (512 * 512 // rows).times do |chunk|
        rows.times do |r|
          3.times do |a|
            (input.to_unsafe + (r * 3 + a) * channels).copy_from(sources[a] + (chunk * rows + r) * channels, channels)
          end
        end
        {% if flag?(:darwin) %}
          LibLightResidualAccelerate.cblas_sgemm(101, 111, 111, rows, hidden, 3 * channels, 1_f32,
            input.to_unsafe, 3 * channels, w1.to_unsafe, hidden, 0_f32, mid.to_unsafe, hidden)
          mid.size.times { |i| mid[i] = Math.max(0_f32, mid[i] + b1[i % hidden]) }
          LibLightResidualAccelerate.cblas_sgemm(101, 111, 111, rows, 2 * channels, hidden, 1_f32,
            mid.to_unsafe, hidden, w2.to_unsafe, 2 * channels, 0_f32, output.to_unsafe, 2 * channels)
        {% else %}
          raise NotImplementedError.new("lighting residual requires macOS Accelerate")
        {% end %}
        output.size.times do |i|
          value = output[i] + b2[i % (2 * channels)]
          raise ArgumentError.new("nonfinite lighting residual") unless value.finite?
          dst[chunk * rows * 2 * channels + i] = value
        end
      end
    end

    def self.hidden_size(dir : String, channels : Int32) : Int32
      meta = JSON.parse(File.read(File.join(dir, "meta.json")))
      codec = meta["codec"].as_s
      hidden = meta["hidden"].as_i
      unless meta["version"].as_i == 1 && meta["activation"].as_s == "relu" &&
             meta["channels"].as_i == channels &&
             ((codec == "qwen" && channels == 144) || (codec == "ideogram" && channels == 128)) &&
             (1..1024).includes?(hidden)
        raise ArgumentError.new("invalid lighting residual metadata")
      end
      hidden
    rescue ex : KeyError | TypeCastError | JSON::ParseException | OverflowError
      raise ArgumentError.new("invalid lighting residual metadata")
    end

    private def load_weights(dir : String, name : String, count : Int32) : Array(Float32)
      path = File.join(dir, name)
      raise ArgumentError.new("invalid residual weight size: #{name}") unless File.size(path) == count.to_i64 * 4
      values = Array(Float32).new(count, 0_f32)
      File.open(path, "rb") { |f| f.read_fully(Bytes.new(values.to_unsafe.as(UInt8*), count * 4)) }
      raise ArgumentError.new("nonfinite residual weights: #{name}") unless values.all?(&.finite?)
      values
    end
  end
end
