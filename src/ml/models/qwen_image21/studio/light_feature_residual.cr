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
      hidden, context, multiscale = self.class.model_layout(dir, channels)
      unless anchors.size == 3 && anchors.all? { |a| a.on_gpu? && a.dtype.f32? && a.buffer && a.shape == ML::Shape.new(1, 512, 512, channels) }
        raise ArgumentError.new("invalid lighting residual anchors")
      end
      w1 = load_weights(dir, "w1.f32", 3 * channels * hidden)
      b1 = load_weights(dir, "b1.f32", hidden)
      w2 = load_weights(dir, "w2.f32", hidden * 2 * channels)
      b2 = load_weights(dir, "b2.f32", 2 * channels)
      spatial = context > 0 ? load_weights(dir, "spatial.f32", (multiscale ? 18 : 9) * context) : nil
      if spatial && context.times.any? { |c| spatial[4 * context + c] != 0_f32 ||
         (multiscale && spatial[13 * context + c] != 0_f32) }
        raise ArgumentError.new("invalid lighting residual spatial center")
      end
      @deltas = ML::MetalBuffer.new(512_i64 * 512 * 2 * channels * 4)
      # Shared buffers are read only after the anchor decoder has completed.
      sources = anchors.map { |a| a.buffer.not_nil!.contents.as(Float32*) }
      dst = @deltas.contents.as(Float32*)
      # Wider multiscale stripes amortize the eight halo rows per SGEMM.
      rows = multiscale ? 16384 : (spatial ? 4096 : 1024)
      halo = multiscale ? 4 : 1
      input_rows = spatial ? rows + 2 * halo * 512 : rows
      input = Array(Float32).new(input_rows * 3 * channels, 0_f32)
      mid = Array(Float32).new(input_rows * hidden, 0_f32)
      activated = spatial ? Array(Float32).new(rows * hidden, 0_f32) : mid
      output = Array(Float32).new(rows * 2 * channels, 0_f32)
      (512 * 512 // rows).times do |chunk|
        input_rows.times do |r|
          pixel = if spatial
                    y = self.class.clamp_row(chunk * (rows // 512) + r // 512 - halo, 512)
                    y * 512 + r % 512
                  else
                    chunk * rows + r
                  end
          3.times do |a|
            (input.to_unsafe + (r * 3 + a) * channels).copy_from(sources[a] + pixel * channels, channels)
          end
        end
        {% if flag?(:darwin) %}
          LibLightResidualAccelerate.cblas_sgemm(101, 111, 111, input_rows, hidden, 3 * channels, 1_f32,
            input.to_unsafe, 3 * channels, w1.to_unsafe, hidden, 0_f32, mid.to_unsafe, hidden)
          mid.size.times do |i|
            value = mid[i] + b1[i % hidden]
            raise ArgumentError.new("nonfinite lighting residual") unless value.finite?
            mid[i] = spatial ? value : Math.max(0_f32, value)
          end
          if spatial
            self.class.spatial_activate(mid, activated, spatial, 512, hidden, 2 * channels, context, multiscale)
          end
          LibLightResidualAccelerate.cblas_sgemm(101, 111, 111, rows, 2 * channels, hidden, 1_f32,
            activated.to_unsafe, hidden, w2.to_unsafe, 2 * channels, 0_f32, output.to_unsafe, 2 * channels)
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
      model_shape(dir, channels)[0]
    end

    def self.model_shape(dir : String, channels : Int32) : {Int32, Int32}
      hidden, context, _ = model_layout(dir, channels)
      {hidden, context}
    end

    def self.model_layout(dir : String, channels : Int32) : {Int32, Int32, Bool}
      meta = JSON.parse(File.read(File.join(dir, "meta.json")))
      codec = meta["codec"].as_s
      hidden = meta["hidden"].as_i
      version = meta["version"].as_i
      unless {1, 2, 3}.includes?(version) && meta["activation"].as_s == "relu" &&
             meta["channels"].as_i == channels &&
             ((codec == "qwen" && channels == 144) || (codec == "ideogram" && channels == 128)) &&
             (1..1024).includes?(hidden)
        raise ArgumentError.new("invalid lighting residual metadata")
      end
      context = 0
      if version >= 2
        context = meta["context_channels"].as_i
        spatial = version == 3 ? "depthwise3x3_multiscale_clamp" : "depthwise3x3_clamp"
        unless meta["spatial"].as_s == spatial &&
               context >= 1 && context == hidden - 2 * channels
          raise ArgumentError.new("invalid lighting residual metadata")
        end
        if version == 3 && meta["dilations"].as_a.map(&.as_i) != [1, 4]
          raise ArgumentError.new("invalid lighting residual metadata")
        end
      end
      {hidden, context, version == 3}
    rescue ex : KeyError | TypeCastError | JSON::ParseException | OverflowError
      raise ArgumentError.new("invalid lighting residual metadata")
    end

    def self.clamp_row(y : Int32, height : Int32) : Int32
      Math.max(0, Math.min(y, height - 1))
    end

    # One center per feature. Only the learned suffix mixes across the halo.
    def self.spatial_activate(pre : Array(Float32), output : Array(Float32), spatial : Array(Float32),
                              width : Int32, hidden : Int32, prefix : Int32, context : Int32, multiscale : Bool = false) : Nil
      halo = multiscale ? 4 : 1
      scales = multiscale ? 2 : 1
      unless width > 0 && hidden > 0 && context > 0 && prefix >= 0 && prefix == hidden - context &&
             output.size > 0 && output.size % (width.to_i64 * hidden) == 0 &&
             pre.size == output.size + 2_i64 * halo * width * hidden && spatial.size == 9_i64 * scales * context &&
             !output.same?(pre) && !output.same?(spatial) &&
             context.times.all? { |c| spatial[4 * context + c] == 0_f32 && (!multiscale || spatial[13 * context + c] == 0_f32) }
        raise ArgumentError.new("invalid spatial activation buffers")
      end
      height = output.size // (width * hidden)
      p = pre.to_unsafe
      dst = output.to_unsafe
      kernel = spatial.to_unsafe
      height.times do |y|
        width.times do |x|
          center = p + ((y + halo) * width + x) * hidden
          target = dst + (y * width + x) * hidden
          prefix.times { |c| target[c] = Math.max(0_f32, center[c]) }
          context.times { |c| target[prefix + c] = center[prefix + c] }
          scales.times do |scale|
            dilation = scale == 0 ? 1 : 4
            3.times do |ky|
              3.times do |kx|
                next if ky == 1 && kx == 1
                nx = Math.max(0, Math.min(x + (kx - 1) * dilation, width - 1))
                ny = y + halo + (ky - 1) * dilation
                neighbor = p + (ny * width + nx) * hidden + prefix
                weights = kernel + (scale * 9 + ky * 3 + kx) * context
                context.times { |c| target[prefix + c] += weights[c] * neighbor[c] }
              end
            end
          end
          context.times do |c|
            value = target[prefix + c]
            raise ArgumentError.new("nonfinite lighting residual") unless value.finite?
            target[prefix + c] = Math.max(0_f32, value)
          end
        end
      end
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
