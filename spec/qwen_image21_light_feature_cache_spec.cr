require "spec"
require "../src/ml/models/qwen_image21/studio/light_feature_cache"
require "../src/ml/metal/process_lease"

describe ML::QwenImage21::Studio::LightFeatureResidual do
  it "validates both predictor versions and their channel counts" do
    dir = File.join(Dir.tempdir, "light-metadata-#{Process.pid}-#{Random.rand(1_000_000_000)}")
    Dir.mkdir(dir)
    begin
      path = File.join(dir, "meta.json")
      residual = ML::QwenImage21::Studio::LightFeatureResidual
      [{"qwen", 144}, {"ideogram", 128}].each do |codec, channels|
        File.write(path, %({"version":1,"codec":"#{codec}","channels":#{channels},"hidden":1,"activation":"relu"}))
        residual.model_shape(dir, channels).should eq({1, 0})
        hidden = 2 * channels + 3
        meta = %({"version":2,"codec":"#{codec}","channels":#{channels},"hidden":#{hidden},"activation":"relu","spatial":"depthwise3x3_clamp","context_channels":3})
        File.write(path, meta)
        residual.model_shape(dir, channels).should eq({hidden, 3})
        File.write(path, meta.sub(%("context_channels":3), %("context_channels":2)))
        expect_raises(ArgumentError) { residual.model_shape(dir, channels) }
        File.write(path, meta.sub("depthwise3x3_clamp", "depthwise3x3_wrap"))
        expect_raises(ArgumentError) { residual.model_shape(dir, channels) }
        File.write(path, meta.sub(%("version":2), %("version":3)))
        expect_raises(ArgumentError) { residual.model_shape(dir, channels) }
        File.write(path, meta.sub(%(,"context_channels":3), ""))
        expect_raises(ArgumentError) { residual.model_shape(dir, channels) }
      end
    ensure
      File.delete?(File.join(dir, "meta.json"))
      Dir.delete(dir)
    end
  end

  it "activates spatial context with clamped borders and stripe halos before ReLU" do
    residual = ML::QwenImage21::Studio::LightFeatureResidual
    # Two pointwise channels and one contextual channel on a 3 by 3 image.
    pre = Array.new(27, 0_f32)
    9.times do |p|
      pre[p * 3] = -1_f32
      pre[p * 3 + 1] = 2_f32
      pre[p * 3 + 2] = (p - 4).to_f32
    end
    kernel = Array.new(9, 0_f32)
    kernel[0] = 2_f32  # upper left
    kernel[5] = -1_f32 # right
    run = ->(stripe : Int32) do
      result = Array.new(27, 0_f32)
      (0...3).step(stripe) do |start|
        count = Math.min(stripe, 3 - start)
        halo = Array(Float32).new
        (-1..count).each do |dy|
          y = residual.clamp_row(start + dy, 3)
          halo.concat(pre[y * 9, 9])
        end
        output = Array.new(count * 9, 0_f32)
        residual.spatial_activate(halo, output, kernel, 3, 3, 2, 1)
        count.times { |y| result[(start + y) * 9, 9] = output[y * 9, 9] }
      end
      result
    end
    expect_raises(ArgumentError) { residual.spatial_activate(pre, pre, kernel, 3, 3, 2, 1) }
    expect_raises(ArgumentError) { residual.spatial_activate(pre, Array.new(9, 0_f32), kernel[0, 8], 3, 3, 2, 1) }
    actual = run.call(1)
    actual.should eq(run.call(2))
    actual.should eq(run.call(3))
    9.times do |p|
      y, x = p // 3, p % 3
      upper_left = (Math.max(y - 1, 0) * 3 + Math.max(x - 1, 0) - 4).to_f32
      right = (y * 3 + Math.min(x + 1, 2) - 4).to_f32
      actual[p * 3].should eq(0_f32)
      actual[p * 3 + 1].should eq(2_f32)
      actual[p * 3 + 2].should eq(Math.max(0_f32, pre[p * 3 + 2] + 2_f32 * upper_left - right))
    end
    zero = Array.new(9, 0_f32)
    halo = [pre[0, 9], pre[0, 9], pre[9, 9]].flatten
    output = Array.new(9, 0_f32)
    residual.spatial_activate(halo, output, zero, 3, 3, 2, 1)
    output.should eq(pre[0, 9].map { |v| Math.max(0_f32, v) })
  end

  it "validates multiscale metadata and rejects incompatible dilation order" do
    dir = File.join(Dir.tempdir, "light-multiscale-#{Process.pid}-#{Random.rand(1_000_000_000)}")
    Dir.mkdir(dir)
    path = File.join(dir, "meta.json")
    begin
      residual = ML::QwenImage21::Studio::LightFeatureResidual
      meta = %({"version":3,"codec":"qwen","channels":144,"hidden":384,"activation":"relu","spatial":"depthwise3x3_multiscale_clamp","context_channels":96,"dilations":[1,4]})
      File.write(path, meta)
      residual.model_shape(dir, 144).should eq({384, 96})
      [meta.sub("[1,4]", "[4,1]"), meta.sub("[1,4]", "[1]"),
       meta.sub("multiscale_clamp", "clamp"), meta.sub(%("context_channels":96), %("context_channels":95)),
       meta.sub(%(,"dilations":[1,4]), "")].each do |invalid|
        File.write(path, invalid)
        expect_raises(ArgumentError) { residual.model_shape(dir, 144) }
      end
    ensure
      File.delete?(path)
      Dir.delete(dir)
    end
  end

  it "uses both multiscale kernels with one center and true clamped stripe halos" do
    residual = ML::QwenImage21::Studio::LightFeatureResidual
    width = 5
    height = 6
    pre = Array(Float32).new
    (width * height).times { |p| pre.concat([-2_f32, (p + 1).to_f32]) }
    kernel = Array.new(18, 0_f32)
    kernel[0] = 2_f32
    kernel[9 + 5] = -0.5_f32
    run = ->(stripe : Int32) do
      result = Array.new(width * height * 2, 0_f32)
      (0...height).step(stripe) do |start|
        count = Math.min(stripe, height - start)
        halo = Array(Float32).new
        (-4...count + 4).each do |dy|
          y = residual.clamp_row(start + dy, height)
          halo.concat(pre[y * width * 2, width * 2])
        end
        output = Array.new(count * width * 2, 0_f32)
        residual.spatial_activate(halo, output, kernel, width, 2, 1, 1, multiscale: true)
        result[start * width * 2, count * width * 2] = output
      end
      result
    end
    actual = run.call(1)
    actual.should eq(run.call(3))
    actual.should eq(run.call(height))
    height.times do |y|
      width.times do |x|
        ul = (Math.max(y - 1, 0) * width + Math.max(x - 1, 0) + 1).to_f32
        right = (y * width + Math.min(x + 4, width - 1) + 1).to_f32
        center = (y * width + x + 1).to_f32
        actual[(y * width + x) * 2].should eq(0_f32)
        actual[(y * width + x) * 2 + 1].should eq(Math.max(0_f32, center + 2_f32 * ul - 0.5_f32 * right))
      end
    end
    expect_raises(ArgumentError) { residual.spatial_activate(pre, pre, kernel, width, 2, 1, 1, multiscale: true) }
    # Keep the stripe shape valid while checking both rejected center taps.
    padded = Array.new(9 * width * 2, 0_f32)
    residual.spatial_activate(padded, Array.new(10, 0_f32), kernel, width, 2, 1, 1, multiscale: true)
    kernel[4] = 1_f32
    expect_raises(ArgumentError) { residual.spatial_activate(padded, Array.new(10, 0_f32), kernel, width, 2, 1, 1, multiscale: true) }
    kernel[4] = 0_f32
    kernel[13] = 1_f32
    expect_raises(ArgumentError) { residual.spatial_activate(padded, Array.new(10, 0_f32), kernel, width, 2, 1, 1, multiscale: true) }
  end

  it "keeps spatial weights independent across contextual channels" do
    residual = ML::QwenImage21::Studio::LightFeatureResidual
    # One output pixel with a clamped halo, two contextual channels.
    pre = Array.new(9 * 2, 0_f32)
    9.times { |i| pre[i * 2] = 2_f32; pre[i * 2 + 1] = 3_f32 }
    kernel = Array.new(36, 0_f32)
    kernel[0] = 4_f32
    kernel[18 + 1] = -0.5_f32
    output = Array.new(2, 0_f32)
    residual.spatial_activate(pre, output, kernel, 1, 2, 0, 2, multiscale: true)
    output.should eq([10_f32, 1.5_f32])
  end
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  describe ML::QwenImage21::Studio::LightFeatureCache do
    it "applies the two signed ReLU residuals only between anchors" do
      dir = File.join(Dir.tempdir, "light-residual-#{Process.pid}-#{Random.rand(1_000_000_000)}")
      lease = ML::Metal::ProcessLease.acquire
      Dir.mkdir(dir)
      begin
        channels = 144
        anchors = [0_f32, 2_f32, -2_f32].map do |value|
          tensor = ML::Tensor.new(1, 512, 512, channels, device: ML::Tensor::Device::GPU)
          buffer = tensor.buffer.not_nil!
          ML::Metal::Dispatch.execute_blit { |blit| blit.fill_buffer(buffer, 0_u8, 0, tensor.numel * 4) }
          buffer.write([value])
          tensor
        end
        File.write(File.join(dir, "meta.json"), %({"version":1,"codec":"qwen","channels":144,"hidden":1,"activation":"relu"}))
        write = ->(name : String, values : Array(Float32)) do
          File.open(File.join(dir, name), "wb") do |f|
            f.write(Bytes.new(values.to_unsafe.as(UInt8*), values.size * 4))
          end
        end
        w1 = Array.new(3 * channels, 0_f32)
        w1[channels] = 1_f32
        w2 = Array.new(2 * channels, 0_f32)
        w2[0] = 2_f32
        w2[channels] = -2_f32
        write.call("w1.f32", w1)
        write.call("b1.f32", [-1_f32])
        write.call("w2.f32", w2)
        write.call("b2.f32", Array.new(2 * channels, 0_f32))
        weights = Array.new(4 * channels * 9, 0_f32)
        weights[4] = 0.25_f32
        params = {weights, [0_f32, 0_f32, 0_f32, 1_f32]}
        plain = ML::QwenImage21::Studio::LightFeatureCache.new(anchors, channels, params)
        cache = ML::QwenImage21::Studio::LightFeatureCache.new(anchors, channels, params, dir)
        first = cache.preview(0.25_f32)
        first[0].should eq(219_u8)
        cache.preview(0.75_f32)[0].should eq(120_u8)
        [0_f32, 0.5_f32, 1_f32].each { |t| cache.preview(t).should eq(plain.preview(t)) }
        cache.preview(0.25_f32).should eq(first)
        identical = ML::QwenImage21::Studio::LightFeatureCache.new(
          [anchors[1], anchors[1], anchors[1]], channels, params, dir)
        identical.preview(0_f32).should eq(identical.preview(0.5_f32))
        identical.preview(0.5_f32).should eq(identical.preview(1_f32))
        replay = identical.preview(0.75_f32)
        identical.preview(0.25_f32)
        identical.preview(0.75_f32).should eq(replay)
        write.call("w2.f32", [0_f32])
        expect_raises(ArgumentError) { ML::QwenImage21::Studio::LightFeatureCache.new(anchors, channels, params, dir) }
      ensure
        lease.close
        File.delete?(File.join(dir, "meta.json"))
        File.delete?(File.join(dir, "w1.f32"))
        File.delete?(File.join(dir, "b1.f32"))
        File.delete?(File.join(dir, "w2.f32"))
        File.delete?(File.join(dir, "b2.f32"))
        Dir.delete(dir)
      end
    end

    it "projects a feature impulse with zero padding and keeps the anchors immutable" do
      lease = ML::Metal::ProcessLease.acquire
      begin
        channels = 128
        anchors = [0_f32, 2_f32, -2_f32].map do |value|
          tensor = ML::Tensor.new(1, 512, 512, channels, device: ML::Tensor::Device::GPU)
          buffer = tensor.buffer.not_nil!
          ML::Metal::Dispatch.execute_blit { |blit| blit.fill_buffer(buffer, 0_u8, 0, tensor.numel * 4) }
          buffer.write([value])
          tensor
        end
        weights = Array.new(3 * channels * 9, 0_f32)
        weights[4] = 1_f32
        weights[channels * 9 + 3] = 1_f32
        bias = [0_f32, 0_f32, -1_f32]
        cache = ML::QwenImage21::Studio::LightFeatureCache.new(anchors, channels, {weights, bias})
        expect_raises(ArgumentError) { cache.preview(Float32::NAN) }
        expect_raises(ArgumentError) { cache.preview(1.01_f32) }
        expect_raises(ArgumentError) { ML::QwenImage21::Studio::LightFeatureCache.new(anchors, 144, {weights, bias}) }
        # First interval at t=.25 maps 0 -> 2 to x=1 before SiLU.
        a = cache.preview(0.25_f32)
        a[0, 4].should eq(Bytes[221, 128, 0, 255])
        a[4, 4].should eq(Bytes[128, 221, 0, 255])
        a[-4, 4].should eq(Bytes[128, 128, 0, 255])
        cache.preview(0.75_f32)[0, 4].should eq(Bytes[128, 128, 0, 255])
        cache.preview(1_f32)[0].should be < 128
        cache.preview(0.25_f32).should eq(a)
      ensure
        lease.close
      end
    end
  end
{% end %}
