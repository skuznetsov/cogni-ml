require "spec"
require "../src/ml/models/qwen_image21/studio/light_feature_cache"
require "../src/ml/metal/process_lease"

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
