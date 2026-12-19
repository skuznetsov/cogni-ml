require "spec"
require "../src/ml/models/qwen_image21/studio/light_feature_cache"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  describe ML::QwenImage21::Studio::LightFeatureCache do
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
