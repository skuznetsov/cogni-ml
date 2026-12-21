require "spec"
require "../src/ml/models/qwen4/metal/vision"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias VisionEncoder = ML::GGUF::Qwen4::Metal::Vision

  private def same_vision_bits?(left : Array(Float32), right : Array(Float32))
    left.size == right.size &&
      Bytes.new(left.to_unsafe.as(UInt8*), left.size * 4) == Bytes.new(right.to_unsafe.as(UInt8*), right.size * 4)
  end

  describe VisionEncoder do
    it "returns exact prefixes and preserves taps across partial query tiles and panels" do
      model = ENV["QWEN4_VISION_MODEL"]?
      pending!("set QWEN4_VISION_MODEL to an MLX checkpoint") unless model
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device is unavailable") unless ML::Metal::Device.init!
        tower = VisionEncoder.new(model)
        begin
          # 18x18 patches leave four queries in each head's last tile.
          # The final panel and final key threadgroup are both partial.
          side = 288
          rgba = Bytes.new(side * side * 4) { |i| ((i * 31 + i // 277) % 256).to_u8 }
          [-1, 27].each do |block|
            expect_raises(ArgumentError) { tower.encode_until(rgba, side, side, block) }
          end
          full = tower.encode(rgba, side, side, capture: true)
          full.taps.size.should eq(28)
          [0, 5, 22, 26].each do |block|
            prefix = tower.encode_until(rgba, side, side, block)
            {prefix.grid_height, prefix.grid_width}.should eq({18, 18})
            prefix.hidden.size.should eq(324 * 1152)
            prefix.hidden.all?(&.finite?).should be_true
            same_vision_bits?(prefix.hidden, full.taps[block]).should be_true
          end
          tapped = tower.encode(rgba, side, side, tap_layer: 22)
          tapped.taps.keys.should eq([22])
          same_vision_bits?(tapped.taps[22], full.taps[22]).should be_true
          same_vision_bits?(tapped.merged_features, full.merged_features).should be_true
        ensure
          tower.close
        end
      ensure
        lease.close
      end
    end
  end
{% end %}
