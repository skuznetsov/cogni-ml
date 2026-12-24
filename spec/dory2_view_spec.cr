require "spec"
require "../src/ml/models/dory2/view"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  describe ML::Dory2::View do
    it "bounds children by the borrowed range, including nested slices" do
      buf = ML::MetalBuffer.new(256_i64)
      begin
        base = ML::Dory2::View.new(buf, 32_i64, 64_i64)
        child = base.slice(12, 4)
        child.offset.should eq(80)
        child.size.should eq(16)
        expect_raises(ArgumentError) { child.slice(0, 5) }
        expect_raises(ArgumentError) { base.slice(-1, 1) }
        expect_raises(ArgumentError) { base.slice(0, 0) }
        expect_raises(ArgumentError) { ML::Dory2::View.new(buf, 248_i64, 16_i64) }
        expect_raises(ArgumentError) { ML::Dory2::View.new(buf, 4_i64, Int64::MAX) }
      ensure
        buf.release
      end
    end
  end
{% end %}
