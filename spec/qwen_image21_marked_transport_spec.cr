require "spec"
require "../src/ml/models/qwen_image21/studio/marked_transport"

private alias Move = ML::QwenImage21::Studio::MarkedTransport

private def support_at(index : Int32, slab = -1, table = -1)
  Move::Support.new(*{index, slab, table}.map { |selected| Array(Float32).new(144) { |i| i == selected ? 1_f32 : 0_f32 } })
end

private def move_case(dx = 16, from = support_at(42), to = support_at(43))
  Move.new(from, to, dx, 0, dx.to_f, 0.0)
end

describe Move do
  it "preserves even signed zero for the identity and never aliases input" do
    src = Array(Float32).new(144) { |i| i == 7 ? -0_f32 : i.to_f32 }
    zero = Array(Float32).new(144, 0_f32)
    move_case(0, support_at(42), support_at(42)).predict(src, zero, zero, zero).each_value do |pred|
      pred.same?(src).should be_false
      pred.map(&.unsafe_as(UInt32)).should eq(src.map(&.unsafe_as(UInt32)))
    end
  end

  it "carries observed features in the requested direction and clears the source" do
    src = Array(Float32).new(144*2, 0_f32)
    src[84], src[85], src[256] = 2_f32, -1_f32, 7_f32
    zero = Array(Float32).new(src.size, 0_f32)
    move_case.predict(src, zero, zero, zero).each_value do |pred|
      pred[84, 4].should eq([0_f32, 0_f32, 2_f32, -1_f32])
      pred[256].should eq(7_f32)
    end
    src[84].should eq(2_f32)
    src[84] = Float32::NAN
    expect_raises(ArgumentError) { move_case.predict(src, zero, zero, zero) }
  end

  it "keeps receivers separate, shifts the shadow and rejects horizontal wrapping" do
    zero = Array(Float32).new(144, 0_f32)
    src = zero.dup
    src[43], src[47] = -2_f32, 8_f32
    moved = move_case(16, support_at(47, 43), support_at(48, 44))
    result = moved.predict(src, zero, zero, zero)
    result["shift"][43].should eq(-2_f32)
    result["geometry"][43].should eq(0_f32)
    result["geometry"][44].should eq(-2_f32)
    result.each_value { |pred| pred[48].should eq(0_f32) }
    other = move_case(16, support_at(47, 43), support_at(48, -1, 44))
    other.predict(src, zero, zero, zero)["geometry"][44].should eq(0_f32)
  end

  it "uses linear weights for fractional motion and rejects unsupported shapes" do
    src = Array(Float32).new(144, 0_f32)
    src[42] = 1_f32
    zero = Array(Float32).new(144, 0_f32)
    move_case(8).predict(src, zero, zero, zero)["shift"][43].should eq(0.5_f32)
    expect_raises(ArgumentError) { move_case.predict(src, zero, zero, [] of Float32) }
    expect_raises(ArgumentError) { Move::Support.pool(zero, zero) }
  end
end

describe Move do
  it "transports a neighboring feature only in the context control" do
    src = Array(Float32).new(144, 0_f32)
    zero = src.dup
    src[30] = 2_f32
    result = move_case.predict(src, zero, zero, zero)
    result["geometry"][31].should eq(0_f32)
    result["context"][31].should be_close(1.8_f32, 1e-5)
    result["context"][30].should eq(0_f32)
  end
end
