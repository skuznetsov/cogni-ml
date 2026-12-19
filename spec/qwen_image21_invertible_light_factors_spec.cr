require "./spec_helper"
require "../src/ml/models/qwen_image21/studio/invertible_light_factors"

alias ReversibleLight = ML::QwenImage21::Studio::LatentLightFactors::Invertible

private def lifting_fixture(material, phase, width = 10, height = 6)
  base = [] of Float32
  lit = [] of Float32
  gain = Array.new(width * height) do |i|
    tile = (i % width) // 2 + (i // width // 2) * 5
    s = (0.3 * Math.sin((tile + phase) * 2 * Math::PI / 5)).to_f32
    t = ((i * material + i // width) % 13 + 1).to_f32 / 10
    base.concat([0.8_f32, t, 0.5_f32])
    lit.concat([0.8_f32 + s, t, 0.5_f32 + s * s.abs])
    s
  end
  ML::QwenImage21::Studio::LatentLightFactors::Example.new(base, lit, gain)
end

describe ReversibleLight do
  it "transfers a nonlinear response and re-encodes both exchanged tensors without original factors" do
    train = [1, 2, 3].flat_map { |t| [0, 1, 2, 3, 4].map { |p| lifting_fixture(t, p) } }
    model = ReversibleLight.new(10, 6, 3).fit(train)
    a, b = lifting_fixture(4, 0).lit, lifting_fixture(5, 2).lit
    target = lifting_fixture(4, 2).lit
    p, q = model.encode(a), model.encode(b)
    p.light.size.should eq(14)
    (p.texture.size + p.light.size).should eq(a.size)
    model.decode(p.texture, p.light).should eq(a)
    ab, ba = model.decode64(p.texture, q.light), model.decode64(q.texture, p.light)
    ab.zip(target).max_of { |v, w| (v - w).abs }.should be < 0.01
    model.swap(a, lifting_fixture(5, 0).lit).zip(a).max_of { |v, w| (v - w).abs }.should be < 0.001
    ab2, ba2 = model.encode(ab), model.encode(ba)
    model.decode(ab2.texture, ba2.light).should eq(a)
    model.decode(ba2.texture, ab2.light).should eq(b)
    before = model.encode(lifting_fixture(5, 0).lit)
    shifted = model.shift(p.light, before.light, q.light)
    edited = model.encode(model.decode64(p.texture, shifted))
    model.decode(edited.texture, model.shift(edited.light, q.light, before.light)).should eq(a)
    model.decode(p.texture, shifted).zip(target).max_of { |v, w| (v - w).abs }.should be < 0.01
    model.swap(ab.map(&.to_f32), ba.map(&.to_f32)).zip(a).max_of { |v, w| (v - w).abs }.should be < 1e-6
  end

  it "preserves inactive tokens with odd dimensions, holes and out-of-order pivots" do
    mask = Array.new(35) { |i| i.in?(7, 2, 3, 6, 14, 33, 34) }
    train = [1, 2, 3].map { |p| lifting_fixture(1, p, 7, 5) }
    model = ReversibleLight.new(7, 5, 3, mask).fit(train)
    a = lifting_fixture(4, 1, 7, 5).lit
    b = lifting_fixture(5, 2, 7, 5).lit
    p = model.encode(a)
    model.decode(p.texture, p.light).should eq(a)
    edited = model.swap(a, b)
    edited.should_not eq(a)
    a.each_with_index do |v, i|
      edited[i].unsafe_as(UInt32).should eq(v.unsafe_as(UInt32)) unless mask[i // 3]
    end
    model.swap(edited, model.swap(b, a)).zip(a).max_of { |v, w| (v - w).abs }.should be < 1e-6
  end

  it "rejects malformed or degenerate data and keeps the previous fit after a failed retrain" do
    expect_raises(ArgumentError) { ReversibleLight.new(10, 6, 3, [true]) }
    expect_raises(ArgumentError) { ReversibleLight.new(10, 6, 3, Array.new(60, false)) }
    example = lifting_fixture(1, 1)
    model = ReversibleLight.new(10, 6, 3)
    expect_raises(ArgumentError) { model.encode(example.lit) }
    model.fit([example])
    p = model.encode(example.lit)
    expect_raises(ArgumentError) { model.fit([example.copy_with(log_gain: Array.new(60, 0_f32))]) }
    model.encode(example.lit).should eq(p)
    expect_raises(ArgumentError) { model.encode([1_f32]) }
    expect_raises(ArgumentError) { model.decode(p.texture, p.light[1..]) }
    expect_raises(ArgumentError) { model.shift(p.light, p.light, p.light[1..]) }
    expect_raises(ArgumentError) { model.decode(p.texture.map { Float64::NAN }, p.light) }
  end
end
