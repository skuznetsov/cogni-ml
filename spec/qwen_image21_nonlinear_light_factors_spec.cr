require "./spec_helper"
require "../src/ml/models/qwen_image21/studio/nonlinear_light_factors"

alias NonlinearLight = ML::QwenImage21::Studio::LatentLightFactors::Nonlinear
alias LightExample = ML::QwenImage21::Studio::LatentLightFactors::Example

private def synthetic_lighting(material, phase)
  base = [] of Float32
  lit = [] of Float32
  gain = Array.new(120) { |i| (0.36 * Math.sin((i % 12 + phase) * Math::PI / 6)).to_f32 }
  gain.each_with_index do |s, i|
    t = ((i * material + i // 12) % 17 - 8).to_f32 / 10
    base.concat([0_f32, t, t])
    lit.concat([s + 1.5_f32 * s**3, t * (1_f32 + 0.5_f32 * s), t + 0.6_f32 * s])
  end
  LightExample.new(base, lit, gain)
end

describe NonlinearLight do
  it "moves shading on held-out materials and reverses from the two edited tensors" do
    train = [1, 2, 3].flat_map { |t| [0, 2, 4, 6, 8, 10].map { |p| synthetic_lighting(t, p) } }
    fit = NonlinearLight.new(12, 10, 3).fit(train)
    a = synthetic_lighting(4, 1).lit
    b = synthetic_lighting(5, 7).lit
    target = synthetic_lighting(4, 7).lit
    ab, ba = fit.swap(a, b), fit.swap(b, a)
    back = fit.swap(ab, ba)
    mse = ->(x : Array(Float32), y : Array(Float32)) { x.size.times.sum(0.0) { |i| (x[i] - y[i])**2 } / x.size }
    mse.call(ab, target).should be < mse.call(a, target) * 0.1
    mse.call(back, a).should be < mse.call(a, target) * 0.1
    fit.swap(a, a).should eq(a)
    fit.light(a).sum.abs.should be < 1e-4
    fit.swap(a, synthetic_lighting(5, 1).lit).zip(a).max_of { |x, y| (x - y).abs }.should be < 0.04
  end

  it "inverts a known light change to FP32 precision while modulating material contrast" do
    train = [1, 2, 3].flat_map { |t| [0, 3, 6, 9].map { |p| synthetic_lighting(t, p) } }
    fit = NonlinearLight.new(12, 10, 3).fit(train)
    a = synthetic_lighting(4, 1)
    b = synthetic_lighting(5, 7)
    from, to = fit.light(a.lit), fit.light(b.lit)
    edited = fit.relight(a.lit, from, to)
    restored = fit.relight(edited, to, from)
    restored.zip(a.lit).max_of { |x, y| (x - y).abs }.should be < 1e-6
    # The same field change should produce different deltas for two materials.
    other = synthetic_lighting(6, 1).lit
    changed = fit.relight(other, from, to)
    contrast = other.size.times.max_of { |i| ((changed[i] - other[i]) - (edited[i] - a.lit[i])).abs }
    contrast.should be > 0.05
  end

  it "fails closed on malformed fields and preserves an existing fit on invalid retraining" do
    m = NonlinearLight.new(12, 10, 3)
    ex = synthetic_lighting(1, 1)
    expect_raises(ArgumentError) { m.light(ex.lit) }
    m.fit([ex])
    before = m.light(ex.lit)
    expect_raises(ArgumentError) { m.fit([] of LightExample) }
    m.light(ex.lit).should eq(before)
    expect_raises(ArgumentError) { m.relight(ex.lit, [1_f32], before) }
    expect_raises(ArgumentError) { m.swap(ex.lit, ex.lit.map { Float32::NAN }) }
  end
end
