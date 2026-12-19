require "./spec_helper"
require "../src/ml/models/qwen_image21/studio/latent_light_factors"

alias LightFactors = ML::QwenImage21::Studio::LatentLightFactors

private def factor_scene(texture : Int32, shift : Int32)
  # Two redundant channels contain light and an orthogonal texture signal.
  # Exact separation is possible in this toy codec, including unseen patterns.
  neutral = [] of Float32
  lit = [] of Float32
  gain = Array.new(77) { |i| (((i * (shift + 3) + i // 11 * 5) % 17) - 8).to_f32 / 8 }
  mean = gain.sum / gain.size
  gain.map! { |g| g - mean }
  gain.each_with_index do |g, i|
    t = ((i * texture + i // 11) % 13).to_f32 / 8
    neutral.concat([t, -t, t])
    lit.concat([t + g, -t + g, t + g])
  end
  LightFactors::Example.new(neutral, lit, gain)
end

describe LightFactors do
  it "swaps relative lighting across unseen textures without seeing a test reference" do
    fit = LightFactors.new(11, 7, 3)
    train = [1, 2, 3].flat_map { |t| [1, 2, 3].map { |s| factor_scene(t, s) } }
    fit.fit(train, 1e-7)
    source, donor = factor_scene(4, 5), factor_scene(7, 6)
    expected = factor_scene(4, 6)
    result = fit.swap(source.lit, donor.lit)
    result.each_with_index { |v, i| v.should be_close(expected.lit[i], 1e-4) }
    fit.light(donor.lit).each_with_index { |v, i| v.should be_close(donor.log_gain[i], 1e-4) }
    fit.swap(source.lit, source.lit).should eq(source.lit)
    fit.swap(source.lit, factor_scene(8, 5).lit).each_with_index do |v, i|
      v.should be_close(source.lit[i], 1e-4)
    end
    # Uniform changes are intentionally unidentifiable after centering.
    fit.relight(source.lit, Array.new(77, 0_f32), Array.new(77, 1_f32)).should eq(source.lit)
  end

  it "rejects invalid inputs and keeps the previous fit after a failed refit" do
    expect_raises(ArgumentError) { LightFactors.new(1, 0, 2) }
    fit = LightFactors.new(11, 7, 3)
    ex = factor_scene(1, 1)
    expect_raises(ArgumentError) { fit.light(ex.lit) }
    expect_raises(ArgumentError) { fit.fit([ex], 0.0) }
    expect_raises(ArgumentError) { fit.fit([] of LightFactors::Example) }
    fit.fit([ex])
    before = fit.light(ex.lit)
    flat = LightFactors::Example.new(ex.neutral, ex.lit, Array.new(77, 0_f32))
    expect_raises(ArgumentError) { fit.fit([flat]) }
    fit.light(ex.lit).should eq(before)
    expect_raises(ArgumentError) { fit.light(ex.log_gain) }
    expect_raises(ArgumentError) { fit.relight(ex.lit, ex.lit, ex.log_gain) }
    bad = ex.lit.dup
    bad[4] = Float32::NAN
    expect_raises(ArgumentError) { fit.swap(ex.lit, bad) }
  end
end
