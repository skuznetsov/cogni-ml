require "json"
require "./spec_helper"
require "../src/ml/models/qwen_image21/studio/portrait_light_factors"

alias PortraitFactors = ML::QwenImage21::Studio::LatentLightFactors::Portrait

private def portrait_example(seed : Int32)
  width, height, channels = 5, 4, 6
  fields = Array.new(3) do |head|
    Array.new(width * height * 16) do |j|
      y, x = j.divmod(width * 4)
      token = (y // 4) * width + x // 4
      (((token * (seed + 3 + 2 * head) + token // (head + 2) + seed * (head + 1)) % (13 + 2 * head)) - 6).to_f32 / 6
    end
  end
  material = Array.new(width * height * channels, 0_f32)
  shaped = material.dup
  diffuse = material.dup
  full = material.dup
  (width * height).times do |i|
    y, x = i.divmod(width)
    f = (4 * y) * (4 * width) + 4 * x
    channels.times do |c|
      j = i * channels + c
      material[j] = c < 3 ? ((i * (seed + c + 1) + c) % 11).to_f32 / 11 : 0_f32
      shaped[j] = material[j] + (c == 3 ? fields[0][f] : 0_f32)
      diffuse[j] = shaped[j] + (c == 4 ? fields[1][f] : 0_f32)
      full[j] = diffuse[j] + (c == 5 ? fields[2][f] : 0_f32)
    end
  end
  PortraitFactors::Example.new(material, shaped, diffuse, full, fields[0], fields[1], fields[2])
end

describe PortraitFactors do
  it "recovers held-out controls and isolates interventions" do
    fit = PortraitFactors.new(5, 4, 6)
    fit.fit((1..12).map { |s| portrait_example(s) }, 1e-8)
    source, donor = portrait_example(15), portrait_example(19)
    controls = fit.estimate(source.full)
    [controls.geometry, controls.diffuse, controls.specular].zip(
      [source.geometry_field, source.diffuse_field, source.specular_field]
    ).each do |pair|
      pair[0].each_with_index { |v, i| v.should be_close(pair[1][i], 0.001) }
    end
    parts = fit.decompose(source.full, controls)
    fit.compose(parts).should eq(source.full)
    fit.compose64(parts).should eq(source.full.map(&.to_f64))
    fit.compose(fit.relight(parts, controls)).should eq(source.full)
    target = PortraitFactors::Controls.new(donor.geometry_field, donor.diffuse_field, donor.specular_field)
    changed = fit.relight(parts, target)
    changed.material.should eq(parts.material)
    changed.geometry.should eq(parts.geometry)
    result = fit.compose(changed)
    (5 * 4).times do |i|
      result[i * 6 + 3].should be_close(source.full[i * 6 + 3], 0.001)
      result[i * 6 + 4].should be_close(donor.full[i * 6 + 4], 0.001)
      result[i * 6 + 5].should be_close(donor.full[i * 6 + 5], 0.001)
    end
    # Each intervention must leave the other response untouched, even when
    # the target supplies a different geometry field.
    diffuse_only = fit.relight(parts, PortraitFactors::Controls.new(
      donor.geometry_field, donor.diffuse_field, controls.specular))
    diffuse_only.geometry.should eq(parts.geometry)
    diffuse_only.specular.should eq(parts.specular)
    diffuse_only.diffuse.should_not eq(parts.diffuse)
    specular_only = fit.relight(parts, PortraitFactors::Controls.new(
      donor.geometry_field, controls.diffuse, donor.specular_field))
    specular_only.geometry.should eq(parts.geometry)
    specular_only.diffuse.should eq(parts.diffuse)
    specular_only.specular.should_not eq(parts.specular)
    wrong = fit.decompose(source.full, PortraitFactors::Controls.new(
      donor.geometry_field, donor.diffuse_field, donor.specular_field))
    fit.compose(wrong).should eq(source.full)
    fit.compose(fit.relight(wrong, controls)).should_not eq(source.full)
    zero = Array.new(320, 0_f32)
    empty = fit.decompose(source.full, PortraitFactors::Controls.new(zero, zero, zero))
    empty.geometry.all?(&.zero?).should be_true
    empty.diffuse.all?(&.zero?).should be_true
    empty.specular.all?(&.zero?).should be_true
  end

  it "rejects invalid data and preserves a previous fit after failed training" do
    expect_raises(ArgumentError) { PortraitFactors.new(0, 4, 6) }
    fit = PortraitFactors.new(5, 4, 6)
    ex = portrait_example(1)
    expect_raises(ArgumentError) { fit.estimate(ex.full) }
    expect_raises(ArgumentError) { fit.fit([] of PortraitFactors::Example) }
    expect_raises(ArgumentError) { fit.fit([ex], 0.0) }
    fit.fit([ex])
    before = fit.estimate(ex.full)
    bad = ex.full.dup
    bad[0] = Float32::NAN
    broken = PortraitFactors::Example.new(ex.material, ex.shaped, ex.diffuse, bad,
      ex.geometry_field, ex.diffuse_field, ex.specular_field)
    expect_raises(ArgumentError) { fit.fit([broken]) }
    fit.estimate(ex.full).should eq(before)
    expect_raises(ArgumentError) { fit.estimate(bad) }
    expect_raises(ArgumentError) { fit.decompose(ex.full, PortraitFactors::Controls.new([] of Float32, ex.diffuse_field, ex.specular_field)) }
    expect_raises(ArgumentError) { fit.estimate(ex.geometry_field) }
  end
end

private def spatial_portrait(seed : Int32)
  rng = Random.new(seed.to_u64)
  fields = Array.new(3) { Array.new(4 * 4 * 5 * 4) { (rng.rand * 2 - 1).to_f32 } }
  material = Array.new(5 * 4 * 6) { (rng.rand * 2 - 1).to_f32 }
  shaped, diffuse, full = material.dup, material.dup, material.dup
  20.times do |i|
    y, x = i.divmod(5)
    origin = 4 * y * 20 + 4 * x
    shaped[i * 6 + 3] += fields[0][origin + 1]
    diffuse[i * 6 + 3] = shaped[i * 6 + 3]
    diffuse[i * 6 + 4] += fields[1][origin + 2 * 20]
    full[i * 6 + 3] = shaped[i * 6 + 3]
    full[i * 6 + 4] = diffuse[i * 6 + 4]
    full[i * 6 + 5] += fields[2][origin + 3 * 20 + 3]
  end
  PortraitFactors::Example.new(material, shaped, diffuse, full, fields[0], fields[1], fields[2])
end

describe PortraitFactors do
  it "preserves asymmetric subtoken positions across relighting and reversal" do
    fit = PortraitFactors.new(5, 4, 6).fit((1..12).map { |s| spatial_portrait(s) }, 1e-9)
    source, donor = spatial_portrait(40), spatial_portrait(51)
    original = PortraitFactors::Controls.new(source.geometry_field, source.diffuse_field, source.specular_field)
    target = PortraitFactors::Controls.new(donor.geometry_field, donor.diffuse_field, donor.specular_field)
    parts = fit.decompose(source.full, original)
    changed = fit.relight(parts, target)
    result = fit.compose64(changed)
    20.times do |i|
      y, x = i.divmod(5)
      origin = 4 * y * 20 + 4 * x
      result[i * 6 + 3].should be_close(source.full[i * 6 + 3].to_f64, 1e-6)
      result[i * 6 + 4].should be_close(
        source.full[i * 6 + 4].to_f64 + donor.diffuse_field[origin + 40] - source.diffuse_field[origin + 40], 1e-5)
      result[i * 6 + 5].should be_close(
        source.full[i * 6 + 5].to_f64 + donor.specular_field[origin + 63] - source.specular_field[origin + 63], 1e-5)
    end
    fit.compose64(fit.relight(changed, original)).each_with_index do |v, i|
      v.should be_close(source.full[i].to_f64, 1e-12)
    end
    # Mutating a caller-owned control cannot suppress an intervention.
    mutable = PortraitFactors::Controls.new(source.geometry_field.dup, source.diffuse_field.dup, source.specular_field.dup)
    mutable_parts = fit.decompose(source.full, mutable)
    mutable_parts.controls.diffuse.map! { |v| v + 1_f32 }
    update = fit.relight(mutable_parts, mutable_parts.controls)
    update.diffuse.should_not eq(mutable_parts.diffuse)
    params = fit.parameters
    params[:forward][0][0] = Float64::NAN
    fit.compose64(fit.decompose(source.full, original)).all?(&.finite?).should be_true
  end
end

describe PortraitFactors do
  it "reloads a fitted response and rejects damaged weights" do
    ex = portrait_example(7)
    fit = PortraitFactors.new(5, 4, 6).fit([ex])
    params = PortraitFactors::Parameters.from_json(fit.parameters.to_json)
    loaded = PortraitFactors.from_parameters(params)
    params[:forward][0][0] = Float64::NAN
    params[:inverse][0] = Float64::NAN
    loaded.parameters.should eq(fit.parameters)
    loaded.estimate(ex.full).should eq(fit.estimate(ex.full))
    expect_raises(ArgumentError) { PortraitFactors.from_parameters(params) }
    truncated = fit.parameters
    truncated[:forward].pop
    expect_raises(ArgumentError) { PortraitFactors.from_parameters(truncated) }
    expect_raises(ArgumentError) { PortraitFactors.from_parameters(fit.parameters.merge(channels: 7)) }
    expect_raises(ArgumentError) { PortraitFactors.from_parameters(fit.parameters.merge(inverse: [0.0])) }
  end
end
