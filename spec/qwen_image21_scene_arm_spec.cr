require "spec"
require "../src/ml/models/qwen_image21/studio/scene_cutout"
require "./support/qwen_image21_arm_fixture"

private alias DetectedArm = ML::QwenImage21::Studio::SceneArm

describe DetectedArm do
  it "imports the largest dark component without a torso seed" do
    pixels = Bytes.new(192*192*4, 255_u8)
    # A diagonal connection is sufficient. Ignore a smaller island at the center.
    points = {3*192 + 5, 4*192 + 6, 5*192 + 7, 6*192 + 8}
    points.each { |pos| pixels[pos*4, 3].fill(0) }
    pixels[(96*192 + 96)*4, 3].fill(0)
    mask = DetectedArm.foreground(pixels)
    mask.count(255).should eq(points.size)
    points.each { |pos| mask[pos].should eq(255) }
  end

  it "follows a shifted and reflected silhouette with no input points" do
    arm = DetectedArm.detect(ArmFixture.mask).not_nil!
    arm.side.should eq(1)
    arm.elbow.x.should be_close(118, 4)
    arm.palm.x.should be > 136
    arm.shoulder.x.should be < 93
    arm.body.x.should be < arm.shoulder.x
    arm.limit_y.should be < 114
    arm.limit_y.should be > 100
    reflected = DetectedArm.detect(ArmFixture.mask(10, -9, true)).not_nil!
    reflected.side.should eq(-1)
    { {arm.elbow, reflected.elbow}, {arm.palm, reflected.palm}, {arm.shoulder, reflected.shoulder}, {arm.body, reflected.body} }.each do |a, b|
      b.x.should be_close(192 - a.x - 10, 1e-6)
      b.y.should be_close(a.y - 9, 1e-6)
    end
    reflected.radius.should be_close(arm.radius, 1e-6)
  end

  it "moves the joint with the contour even when the bounding box stays fixed" do
    early = DetectedArm.detect(ArmFixture.mask(joint: 111)).not_nil!
    late = DetectedArm.detect(ArmFixture.mask(joint: 124)).not_nil!
    (late.elbow.x - early.elbow.x).should be > 8
  end

  it "declines an unarticulated slab, a thin bar, and ambiguous paired sleeves" do
    mask = ArmFixture.mask
    blank = Bytes.new(mask.size) { |i| i % 192 < 93 ? mask[i] : 0_u8 }
    DetectedArm.detect(blank).should be_nil
    bar = Bytes.new(mask.size) { |i| (i // 192).in?(70..76) && i % 192 < 165 && i % 192 >= 90 ? 255_u8 : blank[i] }
    DetectedArm.detect(bar).should be_nil
    twin = Bytes.new(mask.size) do |i|
      x, y = i % 192, i // 192
      pos = (x - 95.5).abs.to_i + 63
      mask[y*192 + pos]
    end
    DetectedArm.detect(twin).should be_nil
  end
end
