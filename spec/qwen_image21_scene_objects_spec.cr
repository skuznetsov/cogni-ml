require "spec"
require "../src/ml/models/qwen_image21/studio/scene_objects"

alias Objects = ML::QwenImage21::Studio::SceneObjects
alias Pose = ML::QwenImage21::Studio::SceneObjects::Pose

describe Objects do
  it "rejects invalid poses and light parameters" do
    jade = Pose.new("jade", 50.0, 80.0, 70.0, 0.0)
    expect_raises(ArgumentError) { Objects.new([] of Pose, 0.0, 45.0) }
    expect_raises(ArgumentError) { Objects.new([jade, jade], 0.0, 45.0) }
    [Pose.new("unknown", 50.0, 80.0, 70.0, 0.0),
     Pose.new("jade", Float64::NAN, 80.0, 70.0, 0.0),
     Pose.new("jade", 23.0, 80.0, 70.0, 0.0),
     Pose.new("jade", 50.0, 80.0, 106.0, 0.0),
     Pose.new("jade", 50.0, 80.0, 70.0, 181.0)].each do |pose|
      expect_raises(ArgumentError) { Objects.new([pose], 0.0, 45.0) }
    end
    expect_raises(ArgumentError) { Objects.new([jade], 0.0, 29.0) }
    expect_raises(ArgumentError) { Objects.new([jade], Float64::INFINITY, 45.0) }
  end

  it "rotates the silhouette and the asymmetric marking clockwise" do
    a = Objects.new([Pose.new("jade", 50.0, 90.0, 70.0, 0.0)], 0.0, 45.0)
    b = Objects.new([Pose.new("jade", 50.0, 90.0, 70.0, 90.0)], 0.0, 45.0)
    a.pick(69.0, 90.0).should eq("jade")
    b.pick(69.0, 90.0).should be_nil
    b.pick(50.0, 109.0).should eq("jade")
    a.pick(50.0, 109.0).should be_nil
    a.sample(62.0, 90.0).rgb.should_not eq(b.sample(62.0, 90.0).rgb)
  end

  it "selects the greatest front surface and resolves ties in canonical order" do
    jade = Pose.new("jade", 80.0, 90.0, 70.0, 0.0)
    amber = Pose.new("amber", 80.0, 90.0, 71.0, 0.0)
    a = Objects.new([amber, jade], 0.0, 45.0)
    b = Objects.new([jade, amber], 0.0, 45.0)
    a.pick(80.0, 90.0).should eq("jade")
    a.features.should eq(b.features)
    c = Objects.new([jade, Pose.new("amber", 80.0, 90.0, 90.0, 0.0)], 0.0, 45.0)
    c.pick(80.0, 90.0).should eq("amber")
    c.sample(80.0, 90.0).height.should eq(99.0)
    c.pick(150.0, 90.0).should be_nil
  end

  it "casts onto other objects and fixed receivers without removing visible objects in clear frames" do
    a = Objects.new([Pose.new("jade", 60.0, 90.0, 85.0, 0.0),
                     Pose.new("amber", 100.0, 90.0, 50.0, 0.0)], 0.0, 45.0)
    a.sample(100.0, 90.0).light.should be < 1.0
    a.sample(100.0, 90.0, clear: true).light.should eq(1.0)
    a.sample(100.0, 90.0, clear: true).id.should eq("amber")
    a.sample(135.0, 90.0).light.should be < 1.0
    a.sample(135.0, 90.0, clear: true).light.should eq(1.0)
    # A table point in the slab's shadow remains dark in a clear frame.
    a.sample(175.0, 90.0, clear: true).light.should eq(0.0)
    a.features.size.should eq(96*96*6)
    a.features.all? { |v| v.finite? && v.in?(0_f32..1_f32) }.should be_true
    a.rgba(192).size.should eq(192*192*4)
    a.rgba(192, clear: true).should_not eq(a.rgba(192))
    expect_raises(ArgumentError) { a.rgba(64) }
  end
end
