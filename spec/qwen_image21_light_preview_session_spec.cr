require "spec"
require "../src/ml/models/qwen_image21/studio/light_preview_session"

private def preview_session
  scene = ML::QwenImage21::Studio::SceneLightResponse::Scene.new(
    Array.new(1024, 2_f32), 0.5_f32, Array.new(3072, 1_f32), 1)
  approx = ->(t : Float32) { Bytes.new(512 * 512 * 4, 230_u8) }
  exact = ->(z : Array(Float32)) do
    raise "decode failed" if z[0] == 1.125_f32
    Bytes.new(512 * 512 * 4, (z[0]*100).round.to_u8)
  end
  ML::QwenImage21::Studio::LightPreviewSession.new(scene, approx, exact)
end

describe ML::QwenImage21::Studio::LightPreviewSession do
  it "keeps draft frames out of history and returns exact latent and frame snapshots" do
    session = preview_session
    base = session.latents
    original = session.original
    session.preview(0.25_f32)[0].should eq(230)
    session.can_undo?.should be_false
    session.latents.should eq(base)
    session.commit(1_f32)[0].should eq(75)
    last = session.latents
    session.latents[0] = 3_f32
    session.frame[0] = 2_u8
    session.undo.should eq(original)
    session.latents.should eq(base)
    session.redo[0].should eq(75)
    session.latents.should eq(last)
    session.undo
    expect_raises(Exception, "decode failed") { session.commit(0.5_f32) }
    session.can_redo?.should be_true
    session.frame.should eq(original)
    session.commit(0.25_f32)
    session.can_redo?.should be_false
    expect_raises(ArgumentError) { session.redo }
  end

  it "rejects invalid requests and retains the original across history eviction" do
    session = preview_session
    expect_raises(ArgumentError) { session.undo }
    [Float32::NAN, Float32::INFINITY, -1_f32, 1.01_f32].each do |v|
      expect_raises(ArgumentError) { session.preview(v) }
      expect_raises(ArgumentError) { session.commit(v) }
    end
    15.times { |i| session.commit((i + 1)/40_f32) }
    8.times { session.undo }
    session.can_undo?.should be_false
    session.frame.should eq(session.original)
    session.position.should eq(0_f32)
    session.commit(0_f32)
    session.can_redo?.should be_true
  end
end
