require "spec"
require "file_utils"
require "../src/ml/models/qwen_image21/studio/scene_cutout"

private alias CutoutBank = ML::QwenImage21::Studio::SceneCutout

private def cutout_pose(x = 0, depth = 2, cover = "none", bg = "slate")
  JSON.parse({ninja: {x: x, y: 1, z: depth}, box: {x: 0, y: 1, z: 1}, background: bg, cover: cover}.to_json).as_h
end

private def cutout_fixture(model, &)
  root = File.tempname("cutout-spec")
  dir = File.join(root, model)
  Dir.mkdir_p(dir)
  channels = model == "qwen" ? 64 : 128
  %w[slate sand ninja-cutout box-cutout shutter].each_with_index do |name, i|
    grid = i < 2 ? 32 : 12
    File.write(File.join(dir, "#{name}.f32"), Bytes.new(grid*grid*channels*4, (i + 1).to_u8))
    pixels = Array.new(grid*16*grid*16*4, 255_u8)
    pixels[3] = 0_u8 if name == "ninja-cutout"
    ML::PNG.write(File.join(dir, "#{name}.png"), pixels, grid*16, grid*16, alpha: true)
  end
  yield root, dir, channels
ensure
  FileUtils.rm_rf(root) if root
end

describe CutoutBank do
  %w[qwen ideogram].each do |model|
    it "rejects missing silhouette data in the #{model} ninja proxy" do
      cutout_fixture(model) do |root, dir, _|
        ML::PNG.write(File.join(dir, "ninja-cutout.png"), Array(UInt8).new(192*192*3, 40_u8), 192, 192)
        expect_raises(ArgumentError, "missing ninja silhouette") { CutoutBank.load(root, model) }
      end
    end

    it "routes #{model} through silhouette holes and excludes the entire hidden code from exports" do
      cutout_fixture(model) do |root, dir, channels|
        bank = CutoutBank.load(root, model)
        pose = cutout_pose
        bytes = bank.compose(pose)
        packet = CutoutBank::Packet.new(bytes, channels)
        packet.index[16*512].should eq(512*512 + 192*192)
        packet.index[16*512 + 1].should eq(512*512 + 1)
        packet.index[0].should eq(0)
        packet.layer(3).all?(&.zero?).should be_true
        covered = bank.compose(cutout_pose(0, 2, "ninja"))
        hidden = CutoutBank::Packet.new(covered, channels)
        hidden.layer(1).all?(&.zero?).should be_true
        hidden.layer(2).all?(&.zero?).should be_true
        hidden.index[16*512].should eq(512*512 + 2*192*192)
        File.write(File.join(dir, "ninja-cutout.f32"), Bytes.new(144*channels*4, 9_u8))
        changed = CutoutBank.load(root, model)
        changed.compose(cutout_pose(0, 2, "ninja")).should eq(covered)
        changed.compose(pose).should_not eq(bytes)
        changed.compose(cutout_pose(0, 1)).should eq(bank.compose(cutout_pose(0, 1)))
        bytes.fill(0_u8)
        bank.asset("ninja-cutout.f32").fill(0_u8)
        bank.compose(pose).should_not eq(bytes)
        bank.compose(cutout_pose(0, 2, "none", "sand")).should_not eq(bank.compose(pose))
        expect_raises(ArgumentError) { bank.compose(cutout_pose(21)) }
        expect_raises(ArgumentError) { bank.compose(cutout_pose(0, 2, "shutter")) }
        expect_raises(ArgumentError) { bank.compose(cutout_pose(0, 2, "none", "../sand")) }
        expect_raises(ArgumentError) { bank.compose(pose.tap { |f| f["extra"] = JSON::Any.new(true) }) }
        bad = bank.compose(cutout_pose(20))
        bad[-4, 4].fill(255_u8)
        expect_raises(ArgumentError) { CutoutBank::Packet.new(bad, channels) }
        expect_raises(ArgumentError) { CutoutBank::Packet.new(covered[0...-1], channels) }
        expect_raises(ArgumentError) { CutoutBank::Packet.new(covered, channels == 64 ? 128 : 64) }
      end
    end
  end
end
