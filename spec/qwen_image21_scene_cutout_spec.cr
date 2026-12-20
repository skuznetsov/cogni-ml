require "./support/qwen_image21_arm_fixture"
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

describe CutoutBank::Pose do
  %w[qwen ideogram].each do |model|
    it "preserves #{model} grid packets and samples fractional and clockwise poses at pixel centers" do
      cutout_fixture(model) do |root, _, channels|
        bank = CutoutBank.load(root, model)
        pose = cutout_pose(15)
        canonical = bank.compose(pose)
        pose["ninja"] = JSON.parse(%({"x":15.0,"y":1.0,"z":2,"angle":0,"scale":1.0}))
        bank.compose(pose).should eq(canonical)
        pose["ninja"] = JSON.parse(%({"x":15.015625,"y":1,"z":2}))
        bytes = bank.compose(pose)
        packet = CutoutBank::Packet.new(bytes, channels)
        packet.affine?.should be_true
        at = CutoutBank::AREA + 16*512 + 240
        packet.index[at].should eq(0) # corner is transparent
        packet.index[at + 1].should eq((1_u32 << 30) | (11_u32 << 26) | 24_u32)
        packet.index[at + 2].should eq((1_u32 << 30) | (15_u32 << 26) | 56_u32)
        pose["ninja"] = JSON.parse(%({"x":15,"y":1,"z":2,"angle":90}))
        rotated = CutoutBank::Packet.new(bank.compose(pose), channels)
        rotated.index[at + 191].should eq(0)
        rotated.index[at].should eq((1_u32 << 30) | (15_u32 << 26) | (6112_u32 << 13))
        (rotated.index[at + 512] & 8191).should eq(32) # first source column moves down
        rotated.layer(1).should eq(packet.layer(1))
        pose["cover"] = JSON::Any.new("ninja")
        hidden = CutoutBank::Packet.new(bank.compose(pose), channels)
        hidden.layer(1).all?(&.zero?).should be_true
        (hidden.index[at + 191] >> 30).should eq(3)
        bank.compose(cutout_pose(15)).should eq(canonical)
        [1_u32, 1_u32 << 30, 0x7c0017e1_u32, 0x7c000000_u32 | (6113_u32 << 13)].each do |invalid|
          packet.index[at] = invalid
          expect_raises(ArgumentError, "invalid affine address") { CutoutBank::Packet.new(bytes, channels) }
        end
        expect_raises(ArgumentError) { CutoutBank::Packet.new(bytes[0...-1], channels) }
      end
    end

    it "omits #{model} hidden observations even at coincident fractional edges" do
      cutout_fixture(model) do |root, dir, channels|
        bank = CutoutBank.load(root, model)
        pose = cutout_pose
        pose["ninja"] = pose["box"] = JSON.parse(%({"x":2.5,"y":0,"z":1,"angle":37,"scale":1.5}))
        before = bank.compose(pose)
        CutoutBank::Packet.new(before, channels).layer(1).all?(&.zero?).should be_true
        pose["ninja"] = JSON.parse(%({"x":2.5,"y":0,"z":1,"angle":127,"scale":1.5}))
        bank.compose(pose).should eq(before)
        pose["ninja"].as_h["x"] = JSON::Any.new(2.625)
        bank.compose(pose).should_not eq(before)
        pose["ninja"].as_h["x"] = JSON::Any.new(2.5)
        File.write(File.join(dir, "ninja-cutout.f32"), Bytes.new(144*channels*4, 7_u8))
        CutoutBank.load(root, model).compose(pose).should eq(before)
        %w[{"x":0,"y":1,"z":1,"angle":181} {"x":0,"y":1,"z":1,"scale":0.49} {"x":0,"y":1,"z":1,"scale":1.501} {"x":0,"y":1,"z":1,"angle":null} {"x":0,"y":1,"z":1,"tilt":1} {"x":0,"y":1,"z":1.5}].each do |bad|
          pose["box"] = JSON.parse(bad)
          expect_raises(ArgumentError) { bank.compose(pose) }
        end
      end
    end
  end
end

describe "Ninja arm pose" do
  %w[qwen ideogram].each do |model|
    it "rejects a bend without a detected arm but retains other cutout controls for #{model}" do
      cutout_fixture(model) do |root, _, channels|
        bank = CutoutBank.load(root, model)
        bank.arm.should be_nil
        pose = cutout_pose(15)
        pose["ninja"].as_h["angle"] = JSON::Any.new(30_i64)
        CutoutBank::Packet.new(bank.compose(pose), channels).affine?.should be_true
        pose["ninja"].as_h["bend"] = JSON::Any.new(-15_i64)
        expect_raises(ArgumentError, "arm landmarks unavailable") { bank.compose(pose) }
      end
    end

    it "bends the detected arm in #{model} and keeps the original code and shutter" do
      cutout_fixture(model) do |root, dir, channels|
        pixels = Array(UInt8).new(192*192*4, 255_u8)
        ArmFixture.apply(pixels)
        ML::PNG.write(File.join(dir, "ninja-cutout.png"), pixels, 192, 192, alpha: true)
        bank = CutoutBank.load(root, model)
        rig = bank.arm.not_nil!
        pose = cutout_pose(15)
        original = bank.compose(pose)
        arm = pose["ninja"].as_h
        arm["bend"] = JSON::Any.new(0_i64)
        bank.compose(pose).should eq(original)
        arm["bend"] = JSON::Any.new(-45_i64)
        packet = CutoutBank::Packet.new(bank.compose(pose), channels)
        packet.affine?.should be_true
        packet.layer(1).should eq(CutoutBank::Packet.new(original, channels).layer(1))
        offset = CutoutBank::AREA + 16*512 + 240
        # Rotate the detected palm forward, then inspect the actual
        # inverse lookup at its nearest pixel center in the packet.
        dx = rig.palm.x - rig.elbow.x
        dy = rig.palm.y - rig.elbow.y
        px = (rig.elbow.x + (dx + dy)/Math.sqrt(2)).floor.to_i
        py = (rig.elbow.y + (dy - dx)/Math.sqrt(2)).floor.to_i
        hand = packet.index[offset + py*512 + px]
        (hand >> 30).should eq(1)
        ((hand & 8191)/32.0 + 0.5).should be_close(rig.palm.x, 0.75)
        (((hand >> 13) & 8191)/32.0 + 0.5).should be_close(rig.palm.y, 0.75)
        {rig.shoulder, rig.body, ML::QwenImage21::Studio::SceneArm::Point.new(108.5, 130.5)}.each do |pin|
          x, y = pin.x.floor.to_i, pin.y.floor.to_i
          fixed = packet.index[offset + y*512 + x]
          (fixed >> 30).should eq(1)
          (fixed & 8191).should eq(32*x)
          ((fixed >> 13) & 8191).should eq(32*y)
        end
        pose["cover"] = JSON::Any.new("ninja")
        hidden = bank.compose(pose)
        CutoutBank::Packet.new(hidden, channels).layer(1).all?(&.zero?).should be_true
        arm["bend"] = JSON::Any.new(35_i64)
        bank.compose(pose).should eq(hidden)
        pose["cover"] = JSON::Any.new("none")
        arm["bend"] = JSON::Any.new(-55_i64)
        bank.compose(pose).should_not eq(original)
        ["-55.1", "35.1", "null", "true", %("15")].each do |bad|
          arm["bend"] = JSON.parse(bad)
          expect_raises(ArgumentError) { bank.compose(pose) }
        end
        arm.delete("bend")
        bank.compose(pose).should eq(original)
        pose["box"].as_h["bend"] = JSON::Any.new(0_i64)
        expect_raises(ArgumentError) { bank.compose(pose) }
      end
    end
  end
end
