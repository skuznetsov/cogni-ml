require "spec"
require "file_utils"
require "../src/ml/models/qwen_image21/studio/scene_memory"

private alias ObservationBank = ML::QwenImage21::Studio::SceneMemory

private def with_observations(codec, &)
  dir = File.tempname("observation-bank")
  root = File.join(dir, codec)
  Dir.mkdir_p(root)
  stride = codec == "qwen" ? 256 : 512
  %w[ninja box background].each_with_index do |key, index|
    grid = key == "background" ? 32 : 12
    z = Bytes.new(grid * grid * stride, (index + 1).to_u8)
    (grid * grid).times { |i| z[i * stride] = (i % 251).to_u8 }
    File.write(File.join(root, "#{key}.f32"), z)
    if key != "background"
      File.write(File.join(root, "#{key}-context.f32"), Bytes.new(400 * stride, (index + 7).to_u8))
    end
    side = grid * 16
    ML::PNG.write(File.join(root, "#{key}.png"), Array(UInt8).new(side * side * 3, 42_u8), side, side)
  end
  yield dir, stride
ensure
  FileUtils.rm_rf(dir) if dir
end

private def memory_pose(nx = 0, ny = 0, nz = 1, bx = 20, by = 20, bz = 2)
  JSON.parse({ninja: {x: nx, y: ny, z: nz}, box: {x: bx, y: by, z: bz}}.to_json).as_h
end

describe ObservationBank do
  %w[qwen ideogram].each do |codec|
    it "keeps #{codec} observations independent of placement, partial overlap and mutated exports" do
      with_observations(codec) do |dir, stride|
        bank = ObservationBank.load(dir, codec)
        pose = memory_pose(8, 9, 2, 10, 11, 1)
        scene = bank.compose(pose, contextual: false)
        scene.size.should eq(32 * 32 * stride)
        memory = %w[background ninja box].map { |k| bank.asset("#{k}.f32") }
        32.times do |y|
          32.times do |x|
            id, token = if x.in?(8..19) && y.in?(9..20)
                          {1, (y - 9) * 12 + x - 8}
                        elsif x.in?(10..21) && y.in?(11..22)
                          {2, (y - 11) * 12 + x - 10}
                        else
                          {0, y * 32 + x}
                        end
            scene[(y * 32 + x) * stride, stride].should eq(memory[id][token * stride, stride])
          end
        end
        memory.each(&.fill(0_u8))
        bank.compose(pose, contextual: false).should eq(scene)
        scene.fill(0_u8)
        bank.compose(pose, contextual: false).should_not eq(scene)
      end
    end

    it "preserves #{codec} owned cells, clips context at the edge and leaves distant cells unchanged" do
      with_observations(codec) do |dir, stride|
        bank = ObservationBank.load(dir, codec)
        scene = bank.compose(memory_pose(0, 0, 1, 10, 3, 2))
        scene[0, stride].should eq(Bytes.new(stride, 7_u8))
        scene[(3 * 32 + 10) * stride, stride].should eq(Bytes.new(stride, 8_u8))
        scene[(3 * 32 + 9) * stride, stride].should eq(Bytes.new(stride, 7_u8))
        scene[(3 * 32 + 22) * stride, stride].should eq(Bytes.new(stride, 8_u8))
        scene[-stride, stride].should eq(bank.asset("background.f32")[-stride, stride])
        scene[(3 * 32 + 23) * stride, stride].should_not eq(Bytes.new(stride, 8_u8))
      end
    end

    it "makes a changed hidden #{codec} object invisible until reveal, even at the canvas edge" do
      with_observations(codec) do |dir, stride|
        before = ObservationBank.load(dir, codec)
        path = File.join(dir, codec, "ninja.f32")
        File.write(path, Bytes.new(144 * stride, 0_u8))
        File.write(File.join(dir, codec, "ninja-context.f32"), Bytes.new(400 * stride, 0_u8))
        after = ObservationBank.load(dir, codec)
        cover = memory_pose(20, 20, 2, 20, 20, 2)
        after.compose(cover).should eq(before.compose(cover))
        after.compose(memory_pose).should_not eq(before.compose(memory_pose))
        before.compose(cover).should_not eq(before.compose(memory_pose(20, 20, 2, 20, 20, 1)))
        after.compose(cover, contextual: false).should eq(before.compose(cover, contextual: false))
        after.compose(memory_pose, contextual: false).should_not eq(before.compose(memory_pose, contextual: false))
        File.write(path, "truncated")
        expect_raises(ArgumentError) { ObservationBank.load(dir, codec) }
        File.write(path, Bytes.new(144 * stride, 255_u8))
        expect_raises(ArgumentError) { ObservationBank.load(dir, codec) }
      end
    end
  end

  it "rejects unknown fields, missing observations, fractional or out-of-range positions and depths" do
    with_observations("qwen") do |dir, _|
      bank = ObservationBank.load(dir, "qwen")
      [memory_pose(-1), memory_pose(0, 21), memory_pose(0, 0, 0), memory_pose(0.5),
       memory_pose.tap { |p| p.delete("box") },
       memory_pose.tap { |p| p["box"].as_h["path"] = JSON::Any.new("/tmp") }].each do |pose|
        expect_raises(ArgumentError) { bank.compose(pose, contextual: false) }
      end
      File.copy(File.join(dir, "qwen/background.png"), File.join(dir, "qwen/box.png"))
      expect_raises(ArgumentError) { ObservationBank.load(dir, "qwen") }
    end
  end
end
