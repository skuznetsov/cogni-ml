require "spec"
require "../benchmarks/image_studio/scene_wrist_flow"
require "../src/ml/models/qwen_image21/transformer"

describe WristFlow do
  it "retains even a one-pixel edit and rejects an incomplete compact target" do
    mask = Bytes.new(256 * 256)
    mask[128 * 256 + 127] = 1_u8
    active = WristFlow.support(mask)
    active.count(true).should eq(1)
    active[8 * 16 + 7].should be_true
    WristFlow.indices(8, active).size.should eq(64)
    active[0] = true
    expect_raises(ArgumentError) { WristFlow.indices(8, active) }
  end

  it "uses identical reference and center RoPE positions when dropping outer queries and keys" do
    mask = [false] + Array.new(64, true) + [false]
    layouts = [16, 8, 6].map do |size|
      ML::GGUF::QwenImage21TransformerCPU.build_layout(
        mask + Array.new(size * size // 4, true),
        [StaticArray[1, 16, 16], StaticArray[1, size, size]], mask.size)
    end
    a, b, c = layouts
    a.positions.first(258).should eq(b.positions.first(258))
    a.positions.first(258).should eq(c.positions.first(258))
    inner = WristFlow.indices(6, Array.new(256, false))
    inner.map { |i| a.positions[258 + i] }.should eq(c.positions.last(36))
    ids = WristFlow.indices(8, Array.new(256, false))
    ids.map { |i| a.positions[258 + i] }.should eq(b.positions.last(64))
  end

  it "follows the same noise path outside the support, then restores clean values exactly" do
    z = Array.new(256 * 64, 1.0_f32)
    noise = Array.new(z.size, -1.0_f32)
    active = Array.new(256, false)
    active[119] = true
    [6, 8, 16].each do |size|
      seen = [] of Float32
      y = WristFlow.run(z, noise, active, size, true, 0.5_f32, 2) do |x, t|
        seen << x.first
        Array.new(x.size, 1.0_f32)
      end
      seen.should eq([0.0_f32, 0.5_f32])
      y[119 * 64].should eq(-0.5_f32)
      y.count(1.0_f32).should eq(255 * 64)
    end
    free = WristFlow.run(z, noise, active, 16, false, 0.5_f32, 1) { |x, _| Array.new(x.size, 1.0_f32) }
    free.first.should eq(-0.5_f32)
  end
end
