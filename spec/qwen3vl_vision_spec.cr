require "./spec_helper"
require "../src/ml/models/qwen3vl/vision"

describe ML::GGUF::Qwen3VLVision do
  it "computes processor grids without materializing patch floats" do
    vision = ML::GGUF::Qwen3VLVision
    vision.grid_for_geometry(512, 512).should eq({32, 32, 256})
    vision.grid_for_geometry(512, 256).should eq({16, 32, 128})
    expect_raises(ArgumentError, /row limit/) { vision.grid_for_geometry(1024, 1024) }
    vision.grid_for_geometry(1024, 1024, max_image_slots: 1024_i64).should eq({64, 64, 1024})
    expect_raises(ArgumentError, /row limit/) { vision.grid_for_geometry(1056, 1024, max_image_slots: 1024_i64) }
    expect_raises(ArgumentError, /32-aligned/) { vision.grid_for_geometry(513, 512) }
    expect_raises(ArgumentError, /row limit/) { vision.grid_for_geometry(2048, 2048) }
  end

  it "white-composites RGBA and emits processor-ordered normalized patches" do
    width = 512
    height = 512
    rgba = Bytes.new(width * height * 4, 0_u8)
    rgba[0] = 128_u8
    rgba[1] = 0_u8
    rgba[2] = 255_u8
    rgba[3] = 128_u8

    pixels = ML::GGUF::Qwen3VLVision.prepare_rgba(rgba, width, height)
    {pixels.width, pixels.height, pixels.grid_height, pixels.grid_width}.should eq({512, 512, 32, 32})
    pixels.spatial_positions[0, 5].should eq([{0, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 2}])
    pixels.patches.size.should eq(1024 * ML::GGUF::Qwen3VLVisionWeights::PATCH_INPUT_SIZE)

    # PIL's white paste for the semi-transparent first pixel gives (191,127,255).
    pixels.patches[0].should eq((191.0_f32 - 127.5_f32) / 127.5_f32)
    pixels.patches[256].should eq((191.0_f32 - 127.5_f32) / 127.5_f32)
    pixels.patches[512].should eq((127.0_f32 - 127.5_f32) / 127.5_f32)
    pixels.patches[768].should eq((127.0_f32 - 127.5_f32) / 127.5_f32)
    pixels.patches[1024].should eq(1.0_f32)
    pixels.patches[ML::GGUF::Qwen3VLVisionWeights::PATCH_INPUT_SIZE].should eq(1.0_f32)
  end

  it "rejects inputs that would need processor resizing" do
    expect_raises(ArgumentError, /32-aligned/) do
      ML::GGUF::Qwen3VLVision.prepare_rgba(Bytes.new(513 * 512 * 4, 255_u8), 513, 512)
    end

    expect_raises(ArgumentError, /between/) do
      ML::GGUF::Qwen3VLVision.prepare_rgba(Bytes.new(32 * 32 * 4, 255_u8), 32, 32)
    end
  end

  it "rejects image grids that exceed the edit encoder row limit" do
    expect_raises(ArgumentError, /row limit/) do
      ML::GGUF::Qwen3VLVision.prepare_rgba(Bytes.new(2048 * 2048 * 4, 255_u8), 2048, 2048)
    end
  end
end
