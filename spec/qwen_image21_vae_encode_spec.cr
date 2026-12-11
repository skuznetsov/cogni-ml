require "spec"
require "../src/ml/models/qwen_image21/metal/vae_encode"

alias QwenVaeEncode = ML::QwenImage21::Metal::VaeEncode

describe "Qwen-Image 2.1 VAE encoder input contract" do
  it "normalizes all four RGBA byte channels to float32 [-1, 1] in HWC order" do
    input = [0_u8, 64_u8, 127_u8, 255_u8, 255_u8, 127_u8, 64_u8, 0_u8]
    normalized = QwenVaeEncode::Input.normalized_rgba8(input, 1, 2)

    normalized.size.should eq(8)
    normalized[0].should eq(-1.0_f32)
    normalized[1].should be_close((64.0_f32 / 255.0_f32) * 2.0_f32 - 1.0_f32, 1.0e-7_f32)
    normalized[2].should be_close((127.0_f32 / 255.0_f32) * 2.0_f32 - 1.0_f32, 1.0e-7_f32)
    normalized[3].should eq(1.0_f32)
    normalized[4].should eq(1.0_f32)
  end

  it "averages the spatial groups selected by the official residual shortcut layout" do
    # NHWC [1,2,2,2]: channel 0 is 1..4; channel 1 is 11..14.
    input = [1.0_f32, 11.0_f32, 2.0_f32, 12.0_f32,
             3.0_f32, 13.0_f32, 4.0_f32, 14.0_f32]
    output = QwenVaeEncode::AvgDown3D.reduce(input, 2, 2, 2, 2, 1, 2)

    output.should eq([2.5_f32, 12.5_f32])
  end

  it "preserves left-padded single-frame temporal groups in the residual shortcut" do
    # The official reshape groups (temporal, y, x) after prepending one zero
    # frame. For 2 -> 4 channels, the t=0 groups are zero and t=1 groups pass
    # through as a 2x2 spatial mean.
    input = [1.0_f32, 11.0_f32, 2.0_f32, 12.0_f32,
             3.0_f32, 13.0_f32, 4.0_f32, 14.0_f32]
    output = QwenVaeEncode::AvgDown3D.reduce(input, 2, 2, 2, 4, 2, 2)

    output.should eq([0.0_f32, 2.5_f32, 0.0_f32, 12.5_f32])
  end

  it "rejects incompatible shortcut geometry and malformed RGBA input" do
    expect_raises(ArgumentError, /RGBA/) do
      QwenVaeEncode::Input.normalized_rgba8([1_u8, 2_u8, 3_u8], 1, 1)
    end
    expect_raises(ArgumentError, /channel geometry/) do
      QwenVaeEncode::AvgDown3D.reduce([0.0_f32] * 8, 2, 2, 2, 3, 2, 2)
    end
  end
end
