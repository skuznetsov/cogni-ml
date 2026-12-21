require "./spec_helper"
require "../src/ml/models/qwen4/vision_weights"

describe ML::GGUF::Qwen4VisionWeights do
  it "converts MLX patch channels to the shared convolution layout" do
    plane = 2 * 16 * 16
    raw = Array(Float32).new(1152 * plane * 3) { |i| i.to_f32 }
    result = ML::GGUF::Qwen4VisionWeights.canonical_patch_weights(raw)
    [0, 1, 1151].each do |out_channel|
      3.times do |channel|
        [0, 15, 255, 256, 511].each do |pixel|
          result[(out_channel * 3 + channel) * plane + pixel].should eq(
            raw[(out_channel * plane + pixel) * 3 + channel])
        end
      end
    end
    expect_raises(ArgumentError, /patch size/) do
      ML::GGUF::Qwen4VisionWeights.canonical_patch_weights([0_f32])
    end
  end

  it "declares exactly the non-DeepStack vision tensors" do
    shapes = ML::GGUF::Qwen4VisionWeights.required_tensor_shapes
    shapes.size.should eq(9 + 27 * 12)
    shapes["vision_tower.patch_embed.proj.weight"].should eq([1152, 2, 16, 16, 3])
    shapes["vision_tower.merger.linear_fc2.weight"].should eq([2048, 4608])
    shapes.has_key?("vision_tower.blocks.27.norm1.weight").should be_false
    shapes.keys.any?(&.includes?("deepstack")).should be_false
  end
end

describe ML::GGUF::SafetensorsFile do
  it "accepts mixed packed metadata without interpreting integers as floats" do
    path = File.join(Dir.tempdir, "qwen4-vision-mixed-#{Process.pid}-#{Random.rand(1_000_000_000)}.safetensors")
    header = %({"packed":{"dtype":"U32","shape":[1],"data_offsets":[0,4]},"index":{"dtype":"I64","shape":[1],"data_offsets":[4,12]},"vision_tower.weight":{"dtype":"BF16","shape":[1],"data_offsets":[12,14]}})
    File.open(path, "wb") do |io|
      io.write_bytes(header.bytesize.to_u64, IO::ByteFormat::LittleEndian)
      io << header
      io.write(Bytes.new(14, 0_u8))
    end
    begin
      expect_raises(Exception, /unsupported dtype "U32"/) { ML::GGUF::SafetensorsFile.new(path) }
      file = ML::GGUF::SafetensorsFile.new(path, tensor_prefix: "vision_tower.")
      begin
        file.tensor("packed").should be_nil
        file.tensor("index").should be_nil
        file.read_tensor_f32(file.tensor("vision_tower.weight").not_nil!).should eq([0_f32])
      ensure
        file.close
      end
    ensure
      File.delete?(path)
    end
  end
end
