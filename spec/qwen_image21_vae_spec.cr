require "spec"
require "../src/ml/models/qwen_image21/metal/vae_decode"

alias QwenVaeContract = ML::QwenImage21::Metal::VaeDecode

private def write_qwen_latent_bundle(height : Int32, width : Int32, values : Array(Float32)) : {String, String}
  root = File.tempname("qwen-image21-vae", "")
  Dir.mkdir(root)
  payload_name = "latents.bin"
  payload_path = File.join(root, payload_name)
  File.open(payload_path, "wb") do |file|
    values.each { |value| file.write_bytes(value, IO::ByteFormat::LittleEndian) }
  end
  manifest_path = File.join(root, "latents.json")
  File.write(manifest_path, JSON.build do |json|
    json.object do
      json.field "format", QwenVaeContract::FORMAT
      json.field "model_id", QwenVaeContract::MODEL_ID
      json.field "layout", "tokens_hwc"
      json.field "channels", QwenVaeContract::CHANNELS
      json.field "latent_height", height
      json.field "latent_width", width
      json.field "image_height", height * QwenVaeContract::SPATIAL_SCALE
      json.field "image_width", width * QwenVaeContract::SPATIAL_SCALE
      json.field "dtype", "float32-le"
      json.field "scaling", "diffusers_normalized"
      json.field "payload", payload_name
      json.field "payload_bytes", values.size * sizeof(Float32)
    end
  end)
  {root, manifest_path}
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  describe "Metal VAE latent handoff" do
    it "restores HWC channel statistics with the CPU rounding order" do
      ML::Metal::Device.init!.should be_true
      channels = QwenVaeContract::CHANNELS
      values = Array(Float32).new(2 * 4 * channels) { |index| (index - 229).to_f32 / 131.0_f32 }
      means = Array(Float32).new(channels) { |index| (index - 3).to_f32 / 53.0_f32 }
      stds = Array(Float32).new(channels) { |index| (index + 11).to_f32 / 71.0_f32 }
      # These operands yield a nonzero residual if the multiply-add fuses.
      values[0] = 0x3f800001_u32.unsafe_as(Float32)
      stds[0] = values[0]
      means[0] = 0xbf800002_u32.unsafe_as(Float32)
      expected = QwenVaeContract::Latent.prepare(values, 2, 4, means, stds)
      expected[0].unsafe_as(UInt32).should eq(0_u32)
      upload = ML::MetalBuffer.from_array(values)
      resident = ML::MetalBuffer.new(upload.size, ML::StorageMode::Private)
      begin
        ML::Metal::Dispatch.execute_blit do |encoder|
          encoder.copy_buffer(upload, 0, resident, 0, upload.size.to_i)
        end
        actual = QwenVaeContract::Kernels.denormalize_latents(resident, 2, 4, means, stds)
        actual.to_cpu!
        actual.cpu_data.not_nil!.map { |value| value.unsafe_as(UInt32) }.should eq(
          expected.map { |value| value.unsafe_as(UInt32) }
        )
      ensure
        resident.release
        upload.release
      end
    end
  end

  describe "Metal VAE convolution command partitioning" do
    it "keeps padded convolution and fused ReLU bit-identical across a short final row chunk" do
      ML::Metal::Device.init!.should be_true
      input_shape = ML::Shape.new(2, 5, 7, 3)
      output_shape = ML::Shape.new(2, 5, 7, 4)
      input = ML::Tensor.from_array(Array(Float32).new(2 * 5 * 7 * 3) { |i| (i % 23 - 11).to_f32 / 17 }, input_shape).to_gpu
      weights = ML::Tensor.from_array(Array(Float32).new(4 * 3 * 3 * 3) { |i| (i % 19 - 9).to_f32 / 11 }, ML::Shape.new(4, 3, 3, 3)).to_gpu

      {false, true}.each do |relu|
        expected = ML::Tensor.new(output_shape, device: ML::Tensor::Device::GPU)
        actual = ML::Tensor.new(output_shape, device: ML::Tensor::Device::GPU)
        ML::NN::GPUOps.conv2d_forward(input, weights, nil, expected, fuse_relu: relu)
        ML::NN::GPUOps.conv2d_forward(input, weights, nil, actual, fuse_relu: relu, rows_per_command: 2)
        expected.to_cpu!
        actual.to_cpu!
        expected_data = expected.cpu_data.not_nil!
        expected_data.any? { |value| value != 0 }.should be_true
        actual.cpu_data.not_nil!.to_unsafe.as(UInt32*).to_slice(expected_data.size).should eq(
          expected_data.to_unsafe.as(UInt32*).to_slice(expected_data.size)
        )
      end
    end
  end
{% end %}

private def remove_qwen_temp_dir(root : String) : Nil
  Dir.glob(File.join(root, "*")).each { |path| File.delete?(path) }
  Dir.delete?(root)
end

describe "Qwen-Image 2.1 VAE latent contract" do
  it "loads the exact HWC little-endian payload and validates its manifest" do
    values = Array(Float32).new(2 * 2 * QwenVaeContract::CHANNELS) { |index| index.to_f32 / 16.0_f32 }
    root, manifest_path = write_qwen_latent_bundle(2, 2, values)
    begin
      bundle = QwenVaeContract::LatentBundle.load(manifest_path)
      bundle.latent_height.should eq(2)
      bundle.latent_width.should eq(2)
      bundle.values.should eq(values)

      manifest = File.read(manifest_path).gsub("\"layout\":\"tokens_hwc\"", "\"layout\":\"tokens_chw\"")
      File.write(manifest_path, manifest)
      expect_raises(ArgumentError, /layout/) do
        QwenVaeContract::LatentBundle.load(manifest_path)
      end
    ensure
      remove_qwen_temp_dir(root)
    end
  end

  it "rejects non-finite latent payload values before VAE use" do
    values = Array(Float32).new(2 * 2 * QwenVaeContract::CHANNELS, 0.0_f32)
    values[17] = Float32::INFINITY
    root, manifest_path = write_qwen_latent_bundle(2, 2, values)
    begin
      expect_raises(ArgumentError, /NaN or infinity/) do
        QwenVaeContract::LatentBundle.load(manifest_path)
      end
    ensure
      remove_qwen_temp_dir(root)
    end
  end

  it "restores per-channel latent statistics without changing spatial token order" do
    values = Array(Float32).new(2 * QwenVaeContract::CHANNELS) do |index|
      (index % QwenVaeContract::CHANNELS).to_f32
    end
    means = Array(Float32).new(QwenVaeContract::CHANNELS) { |channel| channel.to_f32 }
    stds = Array(Float32).new(QwenVaeContract::CHANNELS) { |channel| (channel + 1).to_f32 }
    prepared = QwenVaeContract::Latent.prepare(values, 1, 2, means, stds)

    prepared[0].should eq(0.0_f32)
    prepared[1].should eq(3.0_f32)
    prepared[QwenVaeContract::CHANNELS].should eq(0.0_f32)
    prepared[QwenVaeContract::CHANNELS + 1].should eq(3.0_f32)
    prepared[QwenVaeContract::CHANNELS + 63].should eq(63.0_f32 * 64.0_f32 + 63.0_f32)
  end
end

describe "Qwen-Image 2.1 VAE output contract" do
  it "uses ties-to-even RGBA conversion and preserves all four output channels" do
    values = [
      0.0_f32, -1.0_f32, 1.0_f32, -0.5_f32,
      0.5_f32, 2.0_f32, -2.0_f32, -1.0_f32,
    ]
    QwenVaeContract::Pixels.rgba8(values, 1, 2).should eq([
      128_u8, 0_u8, 255_u8, 64_u8,
      191_u8, 255_u8, 0_u8, 0_u8,
    ])
  end

  it "writes raw decoder floats in little-endian NHWC RGBA order" do
    path = File.tempname("qwen-image21-rgba", ".f32")
    values = [1.0_f32, -2.0_f32, 0.5_f32, -0.0_f32]
    begin
      QwenVaeContract::Pixels.write_rgba_f32(path, values, 1, 1)
      File.read(path).to_slice.should eq(Bytes[
        0x00_u8, 0x00_u8, 0x80_u8, 0x3f_u8,
        0x00_u8, 0x00_u8, 0x00_u8, 0xc0_u8,
        0x00_u8, 0x00_u8, 0x00_u8, 0x3f_u8,
        0x00_u8, 0x00_u8, 0x00_u8, 0x80_u8,
      ])
    ensure
      File.delete?(path)
    end
  end

  it "shares the duplicate-upsample repeat geometry between CPU contract and Metal dispatch" do
    QwenVaeContract::Pixels.duplicate_upsample_repeats(1152, 1152, 2).should eq(8)
    QwenVaeContract::Pixels.duplicate_upsample_repeats(1152, 576, 2).should eq(4)
    QwenVaeContract::Pixels.duplicate_upsample_repeats(576, 288, 1).should eq(2)
    QwenVaeContract::Pixels.duplicate_upsample_repeats(288, 144, 1).should eq(2)

    {0, 17, 1151}.each do |channel|
      2.times do |sub_y|
        2.times do |sub_x|
          QwenVaeContract::Pixels.duplicate_upsample_source_channel(1152, 1152, channel, sub_y, sub_x, 2).should eq(channel)
          QwenVaeContract::Pixels.duplicate_upsample_source_channel(1152, 576, channel // 2, sub_y, sub_x, 2).should eq(channel | 1)
        end
      end
    end

    QwenVaeContract::Pixels.duplicate_upsample_source_channel(576, 288, 0, 0, 0, 1).should eq(0)
    QwenVaeContract::Pixels.duplicate_upsample_source_channel(576, 288, 0, 0, 1, 1).should eq(0)
    QwenVaeContract::Pixels.duplicate_upsample_source_channel(576, 288, 0, 1, 0, 1).should eq(1)
    QwenVaeContract::Pixels.duplicate_upsample_source_channel(576, 288, 0, 1, 1, 1).should eq(1)
    expect_raises(ArgumentError, /channel geometry/) do
      QwenVaeContract::Pixels.duplicate_upsample_repeats(7, 3, 2)
    end
  end

  it "rejects attention sequences whose score and reduction storage exceed 32 KiB" do
    QwenVaeContract::AttentionMemory.threadgroup_bytes(1024).should eq(5_120)
    QwenVaeContract::AttentionMemory.supported?(1024).should be_true
    QwenVaeContract::AttentionMemory.threadgroup_bytes(7_936).should eq(32_768)
    QwenVaeContract::AttentionMemory.supported?(7_936).should be_true
    QwenVaeContract::AttentionMemory.supported?(7_937).should be_false
    QwenVaeContract::AttentionMemory.supported?(65_536).should be_false
    expect_raises(ArgumentError, /threadgroup memory/) do
      QwenVaeContract::AttentionMemory.ensure_supported!(7_937)
    end
  end
end
