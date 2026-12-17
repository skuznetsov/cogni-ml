require "spec"
require "../src/ml/models/ideogram46/metal/vae_decode"
require "../src/ml/metal/process_lease"

describe ML::Ideogram46::Metal::VaeDecode do
  it "restricts scratch reclamation to unmasked 1024-square M2 Max decodes" do
    vae = ML::Ideogram46::Metal::VaeDecode
    vae.reclaim_scratch?(false, "Apple M2 Max", 1024, 1024, "1").should be_true
    vae.reclaim_scratch?(true, "Apple M2 Max", 1024, 1024, "1").should be_false
    vae.reclaim_scratch?(false, "Apple M2 Max", 1024, 1024, nil).should be_true
    vae.reclaim_scratch?(false, "Apple M2 Max", 1024, 1024, "unknown").should be_false
    vae.reclaim_scratch?(true, "Apple M2 Max", 1024, 1024, nil).should be_false
    vae.reclaim_scratch?(false, "Apple M2 Pro", 1024, 1024, nil).should be_false
    vae.reclaim_scratch?(false, "Apple M2 Max", 512, 2048, nil).should be_false
    vae.reclaim_scratch?(false, "Apple M2 Max", 1024, 1024, "0").should be_false
    vae.reclaim_scratch?(false, "Apple M2 Pro", 1024, 1024, "1").should be_false
    vae.reclaim_scratch?(false, "Apple M2 Max", 512, 512, "1").should be_false
    vae.reclaim_scratch?(false, "Apple M2 Max", 512, 2048, "1").should be_false
  end
end

describe ML::Ideogram46::Metal::VaeDecode::Latent do
  it "unpacks patch-major token features into NHWC and restores official latent statistics" do
    latent = Array(Float32).new(ML::Ideogram46::Metal::VaeDecode::LATENT_SIZE, 0.0_f32)
    latent[0] = 1.0_f32
    latent[33 * 128] = 1.0_f32

    unpacked = ML::Ideogram46::Metal::VaeDecode::Latent.unpack(latent)
    channels = ML::Ideogram46::Metal::VaeDecode::LATENT_CHANNELS
    width = ML::Ideogram46::Metal::VaeDecode::TOKEN_GRID * 2
    pixel = ->(y : Int32, x : Int32, channel : Int32) { (y * width + x) * channels + channel }

    unpacked[pixel.call(0, 0, 0)].should eq(ML::Ideogram46::Metal::VaeDecode::Latent.bf16(1.63933691_f32 + 0.01984364_f32))
    unpacked[pixel.call(0, 1, 0)].should eq(ML::Ideogram46::Metal::VaeDecode::Latent.bf16(0.02583857_f32))
    unpacked[pixel.call(1, 0, 0)].should eq(ML::Ideogram46::Metal::VaeDecode::Latent.bf16(0.01924137_f32))
    unpacked[pixel.call(1, 1, 0)].should eq(ML::Ideogram46::Metal::VaeDecode::Latent.bf16(0.02578168_f32))
    unpacked[pixel.call(2, 2, 0)].should eq(ML::Ideogram46::Metal::VaeDecode::Latent.bf16(1.63933691_f32 + 0.01984364_f32))
    unpacked.size.should eq(64 * 64 * 32)
  end

  it "normalizes posterior means and packs 4x4 patches in row-column-channel order" do
    moments = Array(Float32).new(64 * 64 * 64) { |index| index % 64 < 32 ? 0_f32 : 900_f32 }
    moments[(5 * 64 + 6) * 64] = 5_f32
    reference = ML::Ideogram46::Metal::VaeDecode::Latent.pack_reference(moments)
    reference.size.should eq(16 * 16 * 512)
    # Pixel (5,6) is token (1,1), patch (1,2), channel 0. Its
    # normalization slot is (1,0), independent of the reference patch size.
    reference[17 * 512 + 6 * 32].should be_close((5_f32 - 0.01924137_f32) / 1.64710857_f32, 1e-6_f32)
    reference.all? { |value| value.abs < 10_f32 }.should be_true
  end

  it "rejects a latent with the wrong token-major extent" do
    expect_raises(ArgumentError, "token-major [1024,128]") do
      ML::Ideogram46::Metal::VaeDecode::Latent.unpack(Array(Float32).new(128, 0.0_f32))
    end
  end
end

describe ML::Ideogram46::Metal::VaeDecode::Pixels do
  it "clamps and rounds RGB values like the official output conversion" do
    values = [-2.0_f32, -1.0_f32, 0.0_f32, 1.0_f32, 2.0_f32, -1.0_f32]
    ML::Ideogram46::Metal::VaeDecode::Pixels.rgb8(values, height: 1, width: 2)
      .should eq([0_u8, 0_u8, 128_u8, 255_u8, 255_u8, 0_u8])
  end
end

describe ML::Ideogram46::Metal::VaeDecode::Pixels do
  it "writes RGB float data as little-endian values for parity comparison" do
    path = File.tempname("ideogram46-rgb-f32")
    values = [-1.0_f32, 0.0_f32, 1.0_f32]
    begin
      ML::Ideogram46::Metal::VaeDecode::Pixels.write_rgb_f32(path, values, height: 1, width: 1)
      bytes = File.read(path).to_slice
      bytes.should eq(Bytes[0x00, 0x00, 0x80, 0xbf, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3f])
    ensure
      File.delete(path) if File.exists?(path)
    end
  end
end

describe ML::Ideogram46::Metal::VaeDecode::WeightLayout do
  it "keeps ordinary convolution weights rank four" do
    ML::Ideogram46::Metal::VaeDecode::WeightLayout.convolution_shape([512_i64, 32_i64, 3_i64, 3_i64])
      .should eq([512, 32, 3, 3])
    expect_raises(ArgumentError, "rank-two weights require the attention 1x1 path") do
      ML::Ideogram46::Metal::VaeDecode::WeightLayout.convolution_shape([512_i64, 512_i64])
    end
  end

  it "maps an explicitly allowed rank-two attention projection to OIHW 1x1" do
    ML::Ideogram46::Metal::VaeDecode::WeightLayout.convolution_shape([512_i64, 512_i64], linear_1x1: true)
      .should eq([512, 512, 1, 1])
  end
end

describe ML::Ideogram46::Metal::VaeDecode::Pixels do
  it "writes valid RGB PNG chunks with CRCs and a zlib-filtered scanline" do
    path = File.tempname("ideogram46-rgb")
    pixels = [255_u8, 0_u8, 0_u8, 0_u8, 255_u8, 0_u8]
    begin
      ML::Ideogram46::Metal::VaeDecode::Pixels.write_png(path, pixels, height: 1, width: 2)
      png = File.read(path).to_slice
      png[0, 8].should eq(Bytes[137_u8, 80_u8, 78_u8, 71_u8, 13_u8, 10_u8, 26_u8, 10_u8])

      offset = 8
      idat = Bytes.empty
      while offset < png.size
        length = IO::ByteFormat::BigEndian.decode(UInt32, png[offset, 4]).to_i
        kind_bytes = png[offset + 4, 4]
        kind = String.new(kind_bytes)
        data = png[offset + 8, length]
        stored_crc = IO::ByteFormat::BigEndian.decode(UInt32, png[offset + 8 + length, 4])
        expected_crc = Digest::CRC32.update(kind_bytes, Digest::CRC32.initial)
        expected_crc = Digest::CRC32.update(data, expected_crc)
        stored_crc.should eq(expected_crc)

        if kind == "IHDR"
          data.size.should eq(13)
          IO::ByteFormat::BigEndian.decode(UInt32, data[0, 4]).should eq(2_u32)
          IO::ByteFormat::BigEndian.decode(UInt32, data[4, 4]).should eq(1_u32)
          data[8, 5].should eq(Bytes[8_u8, 2_u8, 0_u8, 0_u8, 0_u8])
        elsif kind == "IDAT"
          idat = data
        elsif kind == "IEND"
          data.size.should eq(0)
        end
        offset += length + 12
      end

      decoded = Bytes.new(7)
      reader = Compress::Zlib::Reader.new(IO::Memory.new(idat))
      begin
        reader.read_fully(decoded)
        reader.read_byte.should be_nil
      ensure
        reader.close
      end
      decoded.should eq(Bytes[0_u8, 255_u8, 0_u8, 0_u8, 0_u8, 255_u8, 0_u8])
    ensure
      File.delete(path) if File.exists?(path)
    end
  end
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  describe "Ideogram resident latent unpack" do
    it "matches CPU patch unpack and BF16 rounding bit for bit" do
      lease = ML::Metal::ProcessLease.acquire
      input = nil.as(ML::MetalBuffer?)
      activation = nil.as(ML::Tensor?)
      begin
        values = Array(Float32).new(ML::Ideogram46::Metal::VaeDecode::LATENT_SIZE) do |index|
          ((index % 2001).to_f32 - 1000.0_f32) / 127.0_f32
        end
        input = ML::MetalBuffer.from_array(values)
        activation = ML::Ideogram46::Metal::VaeDecode::Latent.unpack_gpu(input.not_nil!)
        activation.not_nil!.to_cpu!

        expected = ML::Ideogram46::Metal::VaeDecode::Latent.unpack(values)
        actual = activation.not_nil!.cpu_data.not_nil!
        actual.size.should eq(expected.size)
        actual.each_with_index do |value, index|
          value.unsafe_as(UInt32).should eq(expected[index].unsafe_as(UInt32))
        end
      ensure
        input.try(&.release)
        lease.close
      end
    end

    it "rejects non-finite denoiser samples before VAE dispatch returns" do
      lease = ML::Metal::ProcessLease.acquire
      input = nil.as(ML::MetalBuffer?)
      begin
        values = Array(Float32).new(ML::Ideogram46::Metal::VaeDecode::LATENT_SIZE, 0.0_f32)
        values[13] = Float32::NAN
        input = ML::MetalBuffer.from_array(values)
        expect_raises(Exception, "denoiser produced non-finite latents") do
          ML::Ideogram46::Metal::VaeDecode::Latent.unpack_gpu(input.not_nil!)
        end
      ensure
        input.try(&.release)
        lease.close
      end
    end
  end

  describe "Channel-contiguous VAE convolution" do
    it "keeps 1x1 and padded 3x3 outputs bit-identical across split commands" do
      option = "COGNI_IMAGE_VAE_CONV_CONTIGUOUS"
      previous = ENV[option]?
      lease = nil.as(ML::Metal::ProcessLease?)
      begin
        lease = ML::Metal::ProcessLease.acquire
        unless ML::Metal::Device.init! && ML::Metal::Device.instance.name == "Apple M2 Max"
          pending! "Metal convolution A/B requires Apple M2 Max"
          next
        end

        input_shape = ML::Shape.new(1, 7, 9, 3)
        input_values = Array(Float32).new(input_shape.numel) { |i| (i * 23 % 99 - 49) * 0.013_f32 }
        input = ML::Tensor.from_array(input_values, input_shape).to_gpu

        { {64, 3}, {144, 3}, {64, 1}, {144, 1} }.each do |channels, kernel_size|
          output_shape = ML::Shape.new(1, 4, 5, channels)
          weight_shape = ML::Shape.new(channels, 3, kernel_size, kernel_size)
          values = Array(Float32).new(weight_shape.numel) { |i| (i * 17 % 103 - 51) * 0.003_f32 }
          bias_values = Array(Float32).new(channels) { |i| i * 0.011_f32 }
          bias = ML::Tensor.from_array(bias_values, ML::Shape.new(channels)).to_gpu

          outputs = {"0", "1"}.map do |mode|
            ENV[option] = mode
            weight, packed = ML::NN::GPUOps.image_vae_conv2d_weights(values, weight_shape)
            packed.should eq(mode == "1")
            output = ML::Tensor.from_array(Array(Float32).new(output_shape.numel, Float32::NAN), output_shape).to_gpu
            ML::NN::GPUOps.conv2d_forward(input, weight, bias, output,
              stride: 2, padding: kernel_size // 2, rows_per_command: 3, channel_contiguous: packed)
            output.to_cpu!
            pixels = output.cpu_data.not_nil!
            pixels.size.should eq(output_shape.numel)
            pixels.all?(&.finite?).should be_true
            pixels.map { |pixel| pixel.unsafe_as(UInt32) }
          end
          outputs[0].should eq(outputs[1])
        end
      ensure
        if previous
          ENV[option] = previous
        else
          ENV.delete(option)
        end
        lease.try(&.close)
      end
    end

    it "keeps wide MMA bit-identical across output-channel tails and uneven row slices" do
      options = %w(COGNI_IMAGE_VAE_CONV_CONTIGUOUS COGNI_IMAGE_VAE_IMPLICIT_MMA COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE)
      previous = options.map { |option| ENV[option]? }
      lease = ML::Metal::ProcessLease.acquire
      begin
        unless ML::Metal::Device.init! && ML::Metal::Device.instance.name == "Apple M2 Max"
          pending! "Metal convolution A/B requires Apple M2 Max"
          next
        end

        ENV[options[0]] = ENV[options[1]] = "1"
        out_channels = 144
        output_shape = ML::Shape.new(1, 7, 9, out_channels)
        bias_values = Array(Float32).new(out_channels) { |i| i * 0.015_f32 }
        bias = ML::Tensor.from_array(bias_values, ML::Shape.new(out_channels)).to_gpu
        # Cin=32 uses the wide path. Cin=48 needs the original K16 tail.
        {32, 48}.each do |channels|
          input_shape = ML::Shape.new(1, 7, 9, channels)
          input_values = Array(Float32).new(input_shape.numel) { |i| (i * 23 % 101 - 50) * 0.013_f32 }
          input = ML::Tensor.from_array(input_values, input_shape).to_gpu
          weight_shape = ML::Shape.new(out_channels, channels, 3, 3)
          weight_values = Array(Float32).new(weight_shape.numel) { |i| (i * 17 % 113 - 56) * 0.007_f32 }
          weight, packed = ML::NN::GPUOps.image_vae_conv2d_weights(weight_values, weight_shape)
          packed.should be_true

          outputs = {"0", "1"}.map do |mode|
            ENV[options[2]] = mode
            output = ML::Tensor.from_array(Array(Float32).new(output_shape.numel, Float32::NAN), output_shape).to_gpu
            ML::NN::GPUOps.conv2d_forward(input, weight, bias, output,
              rows_per_command: 3, channel_contiguous: packed)
            pixels = output.to_cpu!.cpu_data.not_nil!
            pixels.all?(&.finite?).should be_true
            pixels.map { |pixel| pixel.unsafe_as(UInt32) }
          end
          outputs[1].should eq(outputs[0])
        end
      ensure
        options.zip(previous).each do |option, value|
          if value
            ENV[option] = value
          else
            ENV.delete(option)
          end
        end
        lease.close
      end
    end
  end

  describe "Ideogram 4.6 VAE tiled attention dispatch" do
    it "writes every query row for two batches with a sequence tail and head_dim below group width" do
      lease = nil.as(ML::Metal::ProcessLease?)
      begin
        lease = ML::Metal::ProcessLease.acquire
        unless ML::Metal::Device.init!
          pending! "Metal device unavailable"
          next
        end

        batches = 2
        sequence = 257
        head_dim = 8
        shape = ML::Shape.new([batches, sequence, head_dim])
        values_per_batch = sequence * head_dim
        query = ML::Tensor.from_array(Array(Float32).new(batches * values_per_batch, 0.0_f32), shape).to_gpu
        key = ML::Tensor.from_array(Array(Float32).new(batches * values_per_batch, 0.0_f32), shape).to_gpu
        value = ML::Tensor.from_array(Array(Float32).new(batches * values_per_batch) do |index|
          index < values_per_batch ? 2.0_f32 : -3.0_f32
        end, shape).to_gpu
        output = ML::Tensor.from_array(Array(Float32).new(batches * values_per_batch, 12345.0_f32), shape).to_gpu

        ML::NN::GPUOps.fused_attention_tiled(query, key, value, output, (1.0_f32 / Math.sqrt(head_dim.to_f32)).to_f32)
        output.to_cpu!
        actual = output.cpu_data.not_nil!
        actual.size.should eq(batches * values_per_batch)
        actual.each_with_index do |result, index|
          expected = index < values_per_batch ? 2.0_f32 : -3.0_f32
          result.should be_close(expected, 1.0e-4_f32)
        end
      ensure
        lease.try(&.close)
      end
    end
  end

  describe "Ideogram 4.6 VAE SiLU Metal kernel" do
    it "matches eager BF16 sigmoid then multiply rounding, including large finite inputs" do
      lease = nil.as(ML::Metal::ProcessLease?)
      begin
        lease = ML::Metal::ProcessLease.acquire
        unless ML::Metal::Device.init!
          pending! "Metal device unavailable"
          next
        end

        inputs = [-14.75_f32, -3.125_f32, -1.5_f32, 0.5_f32, 1.25_f32, 4.0_f32, 10_000.0_f32, -10_000.0_f32]
        expected_high_bits = [0xb6c3_u32, 0xbe06_u32, 0xbe8c_u32, 0x3e9f_u32, 0x3f79_u32, 0x407b_u32, 0x461c_u32, 0x8000_u32]
        values = ML::Tensor.from_array(inputs, ML::Shape.new([inputs.size])).to_gpu
        source = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/ideogram46/vae_decode.metal") }}
        pipeline = ML::Metal::PipelineCache.get_or_compile("ideogram46_vae_silu", source)

        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(values.buffer.not_nil!, 0, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(inputs.size.to_u32, 1)
          encoder.dispatch_1d(inputs.size, 256)
        end
        values.to_cpu!
        actual = values.cpu_data.not_nil!

        actual.each_with_index do |value, index|
          (value.unsafe_as(UInt32) >> 16).should eq(expected_high_bits[index])
        end
        actual.all?(&.finite?).should be_true
      ensure
        lease.try(&.close)
      end
    end
  end
  describe "Ideogram VAE global-score attention" do
    it "matches full-key tiled attention across query batches" do
      lease = ML::Metal::ProcessLease.acquire
      scratch = nil.as(ML::MetalBuffer?)
      begin
        sequence = 32
        channels = 64
        tensors = Array(ML::Tensor).new(3) do |kind|
          values = Array(Float32).new(sequence * channels) do |index|
            (((index * (kind + 3)) % 97) - 48).to_f32 / 64_f32
          end
          ML::Tensor.from_array(values, ML::Shape.new(1, sequence, channels)).to_gpu
        end
        expected = ML::Tensor.new(1, sequence, channels, device: ML::Tensor::Device::GPU)
        actual = ML::Tensor.new(1, sequence, channels, device: ML::Tensor::Device::GPU)
        scale = 1_f32 / Math.sqrt(channels.to_f32)
        ML::NN::GPUOps.fused_attention_tiled(tensors[0], tensors[1], tensors[2], expected, scale)
        scratch = ML::MetalBuffer.new((16 * sequence * sizeof(Float32)).to_i64)
        source = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/ideogram46/vae_decode.metal") }}
        pipeline = ML::Metal::PipelineCache.get_or_compile("ideogram46_vae_attention_global_scores", source)
        [0, 16].each do |first|
          ML::Metal::Dispatch.execute(pipeline) do |encoder|
            encoder.set_buffer(tensors[0].buffer.not_nil!, 0)
            encoder.set_buffer(tensors[1].buffer.not_nil!, 1)
            encoder.set_buffer(tensors[2].buffer.not_nil!, 2)
            encoder.set_buffer(actual.buffer.not_nil!, 3, ML::Metal::BufferAccess::Write)
            encoder.set_buffer(scratch.not_nil!, 4, ML::Metal::BufferAccess::ReadWrite)
            encoder.set_value(sequence.to_u32, 5)
            encoder.set_value(channels.to_u32, 6)
            encoder.set_value(scale, 7)
            encoder.set_value(first.to_u32, 8)
            encoder.set_threadgroup_memory(256 * sizeof(Float32), 0)
            encoder.dispatch_threadgroups({16, 1, 1}, {256, 1, 1})
          end
        end
        expected.to_cpu!
        actual.to_cpu!
        actual.cpu_data.not_nil!.each_with_index do |value, index|
          value.should be_close(expected.cpu_data.not_nil![index], 1e-5_f32)
        end
      ensure
        scratch.try(&.release)
        lease.close
      end
    end
  end
{% end %}

describe ML::Ideogram46::Metal::VaeDecode::Geometry do
  it "converts image dimensions to the token grid and bounds allocations" do
    geometry = ML::Ideogram46::Metal::VaeDecode::Geometry
    geometry.grid_for_size(512, 512).should eq({32, 32})
    geometry.grid_for_size(1024, 1024).should eq({64, 64})
    geometry.grid_for_size(768, 512).should eq({32, 48})
    expect_raises(ArgumentError) { geometry.grid_for_size(1023, 1024) }
    expect_raises(ArgumentError) { geometry.grid_for_size(1040, 1024) }
    expect_raises(ArgumentError) { geometry.grid_for_size(0, 512) }
  end

  it "unpacks rectangular grids using the supplied row stride" do
    latent = Array(Float32).new(2 * 3 * 128, 0_f32)
    latent[4 * 128] = 1_f32
    unpacked = ML::Ideogram46::Metal::VaeDecode::Latent.unpack(latent, 2, 3)
    # Token (1,1) begins at latent pixel (2,2) in a six-pixel-wide image.
    unpacked[(2 * 6 + 2) * 32].should eq(ML::Ideogram46::Metal::VaeDecode::Latent.bf16(1.63933691_f32 + 0.01984364_f32))
    unpacked.size.should eq(4 * 6 * 32)
    expect_raises(ArgumentError) do
      ML::Ideogram46::Metal::VaeDecode::Latent.unpack(latent, 3, 3)
    end
  end
end
