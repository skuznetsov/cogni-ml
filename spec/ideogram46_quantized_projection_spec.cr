require "spec"
require "../src/ml/models/ideogram46/metal/quantized_weights"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  describe ML::Ideogram46::Metal::QuantizedProjection do
    it "projects packed E4M3FN with BF16 product rounding and partial output tiles" do
      metal = ML::Ideogram46::Metal::QuantizedProjection
      # Values span both signs, subnormals, the maximum finite exponent,
      # and negative zero. The second scale exercises BF16 rounding.
      codes = [0x01_u8, 0x87_u8, 0x08_u8, 0x38_u8, 0xb9_u8, 0x7e_u8, 0xfe_u8, 0x80_u8]
      # torch.float8_e4m3fn -> BF16, multiplied by the BF16 row scale.
      even_weights = [0.00048828125_f32, -0.00341796875_f32, 0.00390625_f32, 0.25_f32,
                      -0.28125_f32, 112.0_f32, -112.0_f32, -0.0_f32]
      odd_weights = [0.000492095947265625_f32, -0.003448486328125_f32, 0.003936767578125_f32, 0.251953125_f32,
                     -0.283203125_f32, 113.0_f32, -113.0_f32, -0.0_f32]
      in_dim = 64
      out_dim = 37
      rows = 33
      scales = Array.new(out_dim) { |o| o.even? ? 0.25_f32 : 0.251_f32 }
      packed = Bytes.new(in_dim * out_dim) do |i|
        row, channel = i.divmod(in_dim)
        codes[(channel + row) % codes.size]
      end
      input = Array.new(rows * in_dim) do |i|
        row, channel = i.divmod(in_dim)
        ((13 * row + channel * 3) % 19 - 9).to_f32 / 16
      end
      output_size = rows * out_dim
      buffers = [] of ML::MetalBuffer
      ML::Metal::Device.init!
      begin
        weights = ML::MetalBuffer.new(packed.size.to_i64)
        buffers << weights
        weights.write_bytes(packed.to_unsafe, packed.size)
        scale_buffer = ML::MetalBuffer.from_array(scales)
        buffers << scale_buffer
        activations = ML::MetalBuffer.from_array(input)
        buffers << activations
        output = ML::MetalBuffer.new(output_size.to_i64 * sizeof(Float32))
        buffers << output
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        metal.encode_fp8(encoder, ML::Ideogram46::Metal::QuantizedProjection::View.new(weights),
          ML::Ideogram46::Metal::QuantizedProjection::View.new(scale_buffer),
          ML::Ideogram46::Metal::QuantizedProjection::View.new(activations),
          ML::Ideogram46::Metal::QuantizedProjection::View.new(output), in_dim, out_dim, rows)
        encoder.end_encoding
        command.commit
        command.wait

        output.read(output_size).each_with_index do |value, i|
          token, channel = i.divmod(out_dim)
          expected = (0...in_dim).sum(0.0_f32) do |k|
            decoded = channel.even? ? even_weights : odd_weights
            input[token * in_dim + k] * decoded[(k + channel) % decoded.size]
          end
          value.should be_close(expected, 0.0001_f32)
        end
      ensure
        buffers.each(&.release)
      end
    end

    it "uses high nibbles first and independently scales each NF4 block" do
      metal = ML::Ideogram46::Metal::QuantizedProjection
      in_dim = 128
      out_dim = 33
      tokens = 35
      codebook = Array.new(16) { |code| (code * code - 128).to_f32 / 128 }
      scales = Array.new(out_dim * 2) { |block| (block % 7 + 1).to_f32 / 8 }
      nibble = ->(row : Int32, k : Int32) { (row * 5 + k * 3) % 16 }
      packed = Bytes.new(in_dim * out_dim // 2) do |i|
        row, k = (i * 2).divmod(in_dim)
        ((nibble.call(row, k) << 4) | nibble.call(row, k + 1)).to_u8
      end
      input = Array.new(tokens * in_dim) do |i|
        token, k = i.divmod(in_dim)
        k == token || k == token + 64 ? 1.0_f32 : 0.0_f32
      end

      ML::Metal::Device.init!
      buffers = [] of ML::MetalBuffer
      begin
        weights = ML::MetalBuffer.new(packed.size.to_i64)
        buffers << weights
        weights.write_bytes(packed.to_unsafe, packed.size)
        [scales, codebook, input].each { |values| buffers << ML::MetalBuffer.from_array(values) }
        output = ML::MetalBuffer.new(tokens.to_i64 * out_dim * sizeof(Float32))
        buffers << output
        w, s, c, x, y = buffers.map { |buffer| ML::Ideogram46::Metal::QuantizedProjection::View.new(buffer) }
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        metal.encode_nf4(encoder, w, s, c, x, y, in_dim, out_dim, tokens)
        encoder.end_encoding
        command.commit
        command.wait

        output.read(tokens * out_dim).each_with_index do |value, i|
          token, row = i.divmod(out_dim)
          expected = 2.times.sum(0.0_f32) do |block|
            product = codebook[nibble.call(row, token + 64 * block)] * scales[2 * row + block]
            bits = product.unsafe_as(UInt32)
            ((bits &+ 0x7fff_u32 &+ ((bits >> 16) & 1_u32)) & 0xffff0000_u32).unsafe_as(Float32)
          end
          value.should eq(expected)
        end
      ensure
        buffers.each(&.release)
      end
    end
  end
{% end %}

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/qwen4/metal/batch_projection"

  if (directory = ENV["IDEOGRAM46_QUANTIZED_PROBE"]?) && (shard = ENV["IDEOGRAM46_QUANTIZED_SHARD"]?)
    describe "Ideogram 4.6 Dev quantized block-0 attention projection" do
      it "matches the CPU oracle and times both GPU projections with resident weights" do
        in_dim = 4608
        nf4 = File.file?(File.join(directory, "codebook.f32"))
        route_name = nf4 ? "nf4" : "fp8"
        scale_bytes = File.size(File.join(directory, "scale.f32"))
        scales_per_out = nf4 ? in_dim // 64 : 1
        out_dim = (scale_bytes // (scales_per_out * sizeof(Float32))).to_i32
        [4608, 13824].should contain(out_dim)
        scale_bytes.should eq(out_dim.to_i64 * scales_per_out * sizeof(Float32))
        input_path = File.join(directory, "input.f32")
        input_bytes = File.size(input_path)
        tokens = (input_bytes // (in_dim * sizeof(Float32))).to_i32
        tokens.should be > 0
        input_bytes.should eq(tokens.to_i64 * in_dim * sizeof(Float32))
        output_elements = tokens * out_dim
        output_bytes = output_elements.to_i64 * sizeof(Float32)
        output_path = File.join(directory, "output.f32")
        File.size(output_path).should eq(output_bytes)
        expected = Array(Float32).new(output_elements, 0.0_f32)
        File.open(output_path) { |io| io.read_fully(Bytes.new(expected.to_unsafe.as(UInt8*), output_bytes.to_i32)) }

        ML::Metal::Device.init!
        buffers = [] of ML::MetalBuffer
        projection = out_dim == 13824 ? "layers.0.attention.qkv" : "layers.0.attention.o"
        packed = ML::Ideogram46::Metal::QuantizedWeights.load(shard, projection, in_dim, out_dim)
        begin
          files = {
            "input.f32"     => input_bytes,
            "expanded.bf16" => in_dim.to_i64 * out_dim * 2,
          }
          views = {} of String => ML::Ideogram46::Metal::QuantizedProjection::View
          files.each do |name, size|
            bytes = Bytes.new(size.to_i32)
            path = File.join(directory, name)
            File.size(path).should eq(size)
            File.open(path) { |io| io.read_fully(bytes) }
            buffer = ML::MetalBuffer.new(size)
            buffers << buffer
            buffer.write_bytes(bytes.to_unsafe, bytes.size)
            views[name] = ML::Ideogram46::Metal::QuantizedProjection::View.new(buffer)
          end
          output = ML::MetalBuffer.new(output_bytes)
          buffers << output
          output_view = ML::Ideogram46::Metal::QuantizedProjection::View.new(output)
          timing = {route_name => [] of Float64, "bf16" => [] of Float64}
          4.times do |sample|
            routes = sample.even? ? {route_name, "bf16"} : {"bf16", route_name}
            routes.each do |route|
              started = Time.instant
              command = ML::Metal::CommandBuffer.new
              encoder = ML::Metal::ComputeEncoder.new(command)
              if route == route_name
                packed.encode(encoder, views["input.f32"], output_view, tokens)
              else
                ML::GGUF::Qwen4::Metal::BatchProjection.encode(encoder, :bf16, views["expanded.bf16"],
                  views["input.f32"], output_view, in_dim, out_dim, tokens).should be_true
              end
              encoder.end_encoding
              command.commit
              command.wait
              elapsed = started.elapsed.total_milliseconds
              if sample == 0
                max_normalized_error = 0.0_f32
                output.read(output_elements).each_with_index do |value, index|
                  raise "Non-finite output at #{index}" unless value.finite?
                  target = expected[index]
                  error = (value - target).abs / (1.0_f32 + target.abs)
                  max_normalized_error = Math.max(max_normalized_error, error)
                end
                max_normalized_error.should be < 0.0002_f32
                puts "#{route} max_normalized_error=#{max_normalized_error}"
              else
                timing[route] << elapsed
              end
            end
          end
          timing.each { |route, samples| puts "#{route} tokens=#{tokens} outputs=#{out_dim} elapsed_ms=#{samples} median_ms=#{samples.sort[1]}" }

          bf16 = ML::MetalBuffer.new(output_elements.to_i64 * sizeof(UInt16))
          buffers << bf16
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          packed.encode(encoder, views["input.f32"], ML::Ideogram46::Metal::QuantizedProjection::View.new(bf16),
            tokens, bf16_output: true)
          encoder.end_encoding
          command.commit
          command.wait
          words = Slice(UInt16).new(bf16.contents.as(UInt16*), output_elements, read_only: true)
          max_normalized_error = 0.0_f32
          words.each_with_index do |word, index|
            value = (word.to_u32 << 16).unsafe_as(Float32)
            raise "Non-finite BF16 output at #{index}" unless value.finite?
            target = expected[index]
            error = (value - target).abs / (1.0_f32 + target.abs)
            max_normalized_error = Math.max(max_normalized_error, error)
          end
          max_normalized_error.should be < 0.004_f32
          puts "#{route_name} bf16_output_max_normalized_error=#{max_normalized_error}"
        ensure
          buffers.each(&.release)
          packed.release
        end
      end
    end
  end
{% end %}
