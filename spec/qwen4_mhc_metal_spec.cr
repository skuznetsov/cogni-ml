require "spec"
require "../src/ml/models/qwen4/mixing"
require "../src/ml/models/qwen4/metal/mhc"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private MHC_TEST_NORM_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/qwen4/mhc.metal") }}
  private MHC_TEST_DENSE_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/shared/gemm_q56k.metal") }}

  private class MhcMetalSpecWeights
    alias View = ML::GGUF::Qwen4::Metal::ExpertProjection::View

    @encoder : ML::Metal::ComputeEncoder
    @vectors : Hash(String, View)
    @projections : Hash(String, View)

    def initialize(@encoder, @vectors, @projections)
    end

    def vector(suffix : String) : View
      @vectors[suffix]
    end

    # The projection provider is bound to the same encoder used by Mhc.
    def project(suffix : String, input : View, output : View, in_dim : Int32, out_dim : Int32) : Nil
      weights = @projections[suffix]
      pipeline = ML::Metal::PipelineCache.get_or_compile("simd_mv_f32_f32", MHC_TEST_DENSE_SOURCE)
      @encoder.set_pipeline(pipeline)
      @encoder.set_buffer(weights.buffer, 0, offset: weights.offset)
      @encoder.set_buffer(input.buffer, 1, offset: input.offset)
      @encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
      @encoder.set_value(in_dim.to_u32, 3)
      @encoder.set_value(out_dim.to_u32, 4)
      @encoder.set_value(1_u32, 5)
      @encoder.dispatch_threadgroups({(out_dim - 1) // 4 + 1, 1, 1}, {128, 1, 1})
    end
  end

  describe ML::GGUF::Qwen4::Metal::Mhc do
    it "matches the CPU merged projection and combine at model width for signed, zero, and large finite values" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal unavailable"
        next
      end

      count = 4
      width = 2048
      rank = 3
      epsilon = 1.0e-6_f32
      signed = [
        [0.5_f32, -0.25_f32, 0.75_f32, -1.0_f32, 1.25_f32, 0.2_f32, -0.4_f32, 0.8_f32],
        [-0.8_f32, 0.6_f32, 0.1_f32, 0.9_f32, -0.3_f32, 0.2_f32, 0.5_f32, -0.7_f32],
        [0.1_f32, 0.3_f32, -0.5_f32, 0.7_f32, -0.9_f32, 0.4_f32, 0.6_f32, -0.2_f32],
      ]
      streams = [Array.new(width) { |i| i.even? ? 1.0e20_f32 : -1.0e20_f32 }]
      signed.each { |pattern| streams << Array.new(width) { |i| pattern[i % pattern.size] } }
      gamma = Array.new(count) { |stream| Array.new(width) { |channel| 0.8_f32 + stream * 0.03_f32 + channel * 0.01_f32 } }
      down_inject = Array.new(rank + count) do |row|
        Array.new(count * width) do |column|
          if row < rank
            (((row * 7 + column * 5) % 17) - 8).to_f32 * 0.035_f32
          else
            case row - rank
            when 0 then column == 0 ? 4.0_f32 : 0.0_f32
            when 1 then column == 0 ? -4.0_f32 : 0.0_f32
            when 2 then 0.0_f32
            else column == width ? 4.0_f32 : 0.0_f32
            end
          end
        end
      end
      up = Array.new(count * width) do |row|
        Array.new(rank) { |column| (((row * 3 + column * 5) % 11) - 5).to_f32 * 0.06_f32 }
      end
      flat_streams = streams.flatten
      flat_gamma = gamma.flatten
      flat_down_inject = down_inject.flatten
      flat_up = up.flatten
      cpu = ML::GGUF::Qwen4::Mixing.mhc_pre_merged(
        streams, gamma,
        ->(input : Array(Float32)) { down_inject.map { |row| row.zip(input).sum { |weight, value| weight * value } }.flatten },
        ->(input : Array(Float32)) { up.map { |row| row.zip(input).sum { |weight, value| weight * value } }.flatten },
        rank, epsilon
      )

      gamma_buffer = ML::MetalBuffer.from_array(flat_gamma)
      down_buffer = ML::MetalBuffer.from_array(flat_down_inject)
      up_buffer = ML::MetalBuffer.from_array(flat_up)
      stream_buffer = ML::MetalBuffer.from_array(flat_streams)
      mixed_buffer = ML::MetalBuffer.new(width.to_i64 * sizeof(Float32))
      inject_buffer = ML::MetalBuffer.new(count.to_i64 * sizeof(Float32))
      workspace_buffer = ML::MetalBuffer.new((2 * count * width + rank + count).to_i64 * sizeof(Float32))
      block = Array.new(width) { |i| (i.to_f32 - 3.0_f32) * 0.2_f32 }
      block_buffer = ML::MetalBuffer.from_array(block)
      output_buffer = ML::MetalBuffer.new(count.to_i64 * width * sizeof(Float32))

      begin
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          weights = MhcMetalSpecWeights.new(encoder,
            {"hc_attn_norm.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(gamma_buffer)},
            {"hc_attn_down_inject.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(down_buffer),
             "hc_attn_up.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(up_buffer)})
          mhc = ML::GGUF::Qwen4::Metal::Mhc.new(width, count, rank, epsilon)
          mhc.encode_pre(encoder, weights, "hc_attn",
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(stream_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(mixed_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(inject_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(workspace_buffer))
          mhc.encode_combine(encoder,
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(stream_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(block_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(inject_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(output_buffer))
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait

        mixed_buffer.read(width).zip(cpu.mixed).each { |got, want| got.should be_close(want, 2.0e-4) }
        inject = inject_buffer.read(count)
        inject.zip(cpu.inject).each { |got, want| got.should be_close(want, 2.0e-4) }
        inject[0].should be > 0.0_f32
        inject[1].should be < 0.0_f32
        inject[2].should eq(0.0_f32)
        expected_combined = ML::GGUF::Qwen4::Mixing.mhc_combine(streams, block, cpu.inject).flatten
        output_buffer.read(count * width).zip(expected_combined).each do |got, want|
          got.should be_close(want, 2.0e-4)
        end
      ensure
        output_buffer.release
        block_buffer.release
        workspace_buffer.release
        inject_buffer.release
        mixed_buffer.release
        stream_buffer.release
        up_buffer.release
        down_buffer.release
        gamma_buffer.release
      end
    ensure
      lease.try &.close
    end

    it "preserves W2 down and injection outputs when either row triggers the scaled norm" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal unavailable"
        next
      end

      width, channels, rank, streams = 2048, 8192, 256, 4
      epsilon = 1.0e-6_f32
      sentinel = -Float32::MAX
      packed = Bytes.new((rank + streams) * (channels // 32) * 34) do |i|
        case i % 34
        when 0 then 0_u8
        when 1 then 0x14_u8 # FP16 scale 2^-10 keeps the SiLU output observable.
        else        ((i * 29 + i // 7 * 13 + 17) % 256).to_u8
        end
      end
      weight = ML::MetalBuffer.new(packed.size.to_i64)
      weight.contents.as(UInt8*).copy_from(packed.to_unsafe, packed.size)
      gamma = ML::MetalBuffer.from_array(Array(Float32).new(channels) { |i| 0.5_f32 + (i % 100).to_f32 / 100 })
      sizes = {channels, rank, streams}
      stock = sizes.map { |size| ML::MetalBuffer.new(2_i64 * size * sizeof(Float32)) }
      fused = sizes.map { |size| ML::MetalBuffer.new(2_i64 * size * sizeof(Float32)) }
      view = ->(buffer : ML::MetalBuffer) { MhcMetalSpecWeights::View.new(buffer) }
      normalizer = ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_normalize_2048", MHC_TEST_NORM_SOURCE)

      cases = {
        {1.0_f32, false, 1.0_f32},
        {1.0e19_f32, false, 1.0_f32},
        {1.0e37_f32, false, 0.0_f32},
        {3.0e38_f32, false, 1.0_f32},
        {3.0e38_f32, false, 1.0e-30_f32},
        {3.0e38_f32, true, 1.0e-30_f32},
        {Float32::NAN, true, 1.0_f32},
        {Float32::INFINITY, true, 1.0_f32},
        {Float32::NAN, true, 1.0e-30_f32},
        {Float32::INFINITY, true, 0.0_f32},
      }
      cases.each do |amplitude, outlier, companion|
        2.times do |extreme_slot|
          input = ML::MetalBuffer.from_array(Array(Float32).new(2 * channels) do |i|
            col = i % channels % width
            value = (((i.to_u32 &* 2654435761_u32) >> 16) & 255).to_f32 / 128.0_f32 - 1.0_f32
            if i // channels != extreme_slot
              value * companion
            elsif i % channels // width == 2
              outlier ? (col == 117 ? amplitude : value * 1.0e-30_f32) : value * amplitude
            else
              value
            end
          end)
          begin
            sizes.each_with_index do |size, i|
              {stock[i], fused[i]}.each do |buffer|
                ptr = buffer.contents.as(Float32*)
                (2 * size).times { |j| ptr[j] = sentinel }
              end
            end
            command = ML::Metal::CommandBuffer.new
            encoder = ML::Metal::ComputeEncoder.new(command)
            begin
              encoder.set_pipeline(normalizer)
              encoder.set_buffer(input, 0)
              encoder.set_buffer(gamma, 1)
              encoder.set_buffer(stock[0], 2, ML::Metal::BufferAccess::Write)
              encoder.set_value(width.to_u32, 3)
              encoder.set_value(streams.to_u32, 4)
              encoder.set_value(epsilon, 5)
              encoder.dispatch_threadgroups({1, streams, 2}, {256, 1, 1})
              batch = ML::GGUF::Qwen4::Metal::BatchProjection
              batch.encode_mhc_down_prepared(encoder, view.call(weight), view.call(stock[0]),
                view.call(stock[1]), view.call(stock[2]), 2).should be_true
              batch.encode_mhc_down_prepared(encoder, view.call(weight), view.call(fused[0]),
                view.call(fused[1]), view.call(fused[2]), 2,
                normalization: {view.call(input), view.call(gamma), epsilon}).should be_true
            ensure
              encoder.end_encoding
            end
            command.commit_and_wait

            sizes.each_with_index do |size, i|
              expected = stock[i].read(2 * size)
              actual = fused[i].read(2 * size)
              2.times do |slot|
                peak = max_error = 0.0_f32
                size.times do |row|
                  x, y = expected[slot * size + row], actual[slot * size + row]
                  if !amplitude.finite? && slot == extreme_slot && (i != 0 || row // width == 2)
                    (x.nan? && y.nan?).should be_true
                  else
                    (x.finite? && y.finite? && x != sentinel && y != sentinel).should be_true
                    peak = Math.max(peak, x.abs)
                    max_error = Math.max(max_error, (x - y).abs)
                  end
                end
                if i == 1 && (slot == extreme_slot ? amplitude.finite? : !companion.zero?)
                  active = expected[slot * rank, rank].count { |x| x.abs > 1.0e-3_f32 * peak }
                  active.should be >= 128
                  peak.should be > 1.0e-3_f32 if slot == extreme_slot || companion == 1.0_f32
                end
                max_error.should be <= 1.0e-5_f32 * peak
              end
            end
          ensure
            input.release
          end
        end
      end
    ensure
      stock.try &.each(&.release)
      fused.try &.each(&.release)
      gamma.try &.release
      weight.try &.release
      lease.try &.close
    end

    it "preserves the paired Q6_K up and mix results in both W2 row orders" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal unavailable"
        next
      end

      width, channels, rank, streams = 2048, 8192, 256, 4
      type = ML::GGUF::TensorType::Q6_K
      random = Random.new(409)
      packed = Bytes.new(4 + channels * type.block_bytes)
      channels.times do |row|
        offset = 4 + row * type.block_bytes
        192.times { |i| packed[offset + i] = random.rand(0..255).to_u8 }
        (192...208).each { |i| packed[offset + i] = random.rand(1..23).to_u8 }
        packed[offset + 208] = (row % 8).to_u8
        packed[offset + 209] = 0x16_u8
      end
      weights = ML::MetalBuffer.new(packed.size.to_i64)
      weights.write_bytes(packed.to_unsafe, packed.size)
      view = MhcMetalSpecWeights::View
      weight_view = view.new(weights, 4_i64)
      gate = ML::MetalBuffer.new(2_i64 * channels * sizeof(Float32))
      mix = ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_mix", MHC_TEST_NORM_SOURCE)
      batch = ML::GGUF::Qwen4::Metal::BatchProjection
      guard = 4
      sentinel = 9123.25_f32
      output_offset = (guard * sizeof(Float32)).to_i64
      output_size = 2 * width + 2 * guard
      vectors = [1, 8].map do |salt|
        Array.new(rank) { |i| (Math.sin((i * 17 + salt) * 0.141) * Math.cos(i * 0.951)).to_f32 }
      end
      rows = [21, 31].map do |salt|
        Array.new(channels) { |i| Math.sin((i * 17 + salt) * 0.141).to_f32 }
      end
      rows[0][211] = Float32::NAN
      streams.times { |plane| rows[1][plane * width + 327] = Float32::INFINITY }
      2.times do |order|
        input = ML::MetalBuffer.from_array(vectors.flatten)
        normalized = ML::MetalBuffer.from_array(rows.flatten)
        stock = ML::MetalBuffer.from_array(Array.new(output_size, sentinel))
        fused = ML::MetalBuffer.from_array(Array.new(output_size, sentinel))
        begin
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            batch.encode(encoder, type, weight_view, view.new(input), view.new(gate), rank, channels, 2).should be_true
            encoder.set_pipeline(mix)
            encoder.set_buffer(normalized, 0)
            encoder.set_buffer(gate, 1)
            encoder.set_buffer(stock, 2, ML::Metal::BufferAccess::Write, offset: output_offset)
            encoder.set_value(width.to_u32, 3)
            encoder.set_value(streams.to_u32, 4)
            encoder.dispatch_2d(width, 2, {256, 1})
            batch.encode_mhc_up_mix(encoder, weight_view, view.new(input), view.new(normalized),
              view.new(fused, output_offset, 2_i64 * width * sizeof(Float32))).should be_true
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait

          actual = fused.read(output_size)
          actual.zip(stock.read(output_size)).each do |got, want|
            (got.unsafe_as(UInt32) == want.unsafe_as(UInt32) || (got.nan? && want.nan?)).should be_true
          end
          (actual.first(guard) + actual.last(guard)).should eq(Array.new(2 * guard, sentinel))
          actual[guard + order * width + 211].nan?.should be_true
          actual[guard + (1 - order) * width + 327].should eq(Float32::INFINITY)
          2.times do |slot|
            actual[guard + slot * width, width].count { |x| x.finite? && !x.zero? }.should be > 2000
          end
        ensure
          {input, normalized, stock, fused}.each(&.release)
        end
        vectors.reverse!
        rows.reverse!
      end
    ensure
      gate.try &.release
      weights.try &.release
      lease.try &.close
    end

    it "supports the unmixed output projection and reports checkpoint workspace" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal unavailable"
        next
      end

      width = 264
      count = 4
      rank = 3
      mhc = ML::GGUF::Qwen4::Metal::Mhc.new(width, count, rank, 1.0e-6_f32)
      mhc.workspace_bytes.should eq((2 * count * width + rank + count).to_i64 * sizeof(Float32))
      ML::GGUF::Qwen4::Metal::Mhc.new(2048, 4, 256, 1.0e-6_f32).workspace_bytes.should eq(66_576_i64)

      streams = Array.new(count) { |stream| Array.new(width) { |channel| (stream + channel + 1).to_f32 * 0.1_f32 } }
      gamma = Array.new(count) { Array.new(width, 1.0_f32) }
      down = Array.new(rank) do |row|
        Array.new(count * width) { |column| (((row * 5 + column * 7) % 13) - 6).to_f32 * 0.04_f32 }
      end
      up = Array.new(count * width) do |row|
        Array.new(rank) { |column| (((row * 3 + column * 2) % 9) - 4).to_f32 * 0.08_f32 }
      end
      cpu = ML::GGUF::Qwen4::Mixing.mhc_pre(
        streams, gamma,
        ->(input : Array(Float32)) { down.map { |row| row.zip(input).sum { |weight, value| weight * value } }.flatten },
        ->(input : Array(Float32)) { up.map { |row| row.zip(input).sum { |weight, value| weight * value } }.flatten },
        nil, 1.0e-6_f32
      )
      gamma_buffer = ML::MetalBuffer.from_array(gamma.flatten)
      down_buffer = ML::MetalBuffer.from_array(down.flatten)
      up_buffer = ML::MetalBuffer.from_array(up.flatten)
      stream_buffer = ML::MetalBuffer.from_array(streams.flatten)
      mixed_buffer = ML::MetalBuffer.new(width.to_i64 * sizeof(Float32))
      inject_buffer = ML::MetalBuffer.new(count.to_i64 * sizeof(Float32))
      workspace_buffer = ML::MetalBuffer.new(mhc.workspace_bytes)
      begin
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          weights = MhcMetalSpecWeights.new(encoder,
            {"output_hc_norm.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(gamma_buffer)},
            {"output_hc_down.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(down_buffer),
             "output_hc_up.weight" => ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(up_buffer)})
          mhc.encode_pre(encoder, weights, "output_hc",
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(stream_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(mixed_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(inject_buffer),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(workspace_buffer), merged: false)
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait

        mixed_buffer.read(width).zip(cpu.mixed).each { |got, want| got.should be_close(want, 2.0e-4) }
        inject_buffer.read(count).should eq(Array.new(count, 0.0_f32))
      ensure
        workspace_buffer.release
        inject_buffer.release
        mixed_buffer.release
        stream_buffer.release
        up_buffer.release
        down_buffer.release
        gamma_buffer.release
      end
    ensure
      lease.try &.close
    end
  end
{% end %}
