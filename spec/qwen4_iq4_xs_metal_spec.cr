require "./spec_helper"
require "../src/ml/models/qwen4/metal/expert_projection"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias Qwen4Projection = ML::GGUF::Qwen4::Metal::ExpertProjection

  private def qwen4_expert_fixture(in_dim : Int32, out_dim : Int32, experts : Int32, type : ML::GGUF::TensorType) : Bytes
    block_count = (in_dim // 256) * out_dim * experts
    random = Random.new(317_u64)
    block_bytes = type.block_bytes
    packed = Bytes.new(block_bytes * block_count) { random.rand(256).to_u8 }
    scales = StaticArray[0x1c00_u16, 0xa000_u16, 0x2480_u16, 0x0000_u16]
    block_count.times do |index|
      scale = scales[index % scales.size]
      offset = index * block_bytes
      packed[offset] = (scale & 0xff).to_u8
      packed[offset + 1] = (scale >> 8).to_u8
      if type.q4_k? || type.q5_k?
        minimum = scales[(index + 2) % scales.size]
        packed[offset + 2] = (minimum & 0xff).to_u8
        packed[offset + 3] = (minimum >> 8).to_u8
      end
    end
    packed
  end

  private def qwen4_projection_resources(in_dim : Int32, out_dim : Int32, experts : Int32, input_rows : Int32,
                                         route_ids : Array(UInt32), type : ML::GGUF::TensorType = :iq4_xs, &)
    lease = ML::Metal::ProcessLease.acquire
    begin
      unless ML::Metal::Device.init!
        pending!("Metal device is unavailable")
        return
      end

      packed = qwen4_expert_fixture(in_dim, out_dim, experts, type)
      input_values = Array(Float32).new(input_rows * in_dim) { |i| (((31 * i + i // in_dim) % 79) - 39).to_f32 / 41 }
      output_values = Array(Float32).new(route_ids.size * out_dim + 2, -12345.0_f32)
      weights = ML::MetalBuffer.new(packed.size.to_i64 + 4)
      input = ML::MetalBuffer.new(input_values.size.to_i64 * 4 + 4)
      ids = ML::MetalBuffer.new(route_ids.size.to_i64 * 4 + 4)
      output = ML::MetalBuffer.from_array(output_values)
      weights.contents.as(UInt8*).+(4).copy_from(packed.to_unsafe, packed.size)
      input.contents.as(Float32*).+(1).copy_from(input_values.to_unsafe, input_values.size)
      ids.contents.as(UInt32*).+(1).copy_from(route_ids.to_unsafe, route_ids.size)
      yield weights, input, ids, output, packed, input_values
    ensure
      output.try &.release
      ids.try &.release
      input.try &.release
      weights.try &.release
      lease.close
    end
  end

  private def qwen4_encode(&)
    command = ML::Metal::CommandBuffer.new
    encoder = ML::Metal::ComputeEncoder.new(command)
    begin
      yield encoder
    ensure
      encoder.end_encoding
    end
    command.commit_and_wait
  end

  private def qwen4_encode_swiglu(encoder, gate, up, count)
    source = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/qwen4/moe.metal") }}
    encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_moe_swiglu_inplace", source))
    encoder.set_buffer(gate.buffer, 0, ML::Metal::BufferAccess::ReadWrite, offset: gate.offset)
    encoder.set_buffer(up.buffer, 1, offset: up.offset)
    encoder.set_value(count.to_u32, 2)
    encoder.dispatch_1d(count)
  end

  describe Qwen4Projection do
    it "matches CPU projection at Qwen4 width for one token and eight selected experts" do
      in_dim = 2048
      out_dim = 19
      experts = 256
      route_ids = [255_u32, 1_u32, 7_u32, 128_u32, 42_u32, 0_u32, 13_u32, 254_u32]
      qwen4_projection_resources(in_dim, out_dim, experts, 1, route_ids) do |weights, input, ids, output, packed, input_values|
        layout = Qwen4Projection.new(in_dim, out_dim, experts)
        qwen4_encode do |encoder|
          layout.encode(encoder, Qwen4Projection::View.new(weights, 4_i64), Qwen4Projection::View.new(input, 4_i64),
            Qwen4Projection::View.new(ids, 4_i64), Qwen4Projection::View.new(output, 4_i64), 1, 8)
        end
        qwen4_assert_projection(output, packed, input_values, route_ids, in_dim, out_dim, experts, 8)
      end
    end

    it "preserves route order for token and routed inputs, including repeated and invalid expert IDs" do
      in_dim = 768
      out_dim = 5
      experts = 3
      ids_pattern = [2_u32, 0_u32, 0_u32, 1_u32, 1_u32, UInt32::MAX]
      {2, 3, 128, 129}.each do |tokens|
        routes_per_token = tokens == 2 ? 3 : 2
        route_ids = Array(UInt32).new(tokens * routes_per_token) { |index| ids_pattern[index % ids_pattern.size] }
        {false, true}.each do |per_route|
          input_rows = per_route ? route_ids.size : tokens
          qwen4_projection_resources(in_dim, out_dim, experts, input_rows, route_ids) do |weights, input, ids, output, packed, input_values|
            layout = Qwen4Projection.new(in_dim, out_dim, experts)
            qwen4_encode do |encoder|
              layout.encode(encoder, Qwen4Projection::View.new(weights, 4_i64), Qwen4Projection::View.new(input, 4_i64),
                Qwen4Projection::View.new(ids, 4_i64), Qwen4Projection::View.new(output, 4_i64), tokens, routes_per_token, input_per_route: per_route)
            end
            qwen4_assert_projection(output, packed, input_values, route_ids, in_dim, out_dim, experts, per_route ? 1 : routes_per_token)
          end
        end
      end
    end

    {19, 24}.each do |out_dim|
      it "preserves IQ4_XS paired outputs and conditionally fuses SwiGLU at width #{out_dim}" do
        in_dim = 768
        experts = 3
        route_ids = [2_u32, 0_u32, 2_u32, UInt32::MAX]
        qwen4_projection_resources(in_dim, out_dim, experts, 2, route_ids) do |weights, input, ids, output, packed, _|
          layout = Qwen4Projection.new(in_dim, out_dim, experts)
          up_weights = ML::MetalBuffer.new(packed.size.to_i64 + 4)
          row_count = route_ids.size * out_dim
          paired = ML::MetalBuffer.from_array(Array(Float32).new(2 * row_count + 2, -12345.0_f32))
          begin
            expert_bytes = packed.size // experts
            experts.times do |expert|
              destination = up_weights.contents.as(UInt8*) + 4 + expert * expert_bytes
              destination.copy_from(packed.to_unsafe + (experts - 1 - expert) * expert_bytes, expert_bytes)
            end
            gate = Qwen4Projection::View.new(weights, 4_i64)
            up = Qwen4Projection::View.new(up_weights, 4_i64)
            x = Qwen4Projection::View.new(input, 4_i64)
            i = Qwen4Projection::View.new(ids, 4_i64)
            y = Qwen4Projection::View.new(output, 4_i64)
            gate_result = Qwen4Projection::View.new(paired, 4_i64)
            up_result = Qwen4Projection::View.new(paired, (row_count + 1).to_i64 * sizeof(Float32))
            references = {gate, up}.map do |weight|
              qwen4_encode { |encoder| layout.encode(encoder, weight, x, i, y, 2, 2) }
              output.read(row_count + 2)[1, row_count].map { |value| value.unsafe_as(UInt32) }
            end
            qwen4_encode do |encoder|
              expect_raises(ArgumentError, /overlap/) do
                layout.encode(encoder, gate, x, i, gate_result, 2, 2, paired_projection: {up, gate_result})
              end
              layout.encode(encoder, gate, x, i, gate_result, 2, 2, paired_projection: {up, up_result})
            end
            actual = paired.read(2 * row_count + 2)
            actual.first.should eq(-12345.0_f32)
            actual.last.should eq(-12345.0_f32)
            actual[1, row_count].map { |value| value.unsafe_as(UInt32) }.should eq(references[0])
            actual[row_count + 1, row_count].map { |value| value.unsafe_as(UInt32) }.should eq(references[1])
            output.write(Array(Float32).new(row_count + 2, -12345.0_f32))

            qwen4_encode do |encoder|
              if out_dim % 8 != 0
                expect_raises(ArgumentError, /eight-channel tiles/) do
                  layout.encode(encoder, gate, x, i, y, 2, 2, paired_projection: {up, nil})
                end
              else
                qwen4_encode_swiglu(encoder, gate_result, up_result, row_count)
                layout.encode(encoder, gate, x, i, y, 2, 2, paired_projection: {up, nil})
              end
            end
            if out_dim % 8 == 0
              expected = paired.read(row_count + 1)
              fused = output.read(row_count + 2)
              fused.first.should eq(-12345.0_f32)
              fused.last.should eq(-12345.0_f32)
              fused[1, row_count].each_with_index do |value, index|
                reference = expected[index + 1]
                if reference.nan?
                  value.nan?.should be_true
                else
                  value.unsafe_as(UInt32).should eq(reference.unsafe_as(UInt32))
                end
              end
            end
          ensure
            paired.release
            up_weights.release
          end
        end
      end
    end

    {ML::GGUF::TensorType::Q4_K, ML::GGUF::TensorType::Q5_K}.each do |type|
      it "matches routed #{type} down projection including packed minima" do
        in_dim = 512
        out_dim = type.q4_k? ? 19 : 7
        experts = 9
        ids_pattern = [8_u32, 0_u32, 1_u32, 8_u32, 3_u32, 9_u32]
        routes_per_token = 3
        widths = type.q4_k? ? {2, 15, 16} : {2}
        widths.each do |tokens|
          route_ids = Array(UInt32).new(tokens * routes_per_token) { |index| ids_pattern[index % ids_pattern.size] }
          qwen4_projection_resources(in_dim, out_dim, experts, route_ids.size, route_ids, type) do |weights, input, ids, output, packed, input_values|
            layout = Qwen4Projection.new(in_dim, out_dim, experts, type: type)
            qwen4_encode do |encoder|
              layout.encode(encoder, Qwen4Projection::View.new(weights, 4_i64), Qwen4Projection::View.new(input, 4_i64),
                Qwen4Projection::View.new(ids, 4_i64), Qwen4Projection::View.new(output, 4_i64), tokens, routes_per_token, input_per_route: true)
            end
            qwen4_assert_projection(output, packed, input_values, route_ids, in_dim, out_dim, experts, 1, type)
          end
        end
      end
    end

    it "matches compact Q4_K down projection bitwise at the resident two-block shape" do
      in_dim = 512
      out_dim = 2048
      experts = 3
      type = ML::GGUF::TensorType::Q4_K
      route_ids = [2_u32, 0_u32, UInt32::MAX, 2_u32]
      qwen4_projection_resources(in_dim, out_dim, experts, route_ids.size, route_ids, type) do |weights, input, ids, output, packed, input_values|
        # Combine eight boundary byte patterns across the three metadata words.
        patterns = StaticArray[0x00_u8, 0xff_u8, 0xc0_u8, 0x3f_u8, 0x0f_u8, 0xf0_u8, 0x80_u8, 0x40_u8]
        blocks_per_expert = out_dim * (in_dim // type.block_elements)
        experts.times do |expert|
          512.times do |combination|
            header = (expert * blocks_per_expert + combination) * type.block_bytes + 4
            3.times do |word|
              value = patterns[(combination >> (word * 3)) & 7]
              packed[header + word * 4, 4].fill(value)
            end
          end
        end
        weights.contents.as(UInt8*).+(4).copy_from(packed.to_unsafe, packed.size)

        layout = Qwen4Projection.new(in_dim, out_dim, experts, type: type)
        w = Qwen4Projection::View.new(weights, 4_i64)
        x = Qwen4Projection::View.new(input, 4_i64)
        i = Qwen4Projection::View.new(ids, 4_i64)
        y = Qwen4Projection::View.new(output, 4_i64)
        qwen4_encode do |encoder|
          layout.encode(encoder, w, x, i, y, 2, 2, input_per_route: true, compact_experts: experts)
        end
        output_size = route_ids.size * out_dim + 2
        reference = output.read(output_size).map { |value| value.unsafe_as(UInt32) }
        Slice.new(output.contents.as(Float32*) + 1, output_size - 2).fill(-12345.0_f32)
        qwen4_encode do |encoder|
          layout.encode(encoder, w, x, i, y, 2, 2, input_per_route: true)
        end
        output.read(output_size).map { |value| value.unsafe_as(UInt32) }.should eq(reference)
        qwen4_assert_projection(output, packed, input_values, route_ids, in_dim, out_dim, experts, 1, type)
      end
    end

    it "rejects truncated views, misalignment, and overlapping output before dispatch" do
      qwen4_projection_resources(256, 5, 1, 1, [0_u32]) do |weights, input, ids, output, _, _|
        layout = Qwen4Projection.new(256, 5, 1)
        w = Qwen4Projection::View.new(weights, 4_i64)
        x = Qwen4Projection::View.new(input, 4_i64)
        i = Qwen4Projection::View.new(ids, 4_i64)
        y = Qwen4Projection::View.new(output, 4_i64)
        qwen4_encode do |encoder|
          expect_raises(ArgumentError, /weights/) { layout.encode(encoder, Qwen4Projection::View.new(weights, 12_i64), x, i, y, 1, 1) }
          expect_raises(ArgumentError, /input/) { layout.encode(encoder, w, Qwen4Projection::View.new(input, 2_i64), i, y, 1, 1) }
          expect_raises(ArgumentError, /expert IDs/) { layout.encode(encoder, w, x, Qwen4Projection::View.new(ids, 8_i64), y, 1, 1) }
          expect_raises(ArgumentError, /output/) { layout.encode(encoder, w, x, i, Qwen4Projection::View.new(output, 12_i64), 1, 1) }
          expect_raises(ArgumentError, /overlap/) { layout.encode(encoder, w, x, i, x, 1, 1) }
          expect_raises(ArgumentError, /route count/) { layout.encode(encoder, w, x, i, y, 2049, 1) }
        end
        output.read(7).should eq(Array(Float32).new(7, -12345.0_f32))
      end
    end
  end

  private def qwen4_assert_projection(output : ML::MetalBuffer, packed : Bytes, input : Array(Float32), ids : Array(UInt32),
                                      in_dim : Int32, out_dim : Int32, experts : Int32, routes_per_input : Int32,
                                      type : ML::GGUF::TensorType = :iq4_xs)
    weights = ML::GGUF::Dequant.dequantize(packed, type, in_dim * out_dim * experts)
    actual = output.read(ids.size * out_dim + 2)
    actual.first.should eq(-12345.0_f32)
    actual.last.should eq(-12345.0_f32)

    ids.each_with_index do |expert, route|
      out_dim.times do |row|
        value = actual[1 + route * out_dim + row]
        if expert >= experts
          value.nan?.should be_true
          next
        end
        w_start = (expert.to_i32 * out_dim + row) * in_dim
        x_start = (route // routes_per_input) * in_dim
        expected = 0.0
        in_dim.times do |k|
          expected += weights[w_start + k].to_f64 * input[x_start + k].to_f64
        end
        value.to_f64.should be_close(expected, 2.0e-4 + expected.abs * 3.0e-6)
      end
    end
  end
{% end %}
