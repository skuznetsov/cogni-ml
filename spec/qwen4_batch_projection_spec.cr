require "./spec_helper"
require "../src/ml/models/qwen4/metal/batch_projection"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias Qwen4BatchProjection = ML::GGUF::Qwen4::Metal::BatchProjection
  private alias Qwen4BatchView = ML::GGUF::Qwen4::Metal::ExpertProjection::View

  private QWEN4_BATCH_DENSE_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/shared/gemm_q56k.metal") }}
  private QWEN4_BATCH_Q8_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/qwen4/batch_projection.metal") }} +
                                   {{ read_file("#{__DIR__}/../src/ml/metal/kernels/qwen4/batch_q8.metal") }}
  private QWEN4_BATCH_MHC_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/qwen4/mhc.metal") }}
  private QWEN4_BATCH_BF16_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/qwen35/mtp_qwen35.metal") }}

  private def qwen4_batch_weights(type : ML::GGUF::TensorType, in_dim : Int32, out_dim : Int32) : Bytes
    elements = in_dim * out_dim
    if type.f32? || type.bf16?
      io = IO::Memory.new
      values = Array(Float32).new(elements) do |index|
        (((index * 19 + index // in_dim * 11) % 71) - 35).to_f32 / 97_f32
      end
      if type.f32?
        values.each { |value| io.write_bytes(value, IO::ByteFormat::LittleEndian) }
      else
        values.each do |value|
          bits = value.unsafe_as(UInt32)
          rounded = bits + 0x7fff_u32 + ((bits >> 16) & 1_u32)
          io.write_bytes((rounded >> 16).to_u16, IO::ByteFormat::LittleEndian)
        end
      end
      return io.to_slice.dup
    end

    blocks_per_row = in_dim // type.block_elements
    packed = Bytes.new(out_dim * blocks_per_row * type.block_bytes) do |index|
      ((index.to_i64 * 29 + index.to_i64 // 7 * 13 + 17) % 256).to_u8
    end
    out_dim.times do |row|
      blocks_per_row.times do |block|
        offset = (row * blocks_per_row + block) * type.block_bytes
        if type.q8_0? || type.q5_k? || type.q6_k?
          scale_offset = type.q6_k? ? offset + 208 : offset
          packed[scale_offset] = 0x00_u8
          packed[scale_offset + 1] = 0x38_u8 # finite FP16 scale = 0.5
        end
        if type.q5_k?
          packed[offset + 2] = 0x00_u8
          packed[offset + 3] = 0x30_u8 # finite FP16 minimum scale = 0.125
        end
      end
    end
    packed
  end

  private def qwen4_batch_input(rows : Int32, width : Int32) : Array(Float32)
    Array(Float32).new(rows * width) do |index|
      (((index * 23 + index // width * 7) % 53) - 26).to_f32 / 31_f32
    end
  end

  private def qwen4_batch_encode_reference(encoder : ML::Metal::ComputeEncoder,
                                           type : ML::GGUF::TensorType,
                                           weights : ML::GGUF::Qwen4::Metal::ExpertProjection::View,
                                           input : ML::GGUF::Qwen4::Metal::ExpertProjection::View,
                                           output : ML::GGUF::Qwen4::Metal::ExpertProjection::View,
                                           in_dim : Int32, out_dim : Int32, rows : Int32) : Nil
    if type.bf16?
      pipeline = ML::Metal::PipelineCache.get_or_compile("qwen35_bf16_gemv_f32", QWEN4_BATCH_BF16_SOURCE)
      (0...rows).each do |row|
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset)
        encoder.set_buffer(input.buffer, 1, offset: input.offset + row.to_i64 * in_dim * sizeof(Float32))
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write,
          offset: output.offset + row.to_i64 * out_dim * sizeof(Float32))
        encoder.set_value(in_dim.to_u32, 3)
        encoder.set_value(out_dim.to_u32, 4)
        encoder.dispatch_threadgroups({(out_dim - 1) // 2 + 1, 1, 1}, {64, 1, 1})
      end
      return
    end

    kernel, output_rows = case type
                          when .f32?  then {"simd_mv_f32_f32", 4}
                          when .q8_0? then {"simd_mv_q8_0_f32", 4}
                          when .q5_k? then {"simd_mv_q5k_f32", 2}
                          when .q6_k? then {"simd_mv_q6k_f32", 2}
                          else            raise "Unsupported reference type #{type}"
                          end
    pipeline = ML::Metal::PipelineCache.get_or_compile(kernel, QWEN4_BATCH_DENSE_SOURCE)
    rows.times do |row|
      encoder.set_pipeline(pipeline)
      encoder.set_buffer(weights.buffer, 0, offset: weights.offset)
      encoder.set_buffer(input.buffer, 1, offset: input.offset + row.to_i64 * in_dim * sizeof(Float32))
      encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write,
        offset: output.offset + row.to_i64 * out_dim * sizeof(Float32))
      encoder.set_value(in_dim.to_u32, 3)
      encoder.set_value(out_dim.to_u32, 4)
      encoder.set_value(1_u32, 5)
      encoder.dispatch_threadgroups({(out_dim - 1) // output_rows + 1, 1, 1}, {output_rows * 32, 1, 1})
    end
  end

  private def qwen4_check_q8_vector_shape(tokens : Int32, in_dim : Int32, out_dim : Int32, *, check_nr4 = false) : Nil
    type = ML::GGUF::TensorType::Q8_0
    blocks = in_dim // type.block_elements * out_dim
    packed = qwen4_batch_weights(type, in_dim, out_dim)
    scales = StaticArray[0x1c00_u16, 0xa000_u16, 0x2480_u16, 0x0000_u16]
    blocks.times do |block|
      offset = block * type.block_bytes
      scale = scales[block % scales.size]
      packed[offset] = (scale & 255).to_u8
      packed[offset + 1] = (scale >> 8).to_u8
    end
    values = qwen4_batch_input(tokens, in_dim)
    output_count = tokens * out_dim
    weights = ML::MetalBuffer.new(packed.size.to_i64 + 4)
    input = ML::MetalBuffer.new(values.size.to_i64 * 4 + 4)
    output = ML::MetalBuffer.from_array(Array(Float32).new(output_count + 2, -12345.0_f32))
    begin
      (weights.contents.as(UInt8*) + 4).copy_from(packed.to_unsafe, packed.size)
      (input.contents.as(Float32*) + 1).copy_from(values.to_unsafe, values.size)
      weight_view = ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(weights, 4_i64)
      input_view = ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(input, 4_i64)
      output_view = ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(output, 4_i64)
      command = ML::Metal::CommandBuffer.new
      encoder = ML::Metal::ComputeEncoder.new(command)
      begin
        Qwen4BatchProjection.encode(encoder, type, weight_view, input_view, output_view,
          in_dim, out_dim, tokens).should be_true
      ensure
        encoder.end_encoding
      end
      command.commit_and_wait

      actual = output.read(output_count + 2)
      actual.first.should eq(-12345.0_f32)
      actual.last.should eq(-12345.0_f32)
      if check_nr4
        Slice.new(output.contents.as(Float32*), output_count + 2).fill(-12345.0_f32)
        reference = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(reference)
        begin
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile(
            "qwen4_dense_batch_projection_q8_nr4", QWEN4_BATCH_Q8_SOURCE))
          encoder.set_buffer(weights, 0, offset: weight_view.offset)
          encoder.set_buffer(input, 1, offset: input_view.offset)
          encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write, offset: output_view.offset)
          encoder.set_value(in_dim.to_u32, 3)
          encoder.set_value(out_dim.to_u32, 4)
          encoder.set_value(tokens.to_u32, 5)
          encoder.dispatch_threadgroups({(out_dim + 15) // 16, (tokens + 3) // 4, 1}, {128, 1, 1})
        ensure
          encoder.end_encoding
        end
        reference.commit_and_wait
        output.read(output_count + 2).map(&.unsafe_as(UInt32)).should eq(actual.map(&.unsafe_as(UInt32)))
      end
      unpacked = ML::GGUF::Dequant.dequantize(packed, type, in_dim * out_dim)
      tokens.times do |token|
        out_dim.times do |row|
          expected = in_dim.times.sum(0.0) do |column|
            values[token * in_dim + column].to_f64 * unpacked[row * in_dim + column].to_f64
          end
          got = actual[1 + token * out_dim + row].to_f64
          tolerance = 5.0e-5 + expected.abs * 5.0e-6
          if !got.finite? || (got - expected).abs > tolerance
            raise "Q8_0 B=#{tokens} K=#{in_dim} row=#{row} token=#{token}: expected #{expected}, got #{got}, tolerance #{tolerance}"
          end
        end
      end
    ensure
      output.release
      input.release
      weights.release
    end
  end

  describe Qwen4BatchProjection do
    it "matches a Float64 Q8_0 reference with offset views and partial tiles" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal is unavailable"
        next
      end

      {32, 96, 160, 2048}.each do |in_dim|
        {1, 2, 3, 4, 5, 15, 16}.each do |tokens|
          qwen4_check_q8_vector_shape(tokens, in_dim, 19)
        end
      end
      {1, 2, 3}.each do |tokens|
        qwen4_check_q8_vector_shape(tokens, 2048, 64, check_nr4: tokens <= 2)
      end
      qwen4_check_q8_vector_shape(2, 4096, 2048, check_nr4: true)
      {1, 2, 3, 32}.each do |tokens|
        qwen4_check_q8_vector_shape(tokens, 8192, 260)
      end
    ensure
      lease.try &.close
    end

    it "matches repeated Qwen4 GEMV for each enabled dense batch path" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal is unavailable"
        next
      end

      [ML::GGUF::TensorType::F32, ML::GGUF::TensorType::BF16,
       ML::GGUF::TensorType::Q8_0, ML::GGUF::TensorType::Q5_K,
       ML::GGUF::TensorType::Q6_K].each do |type|
        shapes = [
          {16, 35}, {32, 64}, {33, 35}, {64, 35}, {96, 128}, {128, 64},
          {351, 64}, {353, 64}, {385, 64}, {511, 128}, {512, 128},
          {513, 64}, {1024, 128}, {1536, 64}, {2048, 64},
        ]
        shapes.concat([{2, 35}, {3, 35}, {4, 35}]) unless type.f32? || type.q5_k?
        shapes << {2, 8192} if type.q6_k?
        shapes.concat([{2, 128}, {2, 2048}, {2, 8192}]) if type.bf16?
        shapes.each do |rows, out_dim|
          fixed_bf16_pair = type.bf16? && rows == 2 && out_dim.in?({128, 2048, 8192})
          in_dim = rows >= 1536 || (type.q6_k? && rows == 33) ? 512 : 256
          in_dim = 2048 if fixed_bf16_pair
          packed = qwen4_batch_weights(type, in_dim, out_dim)
          values = qwen4_batch_input(rows, in_dim)
          input_bytes = values.size.to_i64 * sizeof(Float32)
          output_count = rows * out_dim
          weight_buffer = ML::MetalBuffer.new(packed.size.to_i64)
          input_buffer = ML::MetalBuffer.from_array(values)
          batch_output = ML::MetalBuffer.from_array(Array(Float32).new(output_count + 2, -12345.0_f32))
          reference_output = ML::MetalBuffer.new(output_count.to_i64 * sizeof(Float32))
          begin
            weight_buffer.write_bytes(packed.to_unsafe, packed.size)
            batch_view = ML::GGUF::Qwen4::Metal::ExpertProjection::View
              .new(batch_output, sizeof(Float32).to_i64, output_count.to_i64 * sizeof(Float32))
            ref_view = ML::GGUF::Qwen4::Metal::ExpertProjection::View
              .new(reference_output, 0_i64, output_count.to_i64 * sizeof(Float32))
            weight_view = ML::GGUF::Qwen4::Metal::ExpertProjection::View
              .new(weight_buffer, 0_i64, packed.size.to_i64)
            input_view = ML::GGUF::Qwen4::Metal::ExpertProjection::View
              .new(input_buffer, 0_i64, input_bytes)

            command = ML::Metal::CommandBuffer.new
            encoder = ML::Metal::ComputeEncoder.new(command)
            begin
              Qwen4BatchProjection.encode(encoder, type, weight_view, input_view, batch_view,
                in_dim, out_dim, rows).should be_true
              qwen4_batch_encode_reference(encoder, type, weight_view, input_view, ref_view,
                in_dim, out_dim, rows)
            ensure
              encoder.end_encoding
            end
            command.commit_and_wait

            guarded = batch_output.read(output_count + 2)
            guarded.first.should eq(-12345.0_f32)
            guarded.last.should eq(-12345.0_f32)
            actual = guarded[1, output_count]
            expected = reference_output.read(output_count)
            actual.zip(expected).each do |got, want|
              if fixed_bf16_pair
                got.unsafe_as(UInt32).should eq(want.unsafe_as(UInt32))
                next
              end
              # The batch path and reference GEMV use different reduction trees;
              # allow a small float32 accumulation-order delta across 256+ terms.
              tolerance = Math.max(1.0e-3_f32, want.abs * 1.0e-4_f32)
              if !got.finite? || (got - want).abs > tolerance
                raise "#{type} B=#{rows}: expected #{want}, got #{got}, tolerance #{tolerance}"
              end
            end
          ensure
            reference_output.release
            batch_output.release
            input_buffer.release
            weight_buffer.release
          end
        end
      end
    ensure
      lease.try &.close
    end

    it "fuses both mHC up rows with bitwise stream mixing and bounded offset writes" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal is unavailable"
        next
      end

      type = ML::GGUF::TensorType::Q6_K
      packed = qwen4_batch_weights(type, 256, 8192)
      8192.times do |row|
        # Exercise the signed scales and both signed-zero and finite FP16 block scales.
        packed[row * type.block_bytes + 209] = (row % 5 == 0 ? 0x80 : 0x20 + row % 7).to_u8
      end
      offset = sizeof(Float32).to_i64
      weight_buffer = ML::MetalBuffer.new(packed.size.to_i64 + offset)
      input_buffer = ML::MetalBuffer.from_array([0.0_f32] + qwen4_batch_input(2, 256))
      normalized = ML::MetalBuffer.from_array([0.0_f32] + qwen4_batch_input(2, 8192))
      gates = ML::MetalBuffer.new(16384_i64 * sizeof(Float32))
      stock = ML::MetalBuffer.from_array(Array(Float32).new(4098, -12345.0_f32))
      fused = ML::MetalBuffer.from_array(Array(Float32).new(4098, -12345.0_f32))

      begin
        (weight_buffer.contents.as(UInt8*) + offset).copy_from(packed.to_unsafe, packed.size)
        weights = Qwen4BatchView.new(weight_buffer, offset)
        input = Qwen4BatchView.new(input_buffer, offset)
        normalized_view = Qwen4BatchView.new(normalized, offset)
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          Qwen4BatchProjection.encode(encoder, type, weights, input, Qwen4BatchView.new(gates), 256, 8192, 2).should be_true
          encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_mix", QWEN4_BATCH_MHC_SOURCE))
          encoder.set_buffer(normalized, 0, offset: offset)
          encoder.set_buffer(gates, 1)
          encoder.set_buffer(stock, 2, ML::Metal::BufferAccess::Write, offset: offset)
          encoder.set_value(2048_u32, 3)
          encoder.set_value(4_u32, 4)
          encoder.dispatch_2d(2048, 2, {256, 1})
          Qwen4BatchProjection.encode_mhc_up_mix(encoder, weights, input, normalized_view,
            Qwen4BatchView.new(fused, offset)).should be_true
          expect_raises(ArgumentError, "must not overlap a read view") do
            Qwen4BatchProjection.encode_mhc_up_mix(encoder, weights, input, normalized_view, normalized_view)
          end
        ensure
          encoder.end_encoding
        end
        command.commit_and_wait
        actual = fused.read(4098)
        actual.first.should eq(-12345.0_f32)
        actual.last.should eq(-12345.0_f32)
        actual.map(&.unsafe_as(UInt32)).should eq(stock.read(4098).map(&.unsafe_as(UInt32)))
      ensure
        {weight_buffer, input_buffer, normalized, gates, stock, fused}.each &.release
      end
    ensure
      lease.try &.close
    end

    it "returns false for a checkpoint type without a dense batch kernel" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal is unavailable"
        next
      end

      weights = ML::MetalBuffer.new(1024)
      input = ML::MetalBuffer.new(1024)
      output = ML::MetalBuffer.new(1024)
      begin
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        begin
          Qwen4BatchProjection.encode(encoder, ML::GGUF::TensorType::F16,
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(weights),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(input),
            ML::GGUF::Qwen4::Metal::ExpertProjection::View.new(output), 256, 1, 2).should be_false
        ensure
          encoder.end_encoding
        end
      ensure
        output.release
        input.release
        weights.release
      end
    ensure
      lease.try &.close
    end

  end
{% end %}
