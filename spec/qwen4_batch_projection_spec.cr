require "./spec_helper"
require "../src/ml/models/qwen4/metal/batch_projection"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias Qwen4BatchProjection = ML::GGUF::Qwen4::Metal::BatchProjection

  private QWEN4_BATCH_DENSE_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/shared/gemm_q56k.metal") }}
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

  describe Qwen4BatchProjection do
    it "matches repeated Qwen4 GEMV for each enabled dense batch path" do
      lease = ML::Metal::ProcessLease.acquire
      unless ML::Metal::Device.init!
        pending! "Metal is unavailable"
        next
      end

      out_dim = 35
      [ML::GGUF::TensorType::F32, ML::GGUF::TensorType::BF16,
       ML::GGUF::TensorType::Q8_0, ML::GGUF::TensorType::Q5_K,
       ML::GGUF::TensorType::Q6_K].each do |type|
        rows_to_test = case type
                       when .q6_k?           then [2, 3, 4, 16, 33, 64, 128]
                       when .f32?, .q5_k?   then [16, 33, 64, 128]
                       else                      [2, 3, 4, 16, 33, 64, 128]
                       end
        rows_to_test.each do |rows|
          in_dim = type.q6_k? && rows == 33 ? 512 : 256
          packed = qwen4_batch_weights(type, in_dim, out_dim)
          values = qwen4_batch_input(rows, in_dim)
          input_bytes = values.size.to_i64 * sizeof(Float32)
          output_count = rows * out_dim
          weight_buffer = ML::MetalBuffer.new(packed.size.to_i64)
          input_buffer = ML::MetalBuffer.from_array(values)
          batch_output = ML::MetalBuffer.new(output_count.to_i64 * sizeof(Float32))
          reference_output = ML::MetalBuffer.new(output_count.to_i64 * sizeof(Float32))
          begin
            weight_buffer.write_bytes(packed.to_unsafe, packed.size)
            batch_view = ML::GGUF::Qwen4::Metal::ExpertProjection::View
              .new(batch_output, 0_i64, output_count.to_i64 * sizeof(Float32))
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

            actual = batch_output.read(output_count)
            expected = reference_output.read(output_count)
            actual.zip(expected).each do |got, want|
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
