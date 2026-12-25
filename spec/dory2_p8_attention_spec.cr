require "spec"
require "../scripts/dory2_reference/qbit_reconstruction"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/p8_attention"
  require "../src/ml/metal/process_lease"

  # Expose the exact library source used by attention_p8 for the unpack probe.
  struct ML::Dory2::Metal::Ops
    def self.p8_source_for_spec
      P8_SOURCE
    end

    def self.p8_compact_source_for_spec
      P8_COMPACT_SOURCE
    end
  end

  private alias P8View = ML::Dory2::View
  private alias P8Rows = ML::Dory2::Metal::Rows
  private alias P8Codec = ML::Dory2::Metal::P8Codec
  private alias P8Ref = Dory2Reference::QBitReconstruction
  private alias P8Half = ML::GGUF::Inkling2ColdP4Codec
  private P8_PAD = 64

  # Seven distinct rows, each with eight K and eight V heads. The compact
  # fixture includes zero through four tails, including multiple tails in
  # one half4. The wide fixture also exercises all eight exceptions.
  private def p8_fixture(compact : Bool) : Array(UInt16)
    tails = {0, 1, 2, 127, 32, 63, 64, 126}
    Array(UInt16).new(7 * 16 * 128) do |i|
      d = i % 128
      head = i // 128
      case head % 9
      when 0
        d.even? ? 0x0000_u16 : 0x8000_u16
      when 1
        bits = ((d * 13 + head * 7) % 1023 + 1).to_u16
        d.even? ? bits : bits | 0x8000_u16
      when 2, 3, 4, 5, 6
        count = head % 9 == 6 ? (compact ? 4 : 8) : head % 9 - 1
        index = tails.index((d + head * 7) % 128)
        if index && index < count
          magnitude = 100.0_f32 + (d % 3).to_f32 / 8
          P8Ref.round_f16(index.even? ? magnitude : -magnitude)
        else
          P8Ref.round_f16(d.even? ? 0.001_f32 : -0.001_f32)
        end
      else
        scale = {0.0001_f32, 37.0_f32}[head % 9 - 7]
        P8Ref.round_f16(((d * 37 + head * 19) % 257 - 128).to_f32 * scale)
      end
    end
  end

  # Vary the scale and add zero to three mandatory outliers. The remaining
  # channels have unequal quantization residuals for refinement to correct.
  private def p8_refined_fixture : Array(UInt16)
    tails = {0, 37, 74}
    scales = {0.0001_f32, 0.125_f32, 3.0_f32, 37.0_f32}
    Array(UInt16).new(7 * 16 * 128) do |i|
      d = i % 128
      head = i // 128
      tail = tails.index((d + head * 11) % 128)
      value = if tail && tail < head % 4
                tail.even? ? 1024.0_f32 : -1024.0_f32
              else
                (((d * 37 + head * 19 + (d * d * 13 + head * 7) % 31) % 257) - 128).to_f32
              end
      P8Ref.round_f16(value * scales[head % 4])
    end
  end

  private def p8_guard(buffer : ML::MetalBuffer, payload_bytes : Int32) : Nil
    bytes = buffer.contents.as(UInt8*)
    P8_PAD.times do |i|
      bytes[i].should eq(0xa5_u8)
      bytes[P8_PAD + payload_bytes + i].should eq(0xa5_u8)
    end
  end

  private def p8_guarded(bytes : Int32) : ML::MetalBuffer
    buffer = ML::MetalBuffer.new((bytes + 2 * P8_PAD).to_i64)
    Slice.new(buffer.contents.as(UInt8*), bytes + 2 * P8_PAD).fill(0xa5_u8)
    buffer
  end

  private def p8_unpack_probe(source : Array(UInt16), restored : Array(UInt16), packed : Bytes, compact : Bool) : Nil
    buffers = [] of ML::MetalBuffer
    begin
      input = p8_guarded(packed.size)
      buffers << input
      (input.contents.as(UInt8*) + P8_PAD).copy_from(packed.to_unsafe, packed.size)
      levels = ML::MetalBuffer.from_array(P8Codec.levels)
      buffers << levels
      output = p8_guarded(source.size * 2)
      buffers << output
      cmd = ML::Metal::CommandBuffer.new
      enc = ML::Metal::ComputeEncoder.new(cmd)
      begin
        name = compact ? "dory2_p8_compact_unpack" : "dory2_p8_unpack"
        source_code = compact ? ML::Dory2::Metal::Ops.p8_compact_source_for_spec : ML::Dory2::Metal::Ops.p8_source_for_spec
        pipe = ML::Metal::PipelineCache.get_or_compile(name, source_code)
        pipe.thread_execution_width.should eq(32)
        enc.set_pipeline(pipe)
        P8View.new(input, P8_PAD.to_i64, packed.size.to_i64).bind(enc, 0)
        P8View.new(levels).bind(enc, 1)
        P8View.new(output, P8_PAD.to_i64, (source.size * 2).to_i64).bind(enc, 2, ML::Metal::BufferAccess::Write)
        enc.dispatch_threadgroups({source.size // 128, 1, 1}, {32, 1, 1})
      ensure
        enc.end_encoding
      end
      cmd.commit_and_wait
      actual = (output.contents.as(UInt8*) + P8_PAD).as(UInt16*)
      restored.size.times { |i| actual[i].should eq(restored[i]) }
      p8_guard(input, packed.size)
      p8_guard(output, source.size * 2)
    ensure
      buffers.reverse_each &.release
    end
  end

  # Replicate the seven-row fixture across an uneven cold prefix and hot
  # suffix. The dense control uses the independently reconstructed FP16 rows.
  private def p8_attention_probe(weights : ML::Dory2::Metal::Weights, source : Array(UInt16),
                                 restored : Array(UInt16), packed : Bytes, count : Int32, cold : Int32, compact : Bool) : Nil
    buffers = [] of ML::MetalBuffer
    begin
      row_bytes = compact ? P8Codec::COMPACT_ROW_BYTES : P8Codec::ROW_BYTES
      packed_bytes = cold * row_bytes
      packed_buf = p8_guarded(packed_bytes)
      buffers << packed_buf
      dest = packed_buf.contents.as(UInt8*) + P8_PAD
      cold.times { |r| (dest + r * row_bytes).copy_from(packed.to_unsafe + (r % 7) * row_bytes, row_bytes) }
      levels = ML::MetalBuffer.from_array(P8Codec.levels)
      buffers << levels
      hot_bytes = (count - cold) * 4096
      hot = p8_guarded(hot_bytes)
      buffers << hot
      dense = p8_guarded(count * 4096)
      buffers << dense
      hot_ptr = (hot.contents.as(UInt8*) + P8_PAD).as(UInt16*)
      dense_ptr = (dense.contents.as(UInt8*) + P8_PAD).as(UInt16*)
      count.times do |r|
        dense_src = r < cold ? restored.to_unsafe : source.to_unsafe
        (dense_ptr + r * 2048).copy_from(dense_src + (r % 7) * 2048, 2048)
        if r >= cold
          (hot_ptr + (r - cold) * 2048).copy_from(source.to_unsafe + (r % 7) * 2048, 2048)
        end
      end

      input_values = Array(Float32).new(11264, 0.0_f32)
      3072.times { |i| input_values[i] = ((i * 73 + i // 11) % 1009 - 504).to_f32 / 509.0_f32 }
      2048.times do |i|
        input_values[3072 + i] = P8Half.fp16_to_f32(source[((count - 1) % 7) * 2048 + i])
      end
      input = ML::MetalBuffer.from_array(input_values)
      buffers << input
      columns = ->(offset : Int32, width : Int32) {
        P8Rows.new(P8View.new(input).slice(offset, width), 1, width, 11264)
      }
      q, k, v = columns.call(0, 3072), columns.call(3072, 1024), columns.call(4096, 1024)
      result_buffer = p8_guarded(2 * 3072 * 4)
      buffers << result_buffer
      output = P8View.new(result_buffer, P8_PAD.to_i64, (2 * 3072 * 4).to_i64)
      actual = P8Rows.new(output.slice(0, 3072), 1, 3072, 3072)
      expected = P8Rows.new(output.slice(3072, 3072), 1, 3072, 3072)
      planes = (count + 4095) // 4096
      work_floats = ML::Dory2::Metal::Ops::ATTENTION_PARTIAL_FLOATS * (planes + 1)
      scratch = p8_guarded(2 * work_floats * 4)
      buffers << scratch
      work = P8View.new(scratch, P8_PAD.to_i64, (2 * work_floats * 4).to_i64)
      scratch_p8 = work.slice(0, work_floats)
      scratch_dense = work.slice(work_floats, work_floats)
      hot_view = P8View.new(hot, P8_PAD.to_i64, hot_bytes.to_i64)
      dense_view = P8View.new(dense, P8_PAD.to_i64, (count * 4096).to_i64)
      prefix = ML::Dory2::Metal::P8Prefix.new(
        P8View.new(packed_buf, P8_PAD.to_i64, packed_bytes.to_i64), P8View.new(levels), compact: compact)
      expect_raises(ArgumentError, "Invalid Dory2 P8 prefix") do
        ML::Dory2::Metal::P8Prefix.new(prefix.packed.slice(0, packed_bytes // 4 - 1), prefix.levels, compact: compact)
      end
      expect_raises(ArgumentError, "Invalid Dory2 P8 prefix") do
        ML::Dory2::Metal::P8Prefix.new(prefix.packed, prefix.levels.slice(0, 255), compact: compact)
      end
      cmd = ML::Metal::CommandBuffer.new
      enc = ML::Metal::ComputeEncoder.new(cmd)
      begin
        op = ML::Dory2::Metal::Ops.new(enc, weights, decode_rows: true)
        expect_raises(ArgumentError, "Invalid Dory2 P8 scratch or aliased buffers") do
          op.attention_p8(q, k, v, hot_view, prefix, count - 1, actual, scratch_p8.slice(0, work_floats - 1))
        end
        expect_raises(ArgumentError, "Invalid Dory2 P8 scratch or aliased buffers") do
          op.attention_p8(q, k, v, hot_view, prefix, count - 1,
            P8Rows.new(q.storage, 1, 3072, 3072), scratch_p8)
        end
        expect_raises(ArgumentError, "Invalid Dory2 P8 decode position or mode") do
          op.attention_p8(q, k, v, hot_view, prefix, cold - 1, actual, scratch_p8)
        end
        aliased_hot = P8View.new(scratch, P8_PAD.to_i64, hot_bytes.to_i64)
        expect_raises(ArgumentError, "Invalid Dory2 P8 scratch or aliased buffers") do
          op.attention_p8(q, k, v, aliased_hot, prefix, count - 1, actual, scratch_p8)
        end
        truncated = P8View.new(hot, P8_PAD.to_i64, (hot_bytes - 4096).to_i64)
        expect_raises(ArgumentError, "KV position out of bounds") do
          op.attention_p8(q, k, v, truncated, prefix, count - 1, actual, scratch_p8)
        end
        op.attention_p8(q, k, v, hot_view, prefix, count - 1, actual, scratch_p8)
        op.attention(q, k, v, dense_view, count - 1, expected, scratch_dense)
      ensure
        enc.end_encoding
      end
      cmd.commit_and_wait
      result = (result_buffer.contents.as(UInt8*) + P8_PAD).as(UInt32*)
      3072.times do |i|
        result[i].unsafe_as(Float32).finite?.should be_true
        result[i].should eq(result[3072 + i])
      end
      p8_guard(packed_buf, packed_bytes)
      p8_guard(hot, hot_bytes)
      p8_guard(dense, count * 4096)
      p8_guard(result_buffer, 2 * 3072 * 4)
      p8_guard(scratch, 2 * work_floats * 4)
    ensure
      buffers.reverse_each &.release
    end
  end

  describe "Dory2 native P8 attention" do
    it "unpacks exact halves and matches dense attention across cold and hot boundaries" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && path
      lease = ML::Metal::ProcessLease.acquire
      weights = nil.as(ML::Dory2::Metal::Weights?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        weights = ML::Dory2::Metal::Weights.new(path)
        {false, true}.each do |compact|
          source = p8_fixture(compact)
          restored = source.dup
          P8Ref.reconstruct!(Slice.new(restored.to_unsafe, restored.size), 7, 16, 0, 16, 8, keep_outliers: true)
          row_bytes = compact ? P8Codec::COMPACT_ROW_BYTES : P8Codec::ROW_BYTES
          packed = Bytes.new(7 * row_bytes)
          P8Codec.pack!(Slice.new(source.to_unsafe, source.size), packed, compact: compact)
          if compact
            tail_counts = Array(Int32).new(7 * 16) do |head|
              (0...4).count { |i| packed[head * 144 + 136 + i] != 255_u8 }
            end
            tail_counts.uniq.sort.should eq([0, 1, 2, 3, 4])
          end
          p8_unpack_probe(source, restored, packed, compact)
          { {4097, 4089}, {4111, 4098}, {16387, 16375}, {16400, 16385}, {262144, 262137} }.each do |(count, cold)|
            p8_attention_probe(weights, source, restored, packed, count, cold, compact)
          end
        end
        wide = p8_fixture(false)
        expect_raises(P8Codec::NeedsWide) do
          P8Codec.pack!(Slice.new(wide.to_unsafe + 6 * 128, 128), Bytes.new(144), compact: true)
        end

        # Refine both layouts against the separately materialized reference.
        # A single uneven case exercises the packed/hot boundary on the GPU.
        {false, true}.each do |compact|
          source = p8_refined_fixture
          plain = source.dup
          restored = source.dup
          P8Ref.reconstruct!(Slice.new(plain.to_unsafe, plain.size), 7, 16, 0, 16, 8, keep_outliers: true)
          P8Ref.reconstruct!(Slice.new(restored.to_unsafe, restored.size), 7, 16, 0, 16, 8,
            keep_outliers: true, refine: true)
          changed = 0
          restored.each_with_index do |bits, i|
            next if bits == plain[i]
            bits.should eq(source[i])
            changed += 1
          end
          changed.should be > 0

          head_bytes = compact ? P8Codec::COMPACT_HEAD_BYTES : P8Codec::HEAD_BYTES
          row_bytes = compact ? P8Codec::COMPACT_ROW_BYTES : P8Codec::ROW_BYTES
          capacity = compact ? 4 : 8
          plain_packed = Bytes.new(7 * row_bytes)
          packed = Bytes.new(7 * row_bytes)
          P8Codec.pack!(Slice.new(source.to_unsafe, source.size), plain_packed, compact: compact)
          P8Codec.pack!(Slice.new(source.to_unsafe, source.size), packed, compact: compact, refine: true)
          extra = 0
          (7 * 16).times do |head|
            offset = head * head_bytes + 136
            original_count = (0...capacity).count { |i| plain_packed[offset + i] != 255_u8 }
            refined_count = (0...capacity).count { |i| packed[offset + i] != 255_u8 }
            original_count.should eq(head % 4)
            refined_count.should be >= original_count
            extra += refined_count - original_count
          end
          extra.should be > 0
          p8_unpack_probe(source, restored, packed, compact)
          p8_attention_probe(weights, source, restored, packed, 4111, 4098, compact)
        end
      ensure
        weights.try &.close
        lease.close
      end
    end
  end
{% end %}
