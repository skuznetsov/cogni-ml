require "spec"
require "../scripts/dory2_reference/qbit_reconstruction"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/p8_attention"
  require "../src/ml/metal/process_lease"

  # Use the production sources and dispatch for the isolated GPU probes.
  struct ML::Dory2::Metal::Ops
    def self.p8_unpack_for_spec(compact : Bool, sparse : Bool)
      return {"dory2_p8_compact_unpack", P8_COMPACT_SOURCE} if compact
      return {"dory2_p8_sparse_unpack", P8_SPARSE_SOURCE} if sparse
      {"dory2_p8_unpack", P8_SOURCE}
    end

    def self.p8_fusion_selected_for_spec? : Bool
      pipeline = ML::Metal::PipelineCache.get(P8_REDUCE_KEY) { raise "P8 reduction was never selected" }
      pipeline.name == P8_FUSED_KERNEL
    end

    def compare_p8_reduction_for_spec(blocks : ML::Dory2::View, partials : ML::Dory2::View,
                                      output : ML::Dory2::View, pos : Int32) : Nil
      reduce_p8(blocks, partials, output.slice(0, 3072), pos)
      fold_attention(blocks, partials, pos)
      merge_attention(partials, output.slice(3072, 3072), 1)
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

  # Exercise exception slots on both sides of half4 and SIMD boundaries.
  # The three final row kinds have distinctive keys in channel zero so a
  # sparse query gives the cold edge, hot edge and final row measurable mass.
  private def p8_long_refined_fixture(compact : Bool) : Array(UInt16)
    exceptions = {1, 3, 4, 31, 63, 64, 95, 127}
    scales = {0.0001_f32, 0.125_f32, 3.0_f32, 37.0_f32}
    Array(UInt16).new(7 * 16 * 128) do |i|
      channel = i % 128
      head = i // 128
      row = head // 16
      key = head % 16 < 8
      count = compact ? head % 5 : head % 9
      slot = exceptions.index(channel)
      value = if key && channel == 0
                row >= 4 ? (124 + row).to_f32 : 0.0_f32
              elsif slot && slot < count && !(key && row >= 4 && slot == count - 1)
                (slot.even? ? 64.0_f32 : -64.0_f32) * scales[head % 4]
              else
                noise = ((channel * 37 + head * 19 + (channel * channel * 13 + head * 7) % 31) % 257 - 128).to_f32
                noise * scales[head % 4] / 128.0_f32
              end
      P8Ref.round_f16(value)
    end
  end

  private def p8_probe_row(row : Int32, count : Int32, cold : Int32, targeted : Bool) : Int32
    return row % 7 unless targeted
    # A rise followed by a fall within the very first SIMD triple. All
    # three have appreciable mass, including the non-record third score.
    return {4, 6, 5}[row] if row < 3
    return 4 if row == cold - 1
    return 5 if row == cold
    return 6 if row == count - 1
    row % 4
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

  # Control each block maximum directly. Repeated KV fixtures can otherwise
  # hide an incorrect running maximum through dozens of identical blocks.
  private def p8_reduction_probe(weights : ML::Dory2::Metal::Weights, count : Int32) : Nil
    plane = ML::Dory2::Metal::Ops::ATTENTION_PARTIAL_FLOATS
    block_words = plane * ((count + 4095) // 4096)
    buffers = [] of ML::MetalBuffer
    begin
      guarded = ->(words : Int32) {
        buffer = p8_guarded(words * 4)
        buffers << buffer
        P8View.new(buffer, P8_PAD.to_i64, words.to_i64 * 4)
      }
      blocks = guarded.call(block_words)
      partials = guarded.call(plane)
      output = guarded.call(2 * 3072)
      data = (blocks.buffer.contents.as(UInt8*) + P8_PAD).as(Float32*)
      Slice.new(data, block_words).fill(Float32::NAN)
      16.times do |part|
        keys = count * (part + 1) // 16 - count * part // 16
        24.times do |head|
          ((keys + 255) // 256).times do |block|
            offset = block * plane + (head * 16 + part) * 132
            n = Math.min(256, keys - block * 256)
            denom = (1 + (head * 53 + part * 31 + block * 17) % n).to_f32
            128.times do |i|
              data[offset + i] = ((head * 37 + part * 19 + block * 23 + i * 11) % 101 - 50).to_f32 * denom / 16
            end
            # Rotate rises, ties and falls across the four lanes. Give
            # a one-key tail substantial mass even at the 256K boundary.
            peak = block // 4 + {0, 3, -2, 3}[(block + head) % 4] + part % 3
            data[offset + 128] = peak.to_f32 * 0.375_f32 + (n == 1 ? 3.5_f32 : 0.0_f32)
            data[offset + 129] = denom
          end
        end
      end
      cmd = ML::Metal::CommandBuffer.new
      enc = ML::Metal::ComputeEncoder.new(cmd)
      begin
        op = ML::Dory2::Metal::Ops.new(enc, weights, decode_rows: true)
        op.compare_p8_reduction_for_spec(blocks, partials, output, count - 1)
      ensure
        enc.end_encoding
      end
      cmd.commit_and_wait
      words = (output.buffer.contents.as(UInt8*) + P8_PAD).as(UInt32*)
      3072.times do |i|
        words[i + 3072].unsafe_as(Float32).finite?.should be_true
        words[i].should eq(words[i + 3072])
      end
      {blocks, partials, output}.each { |view| p8_guard(view.buffer, view.size.to_i32) }
    ensure
      buffers.reverse_each &.release
    end
  end

  # The final merge can hide a bad block if its weight underflows. Compare
  # the 128 numerator words, peak and denominator before either reduction.
  private def p8_check_blocks(scratch : ML::MetalBuffer, work_floats : Int32, count : Int32, targeted : Bool) : Nil
    words = (scratch.contents.as(UInt8*) + P8_PAD).as(UInt32*)
    packed = words + ML::Dory2::Metal::Ops::ATTENTION_PARTIAL_FLOATS
    dense = packed + work_floats
    head_stride = 16 * 33 * 4
    16.times do |part|
      rows = count * (part + 1) // 16 - count * part // 16
      ((rows + 255) // 256).times do |block|
        24.times do |head|
          offset = (block * 24 + head) * head_stride + part * 33 * 4
          peak = dense[offset + 128].unsafe_as(Float32)
          denom = dense[offset + 129].unsafe_as(Float32)
          peak.finite?.should be_true
          denom.finite?.should be_true
          denom.should be >= 1.0_f32
          # The targeted append has a large key in channel zero. Its three
          # query scales must distinguish every owner in the final block.
          if targeted && part == 15 && block == (rows - 1) // 256 && head % 3 != 0
            peak.should be > dense[offset - head_stride + 128].unsafe_as(Float32)
          end
          130.times do |i|
            unless packed[offset + i] == dense[offset + i]
              raise "P8 block mismatch at part=#{part} block=#{block} head=#{head} word=#{i}"
            end
          end
        end
      end
    end
  end

  private def p8_unpack_probe(restored : Array(UInt16), packed : Bytes, compact : Bool, *, sparse : Bool = false) : Nil
    buffers = [] of ML::MetalBuffer
    begin
      input = p8_guarded(packed.size)
      buffers << input
      (input.contents.as(UInt8*) + P8_PAD).copy_from(packed.to_unsafe, packed.size)
      levels = ML::MetalBuffer.from_array(P8Codec.levels)
      buffers << levels
      output = p8_guarded(restored.size * 2)
      buffers << output
      cmd = ML::Metal::CommandBuffer.new
      enc = ML::Metal::ComputeEncoder.new(cmd)
      begin
        name, source_code = ML::Dory2::Metal::Ops.p8_unpack_for_spec(compact, sparse)
        pipe = ML::Metal::PipelineCache.get_or_compile(name, source_code)
        pipe.thread_execution_width.should eq(32)
        enc.set_pipeline(pipe)
        P8View.new(input, P8_PAD.to_i64, packed.size.to_i64).bind(enc, 0)
        P8View.new(levels).bind(enc, 1)
        P8View.new(output, P8_PAD.to_i64, (restored.size * 2).to_i64).bind(enc, 2, ML::Metal::BufferAccess::Write)
        enc.dispatch_threadgroups({restored.size // 128, 1, 1}, {32, 1, 1})
      ensure
        enc.end_encoding
      end
      cmd.commit_and_wait
      actual = (output.contents.as(UInt8*) + P8_PAD).as(UInt16*)
      restored.size.times { |i| actual[i].should eq(restored[i]) }
      p8_guard(input, packed.size)
      p8_guard(output, restored.size * 2)
    ensure
      buffers.reverse_each &.release
    end
  end

  # Replicate the seven-row fixture across an uneven cold prefix and hot
  # suffix. The dense control uses the independently reconstructed FP16 rows.
  private def p8_attention_probe(weights : ML::Dory2::Metal::Weights, source : Array(UInt16),
                                 restored : Array(UInt16), packed : Bytes, count : Int32, cold : Int32, compact : Bool,
                                 *, targeted : Bool = false, refined : Bool = false, one_hot : Bool = false) : Nil
    buffers = [] of ML::MetalBuffer
    begin
      row_bytes = compact ? P8Codec::COMPACT_ROW_BYTES : P8Codec::ROW_BYTES
      packed_bytes = cold * row_bytes
      packed_buf = p8_guarded(packed_bytes)
      buffers << packed_buf
      dest = packed_buf.contents.as(UInt8*) + P8_PAD
      cold.times do |r|
        row = p8_probe_row(r, count, cold, targeted)
        (dest + r * row_bytes).copy_from(packed.to_unsafe + row * row_bytes, row_bytes)
      end
      levels = ML::MetalBuffer.from_array(P8Codec.levels)
      buffers << levels
      hot_bytes = (count - cold) * 4096
      hot = p8_guarded(hot_bytes)
      buffers << hot
      dense = p8_guarded(count * 4096)
      buffers << dense
      hot_ptr = (hot.contents.as(UInt8*) + P8_PAD).as(UInt16*)
      dense_ptr = (dense.contents.as(UInt8*) + P8_PAD).as(UInt16*)
      (count - 1).times do |r|
        row = p8_probe_row(r, count, cold, targeted)
        dense_src = r < cold ? restored.to_unsafe : source.to_unsafe
        (dense_ptr + r * 2048).copy_from(dense_src + row * 2048, 2048)
        if r >= cold
          (hot_ptr + (r - cold) * 2048).copy_from(source.to_unsafe + row * 2048, 2048)
        end
      end

      # Neither cache may supply the final row before the kernel appends it.
      hot_final = Slice.new(hot_ptr + (count - cold - 1) * 2048, 2048).fill(0x7e01_u16)
      dense_final = Slice.new(dense_ptr + (count - 1) * 2048, 2048).fill(0xfe02_u16)
      input_values = Array(Float32).new(11264, 0.0_f32)
      if one_hot
        24.times { |h| input_values[h * 128 + h % 3] = 1.0_f32 }
      elsif targeted
        24.times do |h|
          128.times do |d|
            i = h * 128 + d
            input_values[i] = ((i * 73 + i // 11) % 1009 - 504).to_f32 * 0.0000002_f32
          end
          input_values[h * 128] = 1.0_f32 + (h % 3).to_f32 / 32.0_f32
        end
        # Confirm the first triple and three edge rows contribute to the oracle.
        # Evaluate the first query for each KV head against the seven row kinds.
        8.times do |head|
          # Repeated rows 0..3 occur in both spans. Only the cold copies
          # have been quantized, so score both versions independently.
          scores = [restored, source].map do |data|
            Array(Float64).new(7) do |row|
              dot = 0.0_f64
              128.times do |d|
                dot += input_values[head * 3 * 128 + d].to_f64 * P8Half.fp16_to_f32(data[row * 2048 + head * 128 + d]).to_f64
              end
              Math.exp(dot * 0.08838834764831845)
            end
          end
          weight = ->(r : Int32) {
            row = p8_probe_row(r, count, cold, true)
            scores[r < cold ? 0 : 1][row]
          }
          mass = count.times.sum { |r| weight.call(r) }
          {0, 1, 2, cold - 1, cold, count - 1}.each do |r|
            (weight.call(r) / mass).should be > 0.1_f64
          end
        end
      else
        3072.times { |i| input_values[i] = ((i * 73 + i // 11) % 1009 - 504).to_f32 / 509.0_f32 }
      end
      final_row = p8_probe_row(count - 1, count, cold, targeted)
      2048.times do |i|
        input_values[3072 + i] = P8Half.fp16_to_f32(source[final_row * 2048 + i])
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
      # Make a skipped write observable even if both paths skip the block.
      Slice.new(scratch.contents.as(UInt8*) + P8_PAD + work_floats * 4, work_floats * 4).fill(0x5a_u8)
      hot_view = P8View.new(hot, P8_PAD.to_i64, hot_bytes.to_i64)
      dense_view = P8View.new(dense, P8_PAD.to_i64, (count * 4096).to_i64)
      prefix = ML::Dory2::Metal::P8Prefix.new(
        P8View.new(packed_buf, P8_PAD.to_i64, packed_bytes.to_i64), P8View.new(levels), compact: compact, refined: refined)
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
        expect_raises(ArgumentError, "KV position out of bounds") do
          if hot_bytes > 4096
            truncated = P8View.new(hot, P8_PAD.to_i64, (hot_bytes - 4096).to_i64)
            op.attention_p8(q, k, v, truncated, prefix, count - 1, actual, scratch_p8)
          else
            # Views cannot be empty. Request one row beyond the single hot row.
            op.attention_p8(q, k, v, hot_view, prefix, count, actual, scratch_p8)
          end
        end
        op.attention_p8(q, k, v, hot_view, prefix, count - 1, actual, scratch_p8)
        op.attention(q, k, v, dense_view, count - 1, expected, scratch_dense)
      ensure
        enc.end_encoding
      end
      cmd.commit_and_wait
      bypass = planes == 1 || ML::Dory2::Metal::Ops.p8_fusion_selected_for_spec?
      first_plane = Slice.new(scratch.contents.as(UInt8*) + P8_PAD, ML::Dory2::Metal::Ops::ATTENTION_PARTIAL_FLOATS * 4)
      first_plane.all? { |byte| byte == 0xa5_u8 }.should eq(bypass)
      2048.times do |i|
        hot_final[i].should eq(source[final_row * 2048 + i])
        dense_final[i].should eq(source[final_row * 2048 + i])
      end
      p8_check_blocks(scratch, work_floats, count, targeted) if ML::Dory2::Metal::Ops.gqa_block_planes(count) > 0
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
    it "matches separate fold and merge bitwise across partial SIMD tiles and 64 block planes" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && path
      lease = ML::Metal::ProcessLease.acquire
      weights = nil.as(ML::Dory2::Metal::Weights?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        weights = ML::Dory2::Metal::Weights.new(path)
        {4096, 4097, 8193, 12289, 16385, 20495, 65537, 262143, 262144}.each do |count|
          p8_reduction_probe(weights, count)
        end
        pending!("Device selected the separate P8 fallback") unless ML::Dory2::Metal::Ops.p8_fusion_selected_for_spec?
      ensure
        weights.try &.close
        lease.close
      end
    end

    it "routes exact half bits through every exception slot and ignores padded payloads" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        # Bypass both packers. Each group of four corrections belongs to one
        # lane. Include signed zero, subnormals and both finite extremes.
        payload = {0x8000_u16, 0x0001_u16, 0x7bff_u16, 0xbf5a_u16,
                   0x0000_u16, 0x83ff_u16, 0xfbff_u16, 0x3c81_u16}
        levels = P8Codec.levels.map { |level| P8Ref.round_f16(level) }
        {false, true}.each do |compact|
          stride = compact ? P8Codec::COMPACT_HEAD_BYTES : P8Codec::HEAD_BYTES
          capacity = compact ? 4 : 8
          packed = Bytes.new((capacity + 1) * stride, 0xa5_u8)
          expected = Array(UInt16).new((capacity + 1) * 128)
          (0..capacity).each do |count|
            offset = count * stride
            128.times do |i|
              code = ((i * 37 + count * 13) & 255).to_u8
              packed[offset + i] = code
              expected << levels[code]
            end
            IO::ByteFormat::LittleEndian.encode(0.0_f32, packed[offset + 128, 4])
            IO::ByteFormat::LittleEndian.encode(1.0_f32, packed[offset + 132, 4])
            packed[offset + 136, capacity].fill(255_u8)
            count.times do |slot|
              channel = slot < 4 ? slot : 120 + slot
              bits = payload[slot]
              packed[offset + 136 + slot] = channel.to_u8
              expected[count * 128 + channel] = bits
              if compact
                packed[offset + channel] = (bits & 255).to_u8
                packed[offset + 140 + slot] = (bits >> 8).to_u8
              else
                IO::ByteFormat::LittleEndian.encode(bits, packed[offset + 144 + 2 * slot, 2])
              end
            end
          end
          p8_unpack_probe(expected, packed, compact)
          p8_unpack_probe(expected, packed, compact, sparse: true) unless compact
        end
      ensure
        lease.close
      end
    end

    it "unpacks exact halves and matches dense attention across cold and hot boundaries" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && path
      lease = ML::Metal::ProcessLease.acquire
      weights = nil.as(ML::Dory2::Metal::Weights?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        weights = ML::Dory2::Metal::Weights.new(path)
        {false, true}.each do |compact|
          # Read all 256 Gaussian levels, including codes not selected by
          # the fixtures. Unit sigma and zero mean isolate the staged LUT.
          stride = compact ? P8Codec::COMPACT_HEAD_BYTES : P8Codec::HEAD_BYTES
          codes = Bytes.new(2 * stride)
          2.times do |head|
            offset = head * stride
            128.times { |i| codes[offset + i] = (head * 128 + i).to_u8 }
            IO::ByteFormat::LittleEndian.encode(1.0_f32, codes[offset + 132, 4])
            codes[offset + 136, compact ? 4 : 8].fill(255_u8)
          end
          p8_unpack_probe(P8Codec.levels.map { |level| P8Ref.round_f16(level) }, codes, compact)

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
          p8_unpack_probe(restored, packed, compact)
          { {4096, 4089}, {4097, 4089}, {4111, 4098}, {16387, 16375}, {16400, 16385}, {262144, 262137} }.each do |(count, cold)|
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
          p8_unpack_probe(restored, packed, compact)
          p8_attention_probe(weights, source, restored, packed, 4111, 4098, compact, refined: true)
        end

        # One-hot queries make the first triple set all peaks to 8 times
        # the score scale. In the second triple only the last key raises
        # one head, rotating across KV groups. The next triple contains
        # ties, then rows 2..4 all fall strictly below every peak.
        source = p8_refined_fixture
        7.times do |row|
          8.times do |kv|
            key = Slice.new(source.to_unsafe + (row * 16 + kv) * 128, 128)
            key.fill(0_u16)
            3.times do |head|
              level = row == 0 ? 8 : (row == 5 && head == kv % 3 ? 12 : row + 1)
              key[head] = P8Ref.round_f16(level.to_f32)
            end
          end
        end
        restored = source.dup
        P8Ref.reconstruct!(Slice.new(restored.to_unsafe, restored.size), 7, 16, 0, 16, 8,
          keep_outliers: true, refine: true)
        7.times do |row|
          8.times do |kv|
            offset = (row * 16 + kv) * 128
            restored[offset, 3].should eq(source[offset, 3])
          end
        end
        {false, true}.each do |compact|
          row_bytes = compact ? P8Codec::COMPACT_ROW_BYTES : P8Codec::ROW_BYTES
          packed = Bytes.new(7 * row_bytes)
          P8Codec.pack!(Slice.new(source.to_unsafe, source.size), packed, compact: compact, refine: true)
          p8_attention_probe(weights, source, restored, packed, 32784, 32768, compact, refined: true, one_hot: true)
        end

        # Exercise the long decode path with a cold/hot transition just
        # before a 256-key block, near the 16K boundary, and with a partial
        # final block. The selected edge rows carry significant softmax mass.
        {false, true}.each do |compact|
          source = p8_long_refined_fixture(compact)
          plain = source.dup
          restored = source.dup
          P8Ref.reconstruct!(Slice.new(plain.to_unsafe, plain.size), 7, 16, 0, 16, 8, keep_outliers: true)
          P8Ref.reconstruct!(Slice.new(restored.to_unsafe, restored.size), 7, 16, 0, 16, 8,
            keep_outliers: true, refine: true)
          head_bytes = compact ? P8Codec::COMPACT_HEAD_BYTES : P8Codec::HEAD_BYTES
          row_bytes = compact ? P8Codec::COMPACT_ROW_BYTES : P8Codec::ROW_BYTES
          capacity = compact ? 4 : 8
          original = Bytes.new(7 * row_bytes)
          packed = Bytes.new(7 * row_bytes)
          P8Codec.pack!(Slice.new(source.to_unsafe, source.size), original, compact: compact)
          P8Codec.pack!(Slice.new(source.to_unsafe, source.size), packed, compact: compact, refine: true)
          most_tails = 0
          added = 0
          (7 * 16).times do |head|
            offset = head * head_bytes + 136
            before = (0...capacity).count { |i| original[offset + i] != 255_u8 }
            after = (0...capacity).count { |i| packed[offset + i] != 255_u8 }
            after.should be >= before
            most_tails = Math.max(most_tails, before)
            added += after - before
          end
          most_tails.should eq(capacity)
          added.should be > 0
          restored.each_with_index do |bits, i|
            bits.should eq(source[i]) if bits != plain[i]
          end
          p8_unpack_probe(restored, packed, compact)
          { {16384, 16127}, {16387, 16385}, {16641, 16385} }.each do |(count, cold)|
            p8_attention_probe(weights, source, restored, packed, count, cold, compact, targeted: true, refined: true)
          end
          # The final split of 65,664 keys has an eight-row last block.
          # Exercise exactly one triple, both tail lengths, a second full
          # triple, and the handoff to hot KV before comparing block words.
          (3..7).each do |span|
            p8_attention_probe(weights, source, restored, packed, 65664, 65656 + span, compact,
              targeted: true, refined: true)
          end
          # Check the same arithmetic on both sides of the Compact cutoff
          # while reusing the pipeline cache in a single process.
          if compact
            {32767, 32768}.each do |cold|
              p8_attention_probe(weights, source, restored, packed, 32771, cold, compact,
                targeted: true, refined: true)
            end
          end

          # The last split covers ceil(count / 16) rows in 256-row tiles.
          # Counts 4096/4097 cross the full-tile boundary. The first three
          # short suffixes put 1/2/3 hot rows in the final tile; the next
          # three put 1/2/3 cold rows followed by one hot row in that tile.
          # Also exercise total lengths 256/257 and cold spans of 31/32/33
          # rows in a final tile. The targeted fixture gives the boundary and
          # final rows significant mass in the independently dense oracle.
          {
            {256, 255}, {257, 255},
            {4096, 4095},
            {4097, 4096}, {4113, 4111}, {4129, 4126},
            {4113, 4112}, {4129, 4128}, {4145, 4144},
            {4640, 4637}, {4640, 4638}, {4640, 4639},
          }.each do |(count, cold)|
            p8_attention_probe(weights, source, restored, packed, count, cold, compact, targeted: true, refined: true)
          end
        end
      ensure
        weights.try &.close
        lease.close
      end
    end
  end
{% end %}
