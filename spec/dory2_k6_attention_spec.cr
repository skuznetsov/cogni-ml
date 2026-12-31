require "spec"
require "../scripts/dory2_reference/qbit_reconstruction"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/k6_attention"
  require "../src/ml/metal/process_lease"

  private alias K6View = ML::Dory2::View
  private alias K6Rows = ML::Dory2::Metal::Rows
  private alias K6Prefix = ML::Dory2::Metal::K6Prefix
  private alias K6Ops = ML::Dory2::Metal::Ops
  private alias K6Half = ML::GGUF::Inkling2ColdP4Codec
  private alias K6Ref = Dory2Reference::QBitReconstruction

  private K6_PAGE_ROWS       =     64
  private K6_PAGE_HEAD_BYTES = 13_824
  private K6_PAGE_BYTES      = 8 * K6_PAGE_HEAD_BYTES
  private K6_HEADER_BYTES    =                     512
  private K6_RECORD_BYTES    =                     208
  private K6_GUARD           =                      64
  private K6_SCORE_SCALE     = 0.08838834764831845_f64

  private def k6_half(bits : UInt16) : Float32
    K6Half.fp16_to_f32(bits)
  end

  private def k6_half_bits(value : Float32) : UInt16
    K6Ref.round_f16(value)
  end

  # Round a nonnegative quantizer coordinate to nearest, ties to even. Keeping
  # this oracle independent of the Metal packer catches both rounding and
  # packing-lane mistakes.
  private def k6_rint(value : Float32) : Int32
    lower = value.floor.to_i32
    fraction = value - lower.to_f32
    return lower if fraction < 0.5_f32
    return lower + 1 if fraction > 0.5_f32
    lower.even? ? lower : lower + 1
  end

  private def k6_quant_code(value : Float32, minimum : Float32, scale : Float32) : UInt8
    return 0_u8 if scale == 0.0_f32
    k6_rint((value - minimum) / scale).clamp(0, 63).to_u8
  end

  private def k6_put_u16(bytes : Bytes, offset : Int32, value : UInt16) : Nil
    IO::ByteFormat::LittleEndian.encode(value, bytes[offset, 2])
  end

  private def k6_pack_codes!(bytes : Bytes, offset : Int32, codes : Array(UInt8)) : Nil
    32.times do |lane|
      low_word = 0_u16
      high_byte = 0_u8
      4.times do |component|
        code = codes[lane * 4 + component]
        low_word |= (code & 0x0f_u8).to_u16 << (component * 4)
        high_byte |= ((code >> 4) & 0x03_u8) << (component * 2)
      end
      k6_put_u16(bytes, offset + lane * 2, low_word)
      bytes[offset + 64 + lane] = high_byte
    end
  end

  private def k6_fixture(rows : Int32) : Array(UInt16)
    Array(UInt16).new(rows * 2048) do |i|
      channel = i % 128
      head = i // 128 % 16
      row = i // 2048
      if head < 8
        kv = head
        value = if channel == 0
                  (((row * 17 + kv * 29) % 257) - 128).to_f32 / 64.0_f32
                elsif channel % 19 == 0
                  (kv + channel % 5 + 1).to_f32 / 16.0_f32
                else
                  noise = ((row * 31 + channel * 37 + kv * 23 + row // 7 * 11) % 257) - 128
                  scale = {0.0078125_f32, 0.03125_f32, 0.125_f32, 0.5_f32}[kv % 4]
                  noise.to_f32 * scale / 64.0_f32
                end
        k6_half_bits(value)
      else
        kv = head - 8
        noise = ((row * 29 + channel * 11 + kv * 37 + row // 5 * 13) % 129) - 64
        k6_half_bits(noise.to_f32 / 32.0_f32)
      end
    end
  end

  private def k6_half_at(source : Array(UInt16), row : Int32, head : Int32, channel : Int32) : UInt16
    source[row * 2048 + head * 128 + channel]
  end

  private def k6_reference_pack(source : Array(UInt16), rows : Int32) : Bytes
    pages = (rows + K6_PAGE_ROWS - 1) // K6_PAGE_ROWS
    packed = Bytes.new(pages * K6_PAGE_BYTES, 0_u8)
    pages.times do |page_index|
      page_first = page_index * K6_PAGE_ROWS
      page_rows = Math.min(K6_PAGE_ROWS, rows - page_first)
      8.times do |kv_head|
        head_base = page_index * K6_PAGE_BYTES + kv_head * K6_PAGE_HEAD_BYTES
        k_mins = Array(Float32).new(128, 0.0_f32)
        k_scales = Array(Float32).new(128, 0.0_f32)
        128.times do |channel|
          min_bits = k6_half_at(source, page_first, kv_head, channel)
          min_value = k6_half(min_bits)
          max_value = min_value
          (1...page_rows).each do |offset|
            value = k6_half(k6_half_at(source, page_first + offset, kv_head, channel))
            if value < min_value
              min_bits = k6_half_at(source, page_first + offset, kv_head, channel)
              min_value = value
            end
            max_value = value if value > max_value
          end
          scale_bits = k6_half_bits((max_value - min_value) / 63.0_f32)
          scale = k6_half(scale_bits)
          k6_put_u16(packed, head_base + channel * 2, min_bits)
          k6_put_u16(packed, head_base + 256 + channel * 2, scale_bits)
          k_mins[channel] = min_value
          k_scales[channel] = scale
        end

        page_rows.times do |row_offset|
          row = page_first + row_offset
          record = head_base + K6_HEADER_BYTES + row_offset * K6_RECORD_BYTES
          k_codes = Array(UInt8).new(128) do |channel|
            value = k6_half(k6_half_at(source, row, kv_head, channel))
            k6_quant_code(value, k_mins[channel], k_scales[channel])
          end
          v_codes = Array(UInt8).new(128, 0_u8)
          4.times do |group|
            first_channel = group * 32
            first_bits = k6_half_at(source, row, kv_head + 8, first_channel)
            min_bits = first_bits
            min_value = k6_half(first_bits)
            max_value = min_value
            (1...32).each do |within_group|
              bits = k6_half_at(source, row, kv_head + 8, first_channel + within_group)
              value = k6_half(bits)
              if value < min_value
                min_bits = bits
                min_value = value
              end
              max_value = value if value > max_value
            end
            scale_bits = k6_half_bits((max_value - min_value) / 63.0_f32)
            scale = k6_half(scale_bits)
            k6_put_u16(packed, record + 192 + group * 2, min_bits)
            k6_put_u16(packed, record + 200 + group * 2, scale_bits)
            32.times do |within_group|
              value = k6_half(k6_half_at(source, row, kv_head + 8, first_channel + within_group))
              v_codes[first_channel + within_group] = k6_quant_code(value, min_value, scale)
            end
          end
          k6_pack_codes!(packed, record, k_codes)
          k6_pack_codes!(packed, record + 96, v_codes)
        end
      end
    end
    packed
  end

  private def k6_compare_defined_pack_bytes(actual : Bytes, expected : Bytes, rows : Int32) : Nil
    pages = (rows + K6_PAGE_ROWS - 1) // K6_PAGE_ROWS
    actual.size.should eq(expected.size)
    pages.times do |page_index|
      page_rows = Math.min(K6_PAGE_ROWS, rows - page_index * K6_PAGE_ROWS)
      8.times do |kv_head|
        base = page_index * K6_PAGE_BYTES + kv_head * K6_PAGE_HEAD_BYTES
        actual[base, K6_HEADER_BYTES].should eq(expected[base, K6_HEADER_BYTES])
        page_rows.times do |row_offset|
          record = base + K6_HEADER_BYTES + row_offset * K6_RECORD_BYTES
          actual[record, K6_RECORD_BYTES].should eq(expected[record, K6_RECORD_BYTES])
        end
      end
    end
  end

  private def k6_code_at(packed : Bytes, row : Int32, kv_head : Int32,
                         channel : Int32, *, value : Bool = false) : UInt8
    page = row // K6_PAGE_ROWS
    in_page = row % K6_PAGE_ROWS
    head_base = page * K6_PAGE_BYTES + kv_head * K6_PAGE_HEAD_BYTES
    record = head_base + K6_HEADER_BYTES + in_page * K6_RECORD_BYTES
    segment = record + (value ? 96 : 0)
    lane = channel // 4
    component = channel % 4
    low = IO::ByteFormat::LittleEndian.decode(UInt16, packed[segment + lane * 2, 2])
    high = packed[segment + 64 + lane]
    (((low >> (component * 4)) & 0x0f_u16).to_u8) |
      (((high >> (component * 2)) & 0x03_u8) << 4)
  end

  private def k6_reference_key(packed : Bytes, row : Int32, kv_head : Int32, channel : Int32) : Float32
    page = row // K6_PAGE_ROWS
    head_base = page * K6_PAGE_BYTES + kv_head * K6_PAGE_HEAD_BYTES
    minimum = k6_half(IO::ByteFormat::LittleEndian.decode(UInt16, packed[head_base + channel * 2, 2]))
    scale = k6_half(IO::ByteFormat::LittleEndian.decode(UInt16, packed[head_base + 256 + channel * 2, 2]))
    minimum + scale * k6_code_at(packed, row, kv_head, channel)
  end

  private def k6_reference_value(packed : Bytes, row : Int32, kv_head : Int32, channel : Int32) : Float32
    page = row // K6_PAGE_ROWS
    head_base = page * K6_PAGE_BYTES + kv_head * K6_PAGE_HEAD_BYTES
    record = head_base + K6_HEADER_BYTES + (row % K6_PAGE_ROWS) * K6_RECORD_BYTES
    group = channel // 32
    minimum = k6_half(IO::ByteFormat::LittleEndian.decode(UInt16, packed[record + 192 + group * 2, 2]))
    scale = k6_half(IO::ByteFormat::LittleEndian.decode(UInt16, packed[record + 200 + group * 2, 2]))
    k6_half(k6_half_bits(minimum + scale * k6_code_at(packed, row, kv_head, channel, value: true)))
  end

  private def k6_query : Array(Float32)
    Array(Float32).new(3072) do |i|
      head = i // 128
      channel = i % 128
      if channel == 0
        head.even? ? 3.0_f32 : -2.75_f32
      else
        (((head * 43 + channel * 31 + channel // 9 * 7) % 127) - 63).to_f32 / 2048.0_f32
      end
    end
  end

  private def k6_attention_reference(source : Array(UInt16), packed : Bytes, query : Array(Float32),
                                     cold_rows : Int32, pos : Int32) : Array(Float64)
    output = Array(Float64).new(3072, 0.0_f64)
    8.times do |kv_head|
      3.times do |subhead|
        query_head = kv_head * 3 + subhead
        scores = Array(Float64).new(pos + 1) do |row|
          dot = 0.0_f64
          128.times do |channel|
            key = if row < cold_rows
                    k6_reference_key(packed, row, kv_head, channel).to_f64
                  else
                    k6_half(k6_half_at(source, row, kv_head, channel)).to_f64
                  end
            dot += query[query_head * 128 + channel].to_f64 * key
          end
          dot * K6_SCORE_SCALE
        end
        peak = scores.max
        weights = scores.map { |score| Math.exp(score - peak) }
        denominator = weights.sum
        128.times do |channel|
          numerator = 0.0_f64
          (pos + 1).times do |row|
            value = if row < cold_rows
                      k6_reference_value(packed, row, kv_head, channel).to_f64
                    else
                      k6_half(k6_half_at(source, row, kv_head + 8, channel)).to_f64
                    end
            numerator += weights[row] * value
          end
          output[query_head * 128 + channel] = numerator / denominator
        end
      end
    end
    output
  end

  private def k6_source_view(source : Array(UInt16), rows : Int32,
                             buffers : Array(ML::MetalBuffer)) : K6View
    bytes = rows * 4096
    buffer = ML::MetalBuffer.new((bytes + 2 * K6_GUARD).to_i64)
    buffers << buffer
    raw = buffer.contents.as(UInt8*)
    Slice.new(raw, buffer.size.to_i32).fill(0xa5_u8)
    (raw + K6_GUARD).as(UInt16*).copy_from(source.to_unsafe, bytes // 2)
    K6View.new(buffer, K6_GUARD.to_i64, bytes.to_i64)
  end

  private def k6_guard(view : K6View, payload_bytes : Int32) : Nil
    raw = view.buffer.contents.as(UInt8*)
    K6_GUARD.times do |i|
      raw[i].should eq(0xa5_u8)
      raw[K6_GUARD + payload_bytes + i].should eq(0xa5_u8)
    end
  end

  private def k6_read(view : K6View) : Bytes
    copy = ML::MetalBuffer.new(view.size)
    begin
      ML::Metal::Dispatch.execute_blit do |blit|
        blit.copy_buffer(view.buffer, view.offset.to_i32, copy, 0, view.size.to_i32)
      end
      Slice.new(copy.contents.as(UInt8*), view.size.to_i32).dup
    ensure
      copy.release
    end
  end

  private def k6_attention_probe(weights : ML::Dory2::Metal::Weights) : Nil
    cold_rows = 4033
    pos = 4096
    full_source = k6_fixture(pos + 1)
    prefix_view = k6_source_view(full_source, cold_rows, [] of ML::MetalBuffer)
    prefix = nil.as(K6Prefix?)
    hot = nil.as(ML::MetalBuffer?)
    input = nil.as(ML::MetalBuffer?)
    output = nil.as(ML::MetalBuffer?)
    scratch = nil.as(ML::MetalBuffer?)
    buffers = [] of ML::MetalBuffer
    begin
      buffers << prefix_view.buffer
      prefix = K6Prefix.pack(prefix_view, cold_rows)
      prefix.not_nil!.rows.should eq(cold_rows)
      prefix.not_nil!.packed.size.should eq(K6Prefix.bytes_for(cold_rows))
      expected_packed = k6_reference_pack(full_source, cold_rows)

      hot_rows = pos - cold_rows + 1
      hot = ML::MetalBuffer.new((hot_rows * 4096).to_i64)
      buffers << hot.not_nil!
      hot_ptr = hot.not_nil!.contents.as(UInt16*)
      (hot_rows * 2048).times { |i| hot_ptr[i] = 0x7e01_u16 }
      (pos - cold_rows).times do |row_offset|
        source_row = cold_rows + row_offset
        (hot_ptr + row_offset * 2048).copy_from(full_source.to_unsafe + source_row * 2048, 2048)
      end

      query = k6_query
      final_start = pos * 2048
      input_values = Array(Float32).new(11264, 0.0_f32)
      3072.times { |i| input_values[i] = query[i] }
      8.times do |kv|
        128.times do |channel|
          input_values[3072 + kv * 128 + channel] = k6_half(full_source[final_start + kv * 128 + channel])
          input_values[4096 + kv * 128 + channel] = k6_half(full_source[final_start + (kv + 8) * 128 + channel])
        end
      end
      input = ML::MetalBuffer.from_array(input_values)
      buffers << input.not_nil!
      input_view = K6View.new(input.not_nil!)
      columns = ->(offset : Int32, width : Int32) {
        K6Rows.new(input_view.slice(offset, width), 1, width, 11264)
      }
      q = columns.call(0, 3072)
      k = columns.call(3072, 1024)
      v = columns.call(4096, 1024)

      output = ML::MetalBuffer.new(3072_i64 * 4)
      buffers << output.not_nil!
      output_view = K6View.new(output.not_nil!)
      actual = K6Rows.new(output_view, 1, 3072, 3072)
      planes = (pos + 4096) // 4096
      scratch_bytes = (planes + 1) * K6Ops::ATTENTION_PARTIAL_FLOATS * 4
      scratch = ML::MetalBuffer.new(scratch_bytes.to_i64)
      buffers << scratch.not_nil!
      scratch_view = K6View.new(scratch.not_nil!)

      cmd = ML::Metal::CommandBuffer.new
      enc = ML::Metal::ComputeEncoder.new(cmd)
      begin
        op = K6Ops.new(enc, weights, decode_rows: true)
        expect_raises(ArgumentError) do
          op.attention_k6(q, k, v, K6View.new(hot.not_nil!), prefix.not_nil!, cold_rows - 1, actual, scratch_view)
        end
        expect_raises(ArgumentError) do
          op.attention_k6(q, k, v, K6View.new(hot.not_nil!), prefix.not_nil!, pos, actual,
            scratch_view.slice(0, scratch_bytes // 4 - 1))
        end
        op.attention_k6(q, k, v, K6View.new(hot.not_nil!), prefix.not_nil!, pos, actual, scratch_view)
      ensure
        enc.end_encoding
      end
      cmd.commit_and_wait

      expected = k6_attention_reference(full_source, expected_packed, query, cold_rows, pos)
      got = output.not_nil!.contents.as(Float32*)
      3072.times do |i|
        got[i].finite?.should be_true
        reference = expected[i]
        delta = (got[i].to_f64 - reference).abs
        unless delta <= 0.00035_f64 + 0.00035_f64 * reference.abs
          raise "K6 attention mismatch at output=#{i}: #{got[i]} != #{reference} (delta #{delta})"
        end
      end
      # The final FP16 row is appended at the hot-relative position. Its
      # sentinel must not survive, and the 63 prior suffix rows stay intact.
      hot_ptr = hot.not_nil!.contents.as(UInt16*)
      (hot_rows - 1).times do |row_offset|
        2048.times do |i|
          hot_ptr[row_offset * 2048 + i].should eq(full_source[(cold_rows + row_offset) * 2048 + i])
        end
      end
      2048.times do |i|
        hot_ptr[(hot_rows - 1) * 2048 + i].should eq(full_source[final_start + i])
      end
    ensure
      prefix.try &.packed.buffer.release
      buffers.reverse_each &.release
    end
  end

  describe "Dory2 native K6 attention" do
    it "matches independently quantized K/V bytes across a partial 64-row page" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      prefix = nil.as(K6Prefix?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        source = k6_fixture(65)
        source_view = k6_source_view(source, 65, buffers)
        expected = k6_reference_pack(source, 65)
        prefix = K6Prefix.pack(source_view, 65)
        prefix.not_nil!.rows.should eq(65)
        K6Prefix.bytes_for(1).should eq(K6_PAGE_BYTES)
        K6Prefix.bytes_for(64).should eq(K6_PAGE_BYTES)
        K6Prefix.bytes_for(65).should eq(2 * K6_PAGE_BYTES)
        prefix.not_nil!.packed.size.should eq(expected.size)
        k6_compare_defined_pack_bytes(k6_read(prefix.not_nil!.packed), expected, 65)
        k6_guard(source_view, 65 * 4096)
        expect_raises(ArgumentError) { K6Prefix.pack(source_view, 0) }

        nonfinite_source = k6_fixture(1)
        nonfinite_source[0] = 0x7c00_u16
        nonfinite_view = k6_source_view(nonfinite_source, 1, buffers)
        expect_raises(ArgumentError) { K6Prefix.pack(nonfinite_view, 1).packed.buffer.release }

        overflow_source = k6_fixture(1)
        overflow_source[8 * 128] = 0xfbff_u16     # -65504 in V group zero
        overflow_source[8 * 128 + 1] = 0x7bff_u16 # +65504; half scale rounds to 2080
        overflow_view = k6_source_view(overflow_source, 1, buffers)
        expect_raises(ArgumentError) { K6Prefix.pack(overflow_view, 1).packed.buffer.release }
      ensure
        prefix.try &.packed.buffer.release
        buffers.reverse_each &.release
        lease.close
      end
    end

    it "matches FP64 attention across a shifted partial page, FP16 hot suffix, and the 4096 boundary" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && path
      lease = ML::Metal::ProcessLease.acquire
      weights = nil.as(ML::Dory2::Metal::Weights?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        weights = ML::Dory2::Metal::Weights.new(path)
        k6_attention_probe(weights.not_nil!)
      ensure
        weights.try &.close
        lease.close
      end
    end
  end
{% end %}
