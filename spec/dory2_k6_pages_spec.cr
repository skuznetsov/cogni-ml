require "spec"
require "../scripts/dory2_reference/qbit_reconstruction"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/k6_pages_attention"
  require "../src/ml/metal/process_lease"

  private alias K6PagesView = ML::Dory2::View
  private alias K6PagesRows = ML::Dory2::Metal::Rows
  private alias K6PagesPrefix = ML::Dory2::Metal::K6PagesPrefix
  private alias K6PagesOps = ML::Dory2::Metal::Ops
  private alias K6PagesHalf = ML::GGUF::Inkling2ColdP4Codec
  private alias K6PagesRef = Dory2Reference::QBitReconstruction

  private K6P_ROWS        =                      64
  private K6P_HEADS       =                       8
  private K6P_CHANNELS    =                     128
  private K6P_ROW_VALUES  =                    2048
  private K6P_ROW_BYTES   =                    4096
  private K6P_MAP_ENTRY   =                       4
  private K6P_FOUR_BYTES  =                   9_728
  private K6P_SIX_BYTES   =                  13_824
  private K6P_WIDE_BYTES  =                  32_768
  private K6P_GUARD       =                      64
  private K6P_SCALE       = 0.08838834764831845_f64
  private K6P_QUERY_ROWS  =                       8
  private K6P_QUERY_HEADS =                      24

  private def k6p_half(bits : UInt16) : Float32
    K6PagesHalf.fp16_to_f32(bits)
  end

  private def k6p_half_bits(value : Float32) : UInt16
    K6PagesRef.round_f16(value)
  end

  private def k6p_rint(value : Float32) : Int32
    lower = value.floor.to_i32
    fraction = value - lower.to_f32
    return lower if fraction < 0.5_f32
    return lower + 1 if fraction > 0.5_f32
    lower.even? ? lower : lower + 1
  end

  private def k6p_code(value : Float32, minimum : Float32, scale : Float32, maximum : Int32) : UInt8
    return 0_u8 if scale == 0.0_f32
    k6p_rint((value - minimum) / scale).clamp(0, maximum).to_u8
  end

  private def k6p_put_u16(bytes : Bytes, offset : Int32, bits : UInt16) : Nil
    IO::ByteFormat::LittleEndian.encode(bits, bytes[offset, 2])
  end

  private def k6p_get_u16(bytes : Bytes, offset : Int32) : UInt16
    IO::ByteFormat::LittleEndian.decode(UInt16, bytes[offset, 2])
  end

  private def k6p_half_at(source : Array(UInt16), row : Int32, head : Int32, channel : Int32) : UInt16
    source[row * K6P_ROW_VALUES + head * K6P_CHANNELS + channel]
  end

  private def k6p_fixture(rows : Int32) : Array(UInt16)
    Array(UInt16).new(rows * K6P_ROW_VALUES) do |i|
      channel = i % K6P_CHANNELS
      head = i // K6P_CHANNELS % 16
      row = i // K6P_ROW_VALUES
      if head < K6P_HEADS
        kv = head
        coarse = ((row * 29 + kv * 41 + channel * 17 + channel // 7 * 13) % 257) - 128
        value = if channel % 23 == 0
                  (kv.to_f32 - 3.0_f32) * 0.375_f32 + row.to_f32 / 256.0_f32
                else
                  coarse.to_f32 * {0.0078125_f32, 0.03125_f32, 0.125_f32, 0.375_f32}[kv % 4] / 16.0_f32
                end
      else
        kv = head - K6P_HEADS
        coarse = ((row * 31 + kv * 19 + channel * 11 + channel // 9 * 7) % 193) - 96
        value = if channel % 29 == 0
                  (kv.to_f32 - 2.5_f32) * 0.1875_f32 - row.to_f32 / 512.0_f32
                else
                  coarse.to_f32 * {0.015625_f32, 0.0625_f32, 0.25_f32, 0.5_f32}[kv % 4] / 32.0_f32
                end
      end
      k6p_half_bits(value)
    end
  end

  private def k6p_query : Array(Float32)
    Array(Float32).new(3072) do |i|
      head = i // K6P_CHANNELS
      channel = i % K6P_CHANNELS
      if channel == 0
        head.even? ? 3.0_f32 : -2.75_f32
      else
        (((head * 43 + channel * 31 + channel // 9 * 7) % 127) - 63).to_f32 / 2048.0_f32
      end
    end
  end

  # Eight distinct full query vectors. Every scalar includes its query row,
  # KV head, GQA subhead, and channel so no head or channel can silently reuse
  # another query during projected-K scoring.
  private def k6p_query_batch : Array(Float32)
    Array(Float32).new(K6P_QUERY_ROWS * 3072) do |i|
      query_row = i // 3072
      query_head = i // K6P_CHANNELS % K6P_QUERY_HEADS
      kv_head = query_head // 3
      subhead = query_head % 3
      channel = i % K6P_CHANNELS
      code = (query_row * 977 + kv_head * 233 + subhead * 71 + channel * 37 + channel // 7 * 11) % 8191
      (code - 4095).to_f32 / 4096.0_f32
    end
  end

  private def k6p_modes(rows : Int32) : Array(UInt8)
    pages = (rows + K6P_ROWS - 1) // K6P_ROWS
    sequence = {4_u8, 6_u8, 16_u8, 4_u8, 6_u8, 16_u8, 4_u8, 6_u8}
    Array(UInt8).new(pages * K6P_HEADS) { |i| sequence[(i + i // K6P_HEADS) % K6P_HEADS] }
  end

  private def k6p_mode_tag(mode : UInt8) : UInt32
    case mode
    when  4_u8 then 0_u32
    when  6_u8 then 1_u32
    when 16_u8 then 2_u32
    else            raise ArgumentError.new("Invalid K6 page mode")
    end
  end

  private def k6p_mode_bytes(mode : UInt8) : Int32
    case mode
    when  4_u8 then K6P_FOUR_BYTES
    when  6_u8 then K6P_SIX_BYTES
    when 16_u8 then K6P_WIDE_BYTES
    else            raise ArgumentError.new("Invalid K6 page mode")
    end
  end

  private def k6p_bytes_for(rows : Int32, modes : Array(UInt8)) : Int32
    pages = (rows + K6P_ROWS - 1) // K6P_ROWS
    unless rows > 0 && modes.size == pages * K6P_HEADS
      raise ArgumentError.new("Invalid K6 page shape")
    end
    total = pages * K6P_HEADS * K6P_MAP_ENTRY
    modes.each { |mode| total += k6p_mode_bytes(mode) }
    total
  end

  private def k6p_pack_nibbles!(bytes : Bytes, offset : Int32, codes : Array(UInt8)) : Nil
    K6P_CHANNELS.times do |channel|
      shift = channel.odd? ? 4 : 0
      bytes[offset + channel // 2] |= codes[channel] << shift
    end
  end

  private def k6p_pack_six_codes!(bytes : Bytes, offset : Int32, codes : Array(UInt8)) : Nil
    32.times do |lane|
      low_word = 0_u16
      high_byte = 0_u8
      4.times do |component|
        code = codes[lane * 4 + component]
        low_word |= (code & 0x0f_u8).to_u16 << (component * 4)
        high_byte |= ((code >> 4) & 0x03_u8) << (component * 2)
      end
      k6p_put_u16(bytes, offset + lane * 2, low_word)
      bytes[offset + 64 + lane] = high_byte
    end
  end

  private def k6p_reference_four!(packed : Bytes, base : Int32, source : Array(UInt16),
                                  first_row : Int32, page_rows : Int32, head : Int32) : Nil
    minima = Array(Float32).new(K6P_CHANNELS, 0.0_f32)
    scales = Array(Float32).new(K6P_CHANNELS, 0.0_f32)
    K6P_CHANNELS.times do |channel|
      min_bits = k6p_half_at(source, first_row, head, channel)
      minimum = k6p_half(min_bits)
      maximum = minimum
      (1...page_rows).each do |r|
        bits = k6p_half_at(source, first_row + r, head, channel)
        value = k6p_half(bits)
        if value < minimum
          min_bits = bits
          minimum = value
        end
        maximum = value if value > maximum
      end
      scale_bits = k6p_half_bits((maximum - minimum) / 15.0_f32)
      scale = k6p_half(scale_bits)
      k6p_put_u16(packed, base + channel * 2, min_bits)
      k6p_put_u16(packed, base + 256 + channel * 2, scale_bits)
      minima[channel] = minimum
      scales[channel] = scale
    end

    page_rows.times do |r|
      record = base + 512 + r * 144
      k_codes = Array(UInt8).new(K6P_CHANNELS) do |channel|
        value = k6p_half(k6p_half_at(source, first_row + r, head, channel))
        k6p_code(value, minima[channel], scales[channel], 15)
      end
      v_codes = Array(UInt8).new(K6P_CHANNELS, 0_u8)
      4.times do |group|
        first_channel = group * 32
        min_bits = k6p_half_at(source, first_row + r, head + K6P_HEADS, first_channel)
        minimum = k6p_half(min_bits)
        maximum = minimum
        (1...32).each do |within|
          bits = k6p_half_at(source, first_row + r, head + K6P_HEADS, first_channel + within)
          value = k6p_half(bits)
          if value < minimum
            min_bits = bits
            minimum = value
          end
          maximum = value if value > maximum
        end
        scale_bits = k6p_half_bits((maximum - minimum) / 15.0_f32)
        scale = k6p_half(scale_bits)
        k6p_put_u16(packed, record + 128 + group * 2, min_bits)
        k6p_put_u16(packed, record + 136 + group * 2, scale_bits)
        32.times do |within|
          value = k6p_half(k6p_half_at(source, first_row + r, head + K6P_HEADS, first_channel + within))
          v_codes[first_channel + within] = k6p_code(value, minimum, scale, 15)
        end
      end
      k6p_pack_nibbles!(packed, record, k_codes)
      k6p_pack_nibbles!(packed, record + 64, v_codes)
    end
  end

  private def k6p_reference_six!(packed : Bytes, base : Int32, source : Array(UInt16),
                                 first_row : Int32, page_rows : Int32, head : Int32) : Nil
    minima = Array(Float32).new(K6P_CHANNELS, 0.0_f32)
    scales = Array(Float32).new(K6P_CHANNELS, 0.0_f32)
    K6P_CHANNELS.times do |channel|
      min_bits = k6p_half_at(source, first_row, head, channel)
      minimum = k6p_half(min_bits)
      maximum = minimum
      (1...page_rows).each do |r|
        bits = k6p_half_at(source, first_row + r, head, channel)
        value = k6p_half(bits)
        if value < minimum
          min_bits = bits
          minimum = value
        end
        maximum = value if value > maximum
      end
      scale_bits = k6p_half_bits((maximum - minimum) / 63.0_f32)
      scale = k6p_half(scale_bits)
      k6p_put_u16(packed, base + channel * 2, min_bits)
      k6p_put_u16(packed, base + 256 + channel * 2, scale_bits)
      minima[channel] = minimum
      scales[channel] = scale
    end

    page_rows.times do |r|
      record = base + 512 + r * 208
      k_codes = Array(UInt8).new(K6P_CHANNELS) do |channel|
        value = k6p_half(k6p_half_at(source, first_row + r, head, channel))
        k6p_code(value, minima[channel], scales[channel], 63)
      end
      v_codes = Array(UInt8).new(K6P_CHANNELS, 0_u8)
      4.times do |group|
        first_channel = group * 32
        min_bits = k6p_half_at(source, first_row + r, head + K6P_HEADS, first_channel)
        minimum = k6p_half(min_bits)
        maximum = minimum
        (1...32).each do |within|
          bits = k6p_half_at(source, first_row + r, head + K6P_HEADS, first_channel + within)
          value = k6p_half(bits)
          if value < minimum
            min_bits = bits
            minimum = value
          end
          maximum = value if value > maximum
        end
        scale_bits = k6p_half_bits((maximum - minimum) / 63.0_f32)
        scale = k6p_half(scale_bits)
        k6p_put_u16(packed, record + 192 + group * 2, min_bits)
        k6p_put_u16(packed, record + 200 + group * 2, scale_bits)
        32.times do |within|
          value = k6p_half(k6p_half_at(source, first_row + r, head + K6P_HEADS, first_channel + within))
          v_codes[first_channel + within] = k6p_code(value, minimum, scale, 63)
        end
      end
      k6p_pack_six_codes!(packed, record, k_codes)
      k6p_pack_six_codes!(packed, record + 96, v_codes)
    end
  end

  private def k6p_reference_pack(source : Array(UInt16), rows : Int32, modes : Array(UInt8)) : Bytes
    total = k6p_bytes_for(rows, modes)
    packed = Bytes.new(total, 0_u8)
    pages = (rows + K6P_ROWS - 1) // K6P_ROWS
    cursor = pages * K6P_HEADS * K6P_MAP_ENTRY
    pages.times do |page|
      first_row = page * K6P_ROWS
      page_rows = Math.min(K6P_ROWS, rows - first_row)
      K6P_HEADS.times do |head|
        index = page * K6P_HEADS + head
        mode = modes[index]
        offset = cursor
        cursor += k6p_mode_bytes(mode)
        entry = offset.to_u32 | k6p_mode_tag(mode)
        IO::ByteFormat::LittleEndian.encode(entry, packed[index * K6P_MAP_ENTRY, K6P_MAP_ENTRY])
        case mode
        when 4_u8
          k6p_reference_four!(packed, offset, source, first_row, page_rows, head)
        when 6_u8
          k6p_reference_six!(packed, offset, source, first_row, page_rows, head)
        when 16_u8
          page_rows.times do |r|
            row_offset = offset + r * 512
            K6P_CHANNELS.times do |channel|
              k6p_put_u16(packed, row_offset + channel * 2,
                k6p_half_at(source, first_row + r, head, channel))
              k6p_put_u16(packed, row_offset + 256 + channel * 2,
                k6p_half_at(source, first_row + r, head + K6P_HEADS, channel))
            end
          end
        end
      end
    end
    packed
  end

  private def k6p_map_entry(packed : Bytes, index : Int32) : UInt32
    IO::ByteFormat::LittleEndian.decode(UInt32, packed[index * K6P_MAP_ENTRY, K6P_MAP_ENTRY])
  end

  private def k6p_tag_mode(entry : UInt32) : UInt8
    case entry & 3_u32
    when 0_u32 then 4_u8
    when 1_u32 then 6_u8
    when 2_u32 then 16_u8
    else            raise "Reserved K6 page mode tag"
    end
  end

  private def k6p_code4(packed : Bytes, offset : Int32, channel : Int32) : UInt8
    shift = channel.odd? ? 4 : 0
    (packed[offset + channel // 2] >> shift) & 0x0f_u8
  end

  private def k6p_code6(packed : Bytes, offset : Int32, channel : Int32) : UInt8
    lane = channel // 4
    component = channel % 4
    low = k6p_get_u16(packed, offset + lane * 2)
    high = packed[offset + 64 + lane]
    (((low >> (component * 4)) & 0x0f_u16).to_u8) |
      (((high >> (component * 2)) & 0x03_u8) << 4)
  end

  private def k6p_decode_value(packed : Bytes, row : Int32, head : Int32,
                               channel : Int32, *, value : Bool = false) : Float32
    page = row // K6P_ROWS
    row_in_page = row % K6P_ROWS
    entry = k6p_map_entry(packed, page * K6P_HEADS + head)
    mode = k6p_tag_mode(entry)
    base = (entry & 0xffff_fffc_u32).to_i32
    case mode
    when 4_u8
      if value
        record = base + 512 + row_in_page * 144
        code = k6p_code4(packed, record + 64, channel)
        group = channel // 32
        minimum = k6p_half(k6p_get_u16(packed, record + 128 + group * 2))
        scale = k6p_half(k6p_get_u16(packed, record + 136 + group * 2))
        k6p_half(k6p_half_bits(minimum + scale * code))
      else
        record = base + 512 + row_in_page * 144
        code = k6p_code4(packed, record, channel)
        minimum = k6p_half(k6p_get_u16(packed, base + channel * 2))
        scale = k6p_half(k6p_get_u16(packed, base + 256 + channel * 2))
        minimum + scale * code
      end
    when 6_u8
      if value
        record = base + 512 + row_in_page * 208
        code = k6p_code6(packed, record + 96, channel)
        group = channel // 32
        minimum = k6p_half(k6p_get_u16(packed, record + 192 + group * 2))
        scale = k6p_half(k6p_get_u16(packed, record + 200 + group * 2))
        k6p_half(k6p_half_bits(minimum + scale * code))
      else
        record = base + 512 + row_in_page * 208
        code = k6p_code6(packed, record, channel)
        minimum = k6p_half(k6p_get_u16(packed, base + channel * 2))
        scale = k6p_half(k6p_get_u16(packed, base + 256 + channel * 2))
        minimum + scale * code
      end
    when 16_u8
      row_offset = base + row_in_page * 512 + (value ? 256 : 0) + channel * 2
      k6p_half(k6p_get_u16(packed, row_offset))
    else
      raise "Invalid K6 page mode"
    end
  end

  private def k6p_attention_reference(source : Array(UInt16), packed : Bytes, query : Array(Float32),
                                      cold_rows : Int32, pos : Int32) : Array(Float64)
    output = Array(Float64).new(3072, 0.0_f64)
    K6P_HEADS.times do |kv_head|
      3.times do |subhead|
        query_head = kv_head * 3 + subhead
        scores = Array(Float64).new(pos + 1) do |row|
          dot = 0.0_f64
          K6P_CHANNELS.times do |channel|
            key = if row < cold_rows
                    k6p_decode_value(packed, row, kv_head, channel).to_f64
                  else
                    k6p_half(k6p_half_at(source, row, kv_head, channel)).to_f64
                  end
            dot += query[query_head * K6P_CHANNELS + channel].to_f64 * key
          end
          dot * K6P_SCALE
        end
        peak = scores.max
        weights = scores.map { |score| Math.exp(score - peak) }
        denominator = weights.sum
        K6P_CHANNELS.times do |channel|
          numerator = 0.0_f64
          (pos + 1).times do |row|
            value = if row < cold_rows
                      k6p_decode_value(packed, row, kv_head, channel, value: true).to_f64
                    else
                      k6p_half(k6p_half_at(source, row, kv_head + K6P_HEADS, channel)).to_f64
                    end
            numerator += weights[row] * value
          end
          output[query_head * K6P_CHANNELS + channel] = numerator / denominator
        end
      end
    end
    output
  end

  private def k6p_scores_reference(source : Array(UInt16), rows : Int32) : Array(Tuple(Float32, Float32))
    pages = (rows + K6P_ROWS - 1) // K6P_ROWS
    four_modes = Array(UInt8).new(pages * K6P_HEADS, 4_u8)
    six_modes = Array(UInt8).new(pages * K6P_HEADS, 6_u8)
    four = k6p_reference_pack(source, rows, four_modes)
    six = k6p_reference_pack(source, rows, six_modes)
    Array(Tuple(Float32, Float32)).new(pages * K6P_HEADS) do |index|
      page = index // K6P_HEADS
      head = index % K6P_HEADS
      first_row = page * K6P_ROWS
      page_rows = Math.min(K6P_ROWS, rows - first_row)
      four_sse = 0.0_f64
      six_sse = 0.0_f64
      page_rows.times do |r|
        row = first_row + r
        K6P_CHANNELS.times do |channel|
          original_k = k6p_half(k6p_half_at(source, row, head, channel)).to_f64
          original_v = k6p_half(k6p_half_at(source, row, head + K6P_HEADS, channel)).to_f64
          four_k = k6p_decode_value(four, row, head, channel).to_f64
          four_v = k6p_decode_value(four, row, head, channel, value: true).to_f64
          six_k = k6p_decode_value(six, row, head, channel).to_f64
          six_v = k6p_decode_value(six, row, head, channel, value: true).to_f64
          four_sse += (original_k - four_k) ** 2 + (original_v - four_v) ** 2
          six_sse += (original_k - six_k) ** 2 + (original_v - six_v) ** 2
        end
      end
      {four_sse.to_f32, six_sse.to_f32}
    end
  end

  private def k6p_query_scores_reference(source : Array(UInt16), rows : Int32,
                                         queries : Array(Float32)) : Array(Tuple(Float32, Float32))
    (queries.size == K6P_QUERY_ROWS * 3072).should be_true
    pages = (rows + K6P_ROWS - 1) // K6P_ROWS
    four_modes = Array(UInt8).new(pages * K6P_HEADS, 4_u8)
    six_modes = Array(UInt8).new(pages * K6P_HEADS, 6_u8)
    four = k6p_reference_pack(source, rows, four_modes)
    six = k6p_reference_pack(source, rows, six_modes)
    inverse_sqrt_channels = 1.0_f64 / Math.sqrt(K6P_CHANNELS.to_f64)

    Array(Tuple(Float32, Float32)).new(pages * K6P_HEADS) do |index|
      page = index // K6P_HEADS
      kv_head = index % K6P_HEADS
      first_row = page * K6P_ROWS
      page_rows = Math.min(K6P_ROWS, rows - first_row)
      score4 = 0.0_f64
      score6 = 0.0_f64
      page_rows.times do |r|
        row = first_row + r
        delta_k4 = Array(Float64).new(K6P_CHANNELS) do |channel|
          k6p_half(k6p_half_at(source, row, kv_head, channel)).to_f64 -
            k6p_decode_value(four, row, kv_head, channel).to_f64
        end
        delta_k6 = Array(Float64).new(K6P_CHANNELS) do |channel|
          k6p_half(k6p_half_at(source, row, kv_head, channel)).to_f64 -
            k6p_decode_value(six, row, kv_head, channel).to_f64
        end

        value_norm = 0.0_f64
        value_error4 = 0.0_f64
        value_error6 = 0.0_f64
        K6P_CHANNELS.times do |channel|
          original = k6p_half(k6p_half_at(source, row, kv_head + K6P_HEADS, channel)).to_f64
          reconstructed4 = k6p_decode_value(four, row, kv_head, channel, value: true).to_f64
          reconstructed6 = k6p_decode_value(six, row, kv_head, channel, value: true).to_f64
          value_norm += original * original
          value_error4 += (original - reconstructed4) ** 2
          value_error6 += (original - reconstructed6) ** 2
        end

        query_key_error4 = 0.0_f64
        query_key_error6 = 0.0_f64
        K6P_QUERY_ROWS.times do |query_row|
          3.times do |subhead|
            query_base = query_row * 3072 + (kv_head * 3 + subhead) * K6P_CHANNELS
            dot4 = 0.0_f64
            dot6 = 0.0_f64
            K6P_CHANNELS.times do |channel|
              query = queries[query_base + channel].to_f64
              dot4 += query * delta_k4[channel]
              dot6 += query * delta_k6[channel]
            end
            normalized4 = dot4 * inverse_sqrt_channels
            normalized6 = dot6 * inverse_sqrt_channels
            query_key_error4 += normalized4 * normalized4
            query_key_error6 += normalized6 * normalized6
          end
        end

        score4 += value_error4 + (query_key_error4 / (K6P_QUERY_ROWS * 3).to_f64) * value_norm
        score6 += value_error6 + (query_key_error6 / (K6P_QUERY_ROWS * 3).to_f64) * value_norm
      end
      {score4.to_f32, score6.to_f32}
    end
  end

  private def k6p_guarded_view(source : Array(UInt16), bytes : Int32,
                               buffers : Array(ML::MetalBuffer)) : K6PagesView
    buffer = ML::MetalBuffer.new((bytes + 2 * K6P_GUARD).to_i64)
    buffers << buffer
    raw = buffer.contents.as(UInt8*)
    Slice.new(raw, bytes + 2 * K6P_GUARD).fill(0xa5_u8)
    (raw + K6P_GUARD).as(UInt16*).copy_from(source.to_unsafe, bytes // 2)
    K6PagesView.new(buffer, K6P_GUARD.to_i64, bytes.to_i64)
  end

  private def k6p_read(view : K6PagesView) : Bytes
    copy = ML::MetalBuffer.new(view.size, ML::StorageMode::Shared)
    begin
      ML::Metal::Dispatch.execute_blit do |blit|
        blit.copy_buffer(view.buffer, view.offset.to_i32, copy, 0, view.size.to_i32)
      end
      Slice.new(copy.contents.as(UInt8*), view.size.to_i32).dup
    ensure
      copy.release
    end
  end

  private def k6p_compare_defined_bytes(actual : Bytes, expected : Bytes,
                                        rows : Int32, modes : Array(UInt8)) : Nil
    pages = (rows + K6P_ROWS - 1) // K6P_ROWS
    map_bytes = pages * K6P_HEADS * K6P_MAP_ENTRY
    actual.size.should eq(expected.size)
    actual[0, map_bytes].should eq(expected[0, map_bytes])
    pages.times do |page|
      page_rows = Math.min(K6P_ROWS, rows - page * K6P_ROWS)
      K6P_HEADS.times do |head|
        index = page * K6P_HEADS + head
        entry = k6p_map_entry(actual, index)
        offset = (entry & 0xffff_fffc_u32).to_i32
        mode = modes[index]
        defined_bytes = case mode
                        when  4_u8 then 512 + page_rows * 144
                        when  6_u8 then 512 + page_rows * 208
                        when 16_u8 then page_rows * 512
                        else            raise "Bad expected mode"
                        end
        (offset >= map_bytes && offset <= actual.size - defined_bytes).should be_true
        actual[offset, defined_bytes].should eq(expected[offset, defined_bytes])
      end
    end
  end

  private def k6p_pack_and_scores_probe : Nil
    rows = 130
    backing_rows = 192
    modes = k6p_modes(rows)
    source = Array(UInt16).new(backing_rows * K6P_ROW_VALUES, 0x7c00_u16)
    logical = k6p_fixture(rows)
    logical.size.times { |i| source[i] = logical[i] }
    buffers = [] of ML::MetalBuffer
    prefix = nil.as(K6PagesPrefix?)
    begin
      source_view = k6p_guarded_view(source, backing_rows * K6P_ROW_BYTES, buffers)
      prefix = K6PagesPrefix.pack(source_view, rows, modes)
      prefix.not_nil!.rows.should eq(rows)
      expected_size = k6p_bytes_for(rows, modes)
      K6PagesPrefix.bytes_for(rows, modes).should eq(expected_size.to_i64)
      prefix.not_nil!.packed.size.should eq(expected_size.to_i64)
      # Read the private destination through a blit into shared staging, then
      # compare the map and every defined row payload against the CPU oracle.
      expected = k6p_reference_pack(source, rows, modes)
      expected.size.should eq(expected_size)
      actual = k6p_read(prefix.not_nil!.packed)
      k6p_compare_defined_bytes(actual, expected, rows, modes)

      scores = K6PagesPrefix.scores(source_view, rows)
      expected_scores = k6p_scores_reference(source, rows)
      scores.size.should eq(expected_scores.size)
      scores.each_with_index do |pair, index|
        pair[0].finite?.should be_true
        pair[1].finite?.should be_true
        {pair[0], pair[1]}.each_with_index do |got, component|
          reference = component == 0 ? expected_scores[index][0] : expected_scores[index][1]
          delta = (got.to_f64 - reference.to_f64).abs
          unless delta <= 0.00002_f64 + 0.002_f64 * reference.to_f64.abs
            raise "K6 page score mismatch at entry=#{index}, width=#{component}: #{got} != #{reference}"
          end
        end
      end

      query_values = k6p_query_batch
      query_values[0, K6P_CHANNELS].should_not eq(query_values[K6P_CHANNELS, K6P_CHANNELS])
      query_values[0, K6P_CHANNELS].should_not eq(query_values[3 * K6P_CHANNELS, K6P_CHANNELS])
      query_values[0, K6P_CHANNELS].should_not eq(query_values[3072, K6P_CHANNELS])
      query_values[0].should_not eq(query_values[1])
      query_buffer = ML::MetalBuffer.from_array(query_values)
      buffers << query_buffer
      query_view = K6PagesView.new(query_buffer)
      query_scores = K6PagesPrefix.scores(source_view, rows, query_view)
      expected_query_scores = k6p_query_scores_reference(source, rows, query_values)
      query_scores.size.should eq(expected_query_scores.size)
      saw_query_weighted_key_term = false
      query_scores.each_with_index do |pair, index|
        {pair[0], pair[1]}.each_with_index do |got, component|
          reference = component == 0 ? expected_query_scores[index][0] : expected_query_scores[index][1]
          delta = (got.to_f64 - reference.to_f64).abs
          unless delta <= 0.00005_f64 + 0.003_f64 * reference.to_f64.abs
            raise "Query-aware K6 page score mismatch at entry=#{index}, width=#{component}: #{got} != #{reference}"
          end
        end
        plain = expected_scores[index]
        weighted = expected_query_scores[index]
        # Projected error may be smaller or larger than unweighted SSE.
        saw_query_weighted_key_term ||= (weighted[0] - plain[0]).abs > 0.00002_f32 ||
                                        (weighted[1] - plain[1]).abs > 0.00002_f32
      end
      saw_query_weighted_key_term.should be_true
      expect_raises(ArgumentError) { K6PagesPrefix.scores(source_view, rows, query_view.slice(0, 3072)) }
      query_buffer.contents.as(Float32*)[17] = Float32::NAN
      expect_raises(ArgumentError) { K6PagesPrefix.scores(source_view, rows, query_view) }

      expect_raises(ArgumentError) { K6PagesPrefix.bytes_for(0, modes) }
      expect_raises(ArgumentError) { K6PagesPrefix.bytes_for(rows, modes[0, modes.size - 1]) }
      bad_mode = modes.dup
      bad_mode[0] = 8_u8
      expect_raises(ArgumentError) { K6PagesPrefix.bytes_for(rows, bad_mode) }
      expect_raises(ArgumentError) { K6PagesPrefix.pack(source_view, rows, bad_mode) }
      expect_raises(ArgumentError) { K6PagesPrefix.pack(source_view, 0, modes) }
    ensure
      prefix.try(&.packed.buffer.release)
      buffers.reverse_each(&.release)
    end
  end

  private def k6p_attention_probe(weights : ML::Dory2::Metal::Weights) : Nil
    cold_rows = 130
    pos = 132
    full_source = k6p_fixture(pos + 1)
    modes = k6p_modes(cold_rows)
    source_view = k6p_guarded_view(full_source, full_source.size * 2, [] of ML::MetalBuffer)
    prefix = nil.as(K6PagesPrefix?)
    hot = nil.as(ML::MetalBuffer?)
    input = nil.as(ML::MetalBuffer?)
    output = nil.as(ML::MetalBuffer?)
    scratch = nil.as(ML::MetalBuffer?)
    buffers = [] of ML::MetalBuffer
    begin
      buffers << source_view.buffer
      prefix = K6PagesPrefix.pack(source_view, cold_rows, modes)
      hot_rows = pos - cold_rows + 1
      hot = ML::MetalBuffer.new((hot_rows * K6P_ROW_BYTES).to_i64)
      buffers << hot.not_nil!
      hot_ptr = hot.not_nil!.contents.as(UInt16*)
      (hot_rows * K6P_ROW_VALUES).times { |i| hot_ptr[i] = 0x7e01_u16 }
      (pos - cold_rows).times do |offset|
        (hot_ptr + offset * K6P_ROW_VALUES).copy_from(
          full_source.to_unsafe + (cold_rows + offset) * K6P_ROW_VALUES, K6P_ROW_VALUES)
      end

      query = k6p_query
      final_start = pos * K6P_ROW_VALUES
      input_values = Array(Float32).new(11264, 0.0_f32)
      3072.times { |i| input_values[i] = query[i] }
      K6P_HEADS.times do |head|
        K6P_CHANNELS.times do |channel|
          input_values[3072 + head * K6P_CHANNELS + channel] =
            k6p_half(full_source[final_start + head * K6P_CHANNELS + channel])
          input_values[4096 + head * K6P_CHANNELS + channel] =
            k6p_half(full_source[final_start + (head + K6P_HEADS) * K6P_CHANNELS + channel])
        end
      end
      input = ML::MetalBuffer.from_array(input_values)
      buffers << input.not_nil!
      input_view = K6PagesView.new(input.not_nil!)
      columns = ->(offset : Int32, width : Int32) {
        K6PagesRows.new(input_view.slice(offset, width), 1, width, 11264)
      }
      q = columns.call(0, 3072)
      k = columns.call(3072, 1024)
      v = columns.call(4096, 1024)

      output = ML::MetalBuffer.new(3072_i64 * 4)
      buffers << output.not_nil!
      actual = K6PagesRows.new(K6PagesView.new(output.not_nil!), 1, 3072, 3072)
      planes = (pos + 4096) // 4096
      scratch = ML::MetalBuffer.new(((planes + 1) * K6PagesOps::ATTENTION_PARTIAL_FLOATS * 4).to_i64)
      buffers << scratch.not_nil!

      command = ML::Metal::CommandBuffer.new
      encoder = ML::Metal::ComputeEncoder.new(command)
      begin
        op = K6PagesOps.new(encoder, weights, decode_rows: true)
        expect_raises(ArgumentError) do
          op.attention_k6_pages(q, k, v, K6PagesView.new(hot.not_nil!), prefix.not_nil!, cold_rows - 1,
            actual, K6PagesView.new(scratch.not_nil!))
        end
        op.attention_k6_pages(q, k, v, K6PagesView.new(hot.not_nil!), prefix.not_nil!, pos,
          actual, K6PagesView.new(scratch.not_nil!))
      ensure
        encoder.end_encoding
      end
      command.commit_and_wait

      expected_packed = k6p_reference_pack(full_source, cold_rows, modes)
      expected = k6p_attention_reference(full_source, expected_packed, query, cold_rows, pos)
      got = output.not_nil!.contents.as(Float32*)
      3072.times do |i|
        got[i].finite?.should be_true
        reference = expected[i]
        delta = (got[i].to_f64 - reference).abs
        unless delta <= 0.00045_f64 + 0.00045_f64 * reference.abs
          raise "K6 mixed-page attention mismatch at output=#{i}: #{got[i]} != #{reference} (delta #{delta})"
        end
      end
      hot_ptr = hot.not_nil!.contents.as(UInt16*)
      (hot_rows - 1).times do |offset|
        K6P_ROW_VALUES.times do |i|
          hot_ptr[offset * K6P_ROW_VALUES + i].should eq(full_source[(cold_rows + offset) * K6P_ROW_VALUES + i])
        end
      end
      K6P_ROW_VALUES.times do |i|
        hot_ptr[(hot_rows - 1) * K6P_ROW_VALUES + i].should eq(full_source[final_start + i])
      end
    ensure
      prefix.try(&.packed.buffer.release)
      buffers.reverse_each(&.release)
    end
  end

  describe "Dory2 mixed K6 pages" do
    it "validates mixed offsets and compares 4-bit and 6-bit page SSE to a CPU oracle" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        k6p_pack_and_scores_probe
      ensure
        lease.close
      end
    end

    it "matches FP64 attention across mixed 4/6/16-bit pages and a partial final page" do
      path = ENV["DORY2_Q4_GGUF"]?
      pending!("Set DORY2_GPU_TESTS=1 and DORY2_Q4_GGUF") unless ENV["DORY2_GPU_TESTS"]? == "1" && path
      lease = ML::Metal::ProcessLease.acquire
      weights = nil.as(ML::Dory2::Metal::Weights?)
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        weights = ML::Dory2::Metal::Weights.new(path)
        k6p_attention_probe(weights.not_nil!)
      ensure
        weights.try &.close
        lease.close
      end
    end
  end
{% end %}
