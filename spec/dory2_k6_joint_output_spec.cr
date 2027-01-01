require "spec"
require "../scripts/dory2_reference/qbit_reconstruction"

private alias K6JointHalf = ML::GGUF::Inkling2ColdP4Codec
private alias K6JointQBit = Dory2Reference::QBitReconstruction
private K6J_HEADS        =    8
private K6J_CHANNELS     =  128
private K6J_ROW_VALUES   = 2048
private K6J_QUERY_ROWS   =    8
private K6J_QUERY_HEADS  =   24
private K6J_QUERY_VALUES = 3072
private K6J_PAGE_ROWS    =   64
private alias K6JDecoded = Tuple(Array(Float32), Array(Float32), Array(Float32), Array(Float32))

private def k6j_half(bits : UInt16) : Float32
  K6JointHalf.fp16_to_f32(bits)
end

private def k6j_half_bits(value : Float32) : UInt16
  K6JointQBit.round_f16(value)
end

private def k6j_rint(value : Float32) : Int32
  lower = value.floor.to_i32
  fraction = value - lower.to_f32
  return lower if fraction < 0.5_f32
  return lower + 1 if fraction > 0.5_f32
  lower.even? ? lower : lower + 1
end

private def k6j_code(value : Float32, minimum : Float32, scale : Float32, levels : Int32) : Int32
  return 0 if scale == 0.0_f32
  k6j_rint((value - minimum) / scale).clamp(0, levels)
end

private def k6j_key_offset(row : Int32, head : Int32, channel : Int32) : Int32
  row * K6J_ROW_VALUES + head * K6J_CHANNELS + channel
end

private def k6j_value_offset(row : Int32, head : Int32, channel : Int32) : Int32
  row * K6J_ROW_VALUES + 1024 + head * K6J_CHANNELS + channel
end

private def k6j_source(source : Array(UInt16), row : Int32, head : Int32,
                       channel : Int32, *, value : Bool = false) : Float32
  k6j_half(source[value ? k6j_value_offset(row, head, channel) : k6j_key_offset(row, head, channel)])
end

private def k6j_reconstruct(source : Array(UInt16), rows : Int32, page : Int32,
                            head : Int32, bits : Int32) : Tuple(Array(Float32), Array(Float32))
  first_row = page * K6J_PAGE_ROWS
  page_rows = Math.min(K6J_PAGE_ROWS, rows - first_row)
  levels = (1 << bits) - 1
  key = Array(Float32).new(page_rows * K6J_CHANNELS, 0.0_f32)
  value = Array(Float32).new(page_rows * K6J_CHANNELS, 0.0_f32)
  K6J_CHANNELS.times do |channel|
    minimum = k6j_source(source, first_row, head, channel)
    maximum = minimum
    (1...page_rows).each do |offset|
      source_value = k6j_source(source, first_row + offset, head, channel)
      minimum = source_value if source_value < minimum
      maximum = source_value if source_value > maximum
    end
    scale = k6j_half(k6j_half_bits((maximum - minimum) / levels.to_f32))
    page_rows.times do |offset|
      source_value = k6j_source(source, first_row + offset, head, channel)
      code = k6j_code(source_value, minimum, scale, levels)
      key[offset * K6J_CHANNELS + channel] = minimum + scale * code.to_f32
    end
  end
  page_rows.times do |offset|
    4.times do |group|
      first_channel = group * 32
      minimum = k6j_source(source, first_row + offset, head, first_channel, value: true)
      maximum = minimum
      (1...32).each do |within|
        source_value = k6j_source(source, first_row + offset, head, first_channel + within, value: true)
        minimum = source_value if source_value < minimum
        maximum = source_value if source_value > maximum
      end
      scale = k6j_half(k6j_half_bits((maximum - minimum) / levels.to_f32))
      32.times do |within|
        channel = first_channel + within
        source_value = k6j_source(source, first_row + offset, head, channel, value: true)
        decoded = minimum + scale * k6j_code(source_value, minimum, scale, levels).to_f32
        value[offset * K6J_CHANNELS + channel] = k6j_half(k6j_half_bits(decoded))
      end
    end
  end
  {key, value}
end

private def k6j_decodings(source : Array(UInt16), rows : Int32) : Array(K6JDecoded)
  pages = (rows + K6J_PAGE_ROWS - 1) // K6J_PAGE_ROWS
  Array(K6JDecoded).new(pages * K6J_HEADS) do |index|
    page = index // K6J_HEADS
    head = index % K6J_HEADS
    key4, value4 = k6j_reconstruct(source, rows, page, head, 4)
    key6, value6 = k6j_reconstruct(source, rows, page, head, 6)
    {key4, value4, key6, value6}
  end
end

private def k6j_attention(source : Array(UInt16), queries : Array(Float32), rows : Int32,
                          visible : Int32, query_row : Int32, query_head : Int32,
                          modes : Array(UInt8), decoded : Array(K6JDecoded),
                          replace_page : Int32 = -1, replace_mode : UInt8 = 16_u8) : Array(Float64)
  kv_head = query_head // 3
  attended = visible - K6J_QUERY_ROWS + query_row + 1
  query_base = query_row * K6J_QUERY_VALUES + query_head * K6J_CHANNELS
  logits = Array(Float64).new(attended, 0.0_f64)
  inverse_sqrt = 1.0_f64 / Math.sqrt(K6J_CHANNELS.to_f64)
  attended.times do |row|
    page = row // K6J_PAGE_ROWS
    entry = page * K6J_HEADS + kv_head
    mode = if row < rows
             page == replace_page ? replace_mode : modes[entry]
           else
             16_u8
           end
    quantized = row < rows && mode != 16_u8
    dot = 0.0_f64
    K6J_CHANNELS.times do |channel|
      key = if quantized && mode == 4_u8
              decoded[entry][0][(row - page * K6J_PAGE_ROWS) * K6J_CHANNELS + channel]
            elsif quantized && mode == 6_u8
              decoded[entry][2][(row - page * K6J_PAGE_ROWS) * K6J_CHANNELS + channel]
            else
              k6j_source(source, row, kv_head, channel)
            end
      dot += queries[query_base + channel].to_f64 * key.to_f64
    end
    logits[row] = dot * inverse_sqrt
  end
  peak = logits.max
  weights = Array(Float64).new(attended) { |row| Math.exp(logits[row] - peak) }
  denominator = weights.sum(0.0_f64)
  Array(Float64).new(K6J_CHANNELS) do |channel|
    numerator = 0.0_f64
    attended.times do |row|
      page = row // K6J_PAGE_ROWS
      entry = page * K6J_HEADS + kv_head
      mode = if row < rows
               page == replace_page ? replace_mode : modes[entry]
             else
               16_u8
             end
      quantized = row < rows && mode != 16_u8
      value = if quantized && mode == 4_u8
                decoded[entry][1][(row - page * K6J_PAGE_ROWS) * K6J_CHANNELS + channel]
              elsif quantized && mode == 6_u8
                decoded[entry][3][(row - page * K6J_PAGE_ROWS) * K6J_CHANNELS + channel]
              else
                k6j_source(source, row, kv_head, channel, value: true)
              end
      numerator += weights[row] * value.to_f64
    end
    numerator / denominator
  end
end

private def k6j_dense_outputs(source : Array(UInt16), queries : Array(Float32), rows : Int32,
                              visible : Int32, decoded : Array(K6JDecoded)) : Array(Array(Float64))
  dense_modes = Array(UInt8).new(((rows + K6J_PAGE_ROWS - 1) // K6J_PAGE_ROWS) * K6J_HEADS, 16_u8)
  Array(Array(Float64)).new(K6J_QUERY_ROWS * K6J_QUERY_HEADS) do |index|
    k6j_attention(source, queries, rows, visible, index // K6J_QUERY_HEADS,
      index % K6J_QUERY_HEADS, dense_modes, decoded)
  end
end

private def k6j_sse(source : Array(UInt16), queries : Array(Float32), rows : Int32, visible : Int32,
                    head : Int32, modes : Array(UInt8), decoded : Array(K6JDecoded),
                    dense : Array(Array(Float64)), replace_page : Int32 = -1,
                    replace_mode : UInt8 = 16_u8) : Float64
  total = 0.0_f64
  K6J_QUERY_ROWS.times do |query_row|
    3.times do |subhead|
      query_head = head * 3 + subhead
      actual = k6j_attention(source, queries, rows, visible, query_row, query_head,
        modes, decoded, replace_page, replace_mode)
      reference = dense[query_row * K6J_QUERY_HEADS + query_head]
      K6J_CHANNELS.times do |channel|
        delta = actual[channel] - reference[channel]
        total += delta * delta
      end
    end
  end
  total
end

private def k6j_joint_scores(source : Array(UInt16), queries : Array(Float32), rows : Int32,
                             visible : Int32, modes : Array(UInt8), decoded : Array(K6JDecoded),
                             dense : Array(Array(Float64))) : Array(Tuple(Float64, Float64, Float64))
  pages = (rows + K6J_PAGE_ROWS - 1) // K6J_PAGE_ROWS
  Array(Tuple(Float64, Float64, Float64)).new(pages * K6J_HEADS) do |index|
    page = index // K6J_HEADS
    head = index % K6J_HEADS
    {k6j_sse(source, queries, rows, visible, head, modes, decoded, dense, page, 4_u8),
     k6j_sse(source, queries, rows, visible, head, modes, decoded, dense, page, 6_u8),
     k6j_sse(source, queries, rows, visible, head, modes, decoded, dense, page, 16_u8)}
  end
end

private def k6j_joint_errors(source : Array(UInt16), queries : Array(Float32), rows : Int32,
                             visible : Int32, baseline : Array(UInt8), proposal : Array(UInt8),
                             decoded : Array(K6JDecoded), dense : Array(Array(Float64))) : Array(Tuple(Float64, Float64))
  Array(Tuple(Float64, Float64)).new(K6J_HEADS) do |head|
    {k6j_sse(source, queries, rows, visible, head, baseline, decoded, dense),
     k6j_sse(source, queries, rows, visible, head, proposal, decoded, dense)}
  end
end

private def k6j_fixture(rows : Int32, visible : Int32) : Array(UInt16)
  Array(UInt16).new(visible * K6J_ROW_VALUES) do |index|
    row = index // K6J_ROW_VALUES
    within = index % K6J_ROW_VALUES
    value = within >= 1024
    head_channel = within % 1024
    head = head_channel // K6J_CHANNELS
    channel = head_channel % K6J_CHANNELS
    raw = if value
            (((row * 23 + head * 11 + channel * 5 + channel // 5 * 3) % 113) - 56).to_f32 * 0.023_f32 +
              (head - 3).to_f32 * 0.04_f32
          else
            (((row * 19 + head * 31 + channel * 13 + channel // 7 * 17) % 97) - 48).to_f32 * 0.019_f32 +
              (head.to_f32 - 3.5_f32) * 0.05_f32
          end
    k6j_half_bits(raw)
  end
end

private def k6j_queries : Array(Float32)
  Array(Float32).new(K6J_QUERY_ROWS * K6J_QUERY_VALUES) do |index|
    query_row = index // K6J_QUERY_VALUES
    query_head = index // K6J_CHANNELS % K6J_QUERY_HEADS
    subhead = query_head % 3
    channel = index % K6J_CHANNELS
    code = (query_row * 73 + query_head * 31 + subhead * 53 + channel * 7 + channel // 9 * 13) % 31
    (code - 15).to_f32 * (0.021_f32 + subhead.to_f32 * 0.002_f32)
  end
end

private def k6j_validate_modes!(modes : Array(UInt8), entries : Int32) : Nil
  unless modes.size == entries && modes.all? { |mode| mode.in?(4_u8, 6_u8, 16_u8) }
    raise ArgumentError.new("Invalid joint mode map")
  end
end

describe "K6 joint attention FP64 oracle" do
  it "measures mixed-map page replacements and complete proposal normalization" do
    rows = 65
    visible = 73
    source = k6j_fixture(rows, visible)
    queries = k6j_queries
    decoded = k6j_decodings(source, rows)
    baseline = Array(UInt8).new(2 * K6J_HEADS) do |index|
      {4_u8, 6_u8, 16_u8}[(index * 5 + index // K6J_HEADS) % 3]
    end
    proposal = baseline.dup
    proposal[0] = 16_u8
    proposal[5] = 4_u8
    proposal[K6J_HEADS + 2] = 6_u8
    dense = k6j_dense_outputs(source, queries, rows, visible, decoded)
    scores = k6j_joint_scores(source, queries, rows, visible, baseline, decoded, dense)
    scores.size.should eq(2 * K6J_HEADS)
    scores.each do |entry|
      entry.each do |score|
        score.finite?.should be_true
        score.should be >= 0.0_f64
      end
    end

    isolated = k6j_joint_scores(source, queries, rows, visible,
      Array(UInt8).new(baseline.size, 16_u8), decoded, dense)
    scores.zip(isolated).any? do |mixed, dense_only|
      (mixed[0] - dense_only[0]).abs > 1.0e-8_f64 ||
        (mixed[1] - dense_only[1]).abs > 1.0e-8_f64 ||
        (mixed[2] - dense_only[2]).abs > 1.0e-8_f64
    end.should be_true

    errors = k6j_joint_errors(source, queries, rows, visible, baseline, proposal, decoded, dense)
    errors.size.should eq(K6J_HEADS)
    errors.any? { |pair| (pair[0] - pair[1]).abs > 1.0e-8_f64 }.should be_true
  end

  it "rejects invalid mode maps" do
    {0, 1, 2, 8}.each do |bad|
      modes = Array(UInt8).new(2 * K6J_HEADS, 4_u8)
      modes[3] = bad.to_u8
      expect_raises(ArgumentError) { k6j_validate_modes!(modes, 2 * K6J_HEADS) }
    end
    expect_raises(ArgumentError) { k6j_validate_modes!(Array(UInt8).new(1, 4_u8), 2 * K6J_HEADS) }
  end

  it "keeps later wholly hot pages dense in a mixed-prefix oracle" do
    rows = 63
    visible = 130
    source = k6j_fixture(rows, visible)
    queries = k6j_queries
    decoded = k6j_decodings(source, rows)
    baseline = Array(UInt8).new(K6J_HEADS) { |head| head.even? ? 4_u8 : 6_u8 }
    proposal = Array(UInt8).new(K6J_HEADS, 16_u8)
    dense = k6j_dense_outputs(source, queries, rows, visible, decoded)
    scores = k6j_joint_scores(source, queries, rows, visible, baseline, decoded, dense)
    scores.size.should eq(K6J_HEADS)
    scores.any? { |score| score[0] > 0.0_f64 || score[1] > 0.0_f64 }.should be_true
    errors = k6j_joint_errors(source, queries, rows, visible, baseline, proposal, decoded, dense)
    errors.any? { |pair| pair[0] > 0.0_f64 && pair[1] == 0.0_f64 }.should be_true
  end
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/k6_pages_output"
  require "../src/ml/metal/process_lease"

  private alias K6JointPrefix = ML::Dory2::Metal::K6PagesPrefix
  private alias K6JointView = ML::Dory2::View

  private def k6j_upload_u16(values : Array(UInt16), buffers : Array(ML::MetalBuffer)) : K6JointView
    buffer = ML::MetalBuffer.new(values.size.to_i64 * sizeof(UInt16), ML::StorageMode::Shared)
    buffers << buffer
    buffer.contents.as(UInt16*).copy_from(values.to_unsafe, values.size)
    K6JointView.new(buffer)
  end

  private def k6j_upload_f32(values : Array(Float32), buffers : Array(ML::MetalBuffer)) : K6JointView
    buffer = ML::MetalBuffer.new(values.size.to_i64 * sizeof(Float32), ML::StorageMode::Shared)
    buffers << buffer
    buffer.contents.as(Float32*).copy_from(values.to_unsafe, values.size)
    K6JointView.new(buffer)
  end

  describe K6JointPrefix do
    it "matches FP64 mixed-map replacement and joint head errors" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        rows = 65
        visible = 73
        source = k6j_fixture(rows, visible)
        queries = k6j_queries
        baseline = Array(UInt8).new(2 * K6J_HEADS) do |index|
          {4_u8, 6_u8, 16_u8}[(index * 5 + index // K6J_HEADS) % 3]
        end
        proposal = baseline.dup
        proposal[0] = 16_u8
        proposal[5] = 4_u8
        proposal[K6J_HEADS + 2] = 6_u8
        decoded = k6j_decodings(source, rows)
        dense = k6j_dense_outputs(source, queries, rows, visible, decoded)
        source_view = k6j_upload_u16(source, buffers)
        query_view = k6j_upload_f32(queries, buffers)

        expected_scores = k6j_joint_scores(source, queries, rows, visible, baseline, decoded, dense)
        actual_scores = K6JointPrefix.joint_scores(source_view, rows, visible, query_view, baseline)
        actual_scores.size.should eq(expected_scores.size)
        actual_scores.each_with_index do |actual, index|
          3.times do |mode_index|
            expected = expected_scores[index][mode_index]
            (actual[mode_index].to_f64 - expected).abs.should be < Math.max(2.0e-5_f64, expected.abs * 8.0e-4_f64)
          end
        end

        expected_errors = k6j_joint_errors(source, queries, rows, visible, baseline, proposal, decoded, dense)
        actual_errors = K6JointPrefix.joint_errors(source_view, rows, visible, query_view, baseline, proposal)
        actual_errors.size.should eq(K6J_HEADS)
        actual_errors.each_with_index do |actual, head|
          2.times do |which|
            expected = expected_errors[head][which]
            (actual[which].to_f64 - expected).abs.should be < Math.max(2.0e-5_f64, expected.abs * 8.0e-4_f64)
          end
        end
        K6JointPrefix.joint_scratch_bytes(rows, visible).should be >=
                                                                K6JointPrefix.output_scratch_bytes(rows, visible)

        invalid = baseline.dup
        invalid[0] = 8_u8
        expect_raises(ArgumentError) do
          K6JointPrefix.joint_scores(source_view, rows, visible, query_view, invalid)
        end
        expect_raises(ArgumentError) do
          K6JointPrefix.joint_errors(source_view, rows, visible, query_view, baseline, invalid)
        end
      ensure
        buffers.reverse_each(&.release)
        lease.close
      end
    end
  end
{% end %}
