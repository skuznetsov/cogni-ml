require "spec"
require "../scripts/dory2_reference/qbit_reconstruction"

private alias K6OutputHalf = ML::GGUF::Inkling2ColdP4Codec
private alias K6OutputQBit = Dory2Reference::QBitReconstruction

private K6O_HEADS        =    8
private K6O_CHANNELS     =  128
private K6O_ROW_VALUES   = 2048
private K6O_QUERY_ROWS   =    8
private K6O_QUERY_HEADS  =   24
private K6O_QUERY_VALUES = 3072
private K6O_PAGE_ROWS    =   64

private def k6o_half(bits : UInt16) : Float32
  K6OutputHalf.fp16_to_f32(bits)
end

private def k6o_half_bits(value : Float32) : UInt16
  K6OutputQBit.round_f16(value)
end

private def k6o_rint(value : Float32) : Int32
  lower = value.floor.to_i32
  fraction = value - lower.to_f32
  return lower if fraction < 0.5_f32
  return lower + 1 if fraction > 0.5_f32
  lower.even? ? lower : lower + 1
end

private def k6o_code(value : Float32, minimum : Float32, scale : Float32, levels : Int32) : Int32
  return 0 if scale == 0.0_f32
  k6o_rint((value - minimum) / scale).clamp(0, levels)
end

private def k6o_key_offset(row : Int32, head : Int32, channel : Int32) : Int32
  row * K6O_ROW_VALUES + head * K6O_CHANNELS + channel
end

private def k6o_value_offset(row : Int32, head : Int32, channel : Int32) : Int32
  row * K6O_ROW_VALUES + 1024 + head * K6O_CHANNELS + channel
end

private def k6o_source_f16(source : Array(UInt16), row : Int32, head : Int32,
                           channel : Int32, *, value : Bool = false) : Float32
  index = value ? k6o_value_offset(row, head, channel) : k6o_key_offset(row, head, channel)
  k6o_half(source[index])
end

# Reconstruct one independently quantized page/head without using the packed
# Metal layout. K uses per-channel page extrema; V uses one 32-channel group
# per row. The FP16 parameter stores, FP32 K reconstruction, and FP16 V store
# match the representation that attention consumes.
private def k6o_reconstruct_page(source : Array(UInt16), rows : Int32, page : Int32,
                                 head : Int32, bits : Int32) : Tuple(Int32, Int32, Array(Float32), Array(Float32))
  first_row = page * K6O_PAGE_ROWS
  page_rows = Math.min(K6O_PAGE_ROWS, rows - first_row)
  raise ArgumentError.new("Invalid K6 output oracle page") unless page_rows > 0 && head.in?(0...K6O_HEADS) && bits.in?(4, 6)
  levels = (1 << bits) - 1
  reconstructed_k = Array(Float32).new(page_rows * K6O_CHANNELS, 0.0_f32)
  reconstructed_v = Array(Float32).new(page_rows * K6O_CHANNELS, 0.0_f32)

  K6O_CHANNELS.times do |channel|
    minimum = k6o_source_f16(source, first_row, head, channel)
    maximum = minimum
    (1...page_rows).each do |offset|
      value = k6o_source_f16(source, first_row + offset, head, channel)
      minimum = value if value < minimum
      maximum = value if value > maximum
    end
    scale = k6o_half(k6o_half_bits((maximum - minimum) / levels.to_f32))
    page_rows.times do |offset|
      value = k6o_source_f16(source, first_row + offset, head, channel)
      code = k6o_code(value, minimum, scale, levels)
      reconstructed_k[offset * K6O_CHANNELS + channel] = minimum + scale * code.to_f32
    end
  end

  page_rows.times do |offset|
    4.times do |group|
      first_channel = group * 32
      minimum = k6o_source_f16(source, first_row + offset, head, first_channel, value: true)
      maximum = minimum
      (1...32).each do |within|
        value = k6o_source_f16(source, first_row + offset, head, first_channel + within, value: true)
        minimum = value if value < minimum
        maximum = value if value > maximum
      end
      scale = k6o_half(k6o_half_bits((maximum - minimum) / levels.to_f32))
      32.times do |within|
        channel = first_channel + within
        value = k6o_source_f16(source, first_row + offset, head, channel, value: true)
        code = k6o_code(value, minimum, scale, levels)
        decoded = minimum + scale * code.to_f32
        reconstructed_v[offset * K6O_CHANNELS + channel] = k6o_half(k6o_half_bits(decoded))
      end
    end
  end

  {first_row, page_rows, reconstructed_k, reconstructed_v}
end

# Independent FP64 causal attention. For query row q, the exclusive KV limit
# is visible-7+q. A candidate replaces exactly one cold page/head; every other
# cold and hot value stays at its original FP16 value.
private def k6o_attention(source : Array(UInt16), queries : Array(Float32), query_row : Int32,
                          query_head : Int32, visible : Int32, page_first : Int32 = -1,
                          page_rows : Int32 = 0, candidate_k : Array(Float32)? = nil,
                          candidate_v : Array(Float32)? = nil,
                          *, query_span : Int32 = K6O_QUERY_ROWS) : Array(Float64)
  kv_head = query_head // 3
  attended = visible - query_span +
             (query_row * (query_span - 1) // (K6O_QUERY_ROWS - 1)) + 1
  query_base = query_row * K6O_QUERY_VALUES + query_head * K6O_CHANNELS
  logits = Array(Float64).new(attended, 0.0_f64)
  inverse_sqrt_channels = 1.0_f64 / Math.sqrt(K6O_CHANNELS.to_f64)

  attended.times do |row|
    dot = 0.0_f64
    K6O_CHANNELS.times do |channel|
      in_candidate = candidate_k && row >= page_first && row < page_first + page_rows
      key = if in_candidate
              candidate_k.not_nil![(row - page_first) * K6O_CHANNELS + channel].to_f64
            else
              k6o_source_f16(source, row, kv_head, channel).to_f64
            end
      dot += queries[query_base + channel].to_f64 * key
    end
    logits[row] = dot * inverse_sqrt_channels
  end

  peak = logits.max
  weights = Array(Float64).new(attended) { |row| Math.exp(logits[row] - peak) }
  denominator = weights.sum(0.0_f64)
  Array(Float64).new(K6O_CHANNELS) do |channel|
    numerator = 0.0_f64
    attended.times do |row|
      in_candidate = candidate_v && row >= page_first && row < page_first + page_rows
      value = if in_candidate
                candidate_v.not_nil![(row - page_first) * K6O_CHANNELS + channel].to_f64
              else
                k6o_source_f16(source, row, kv_head, channel, value: true).to_f64
              end
      numerator += weights[row] * value
    end
    numerator / denominator
  end
end

private def k6o_page_score(source : Array(UInt16), rows : Int32, visible : Int32,
                           queries : Array(Float32), page : Int32, head : Int32,
                           query_start : Int32 = 0, query_count : Int32 = K6O_QUERY_ROWS,
                           *, query_span : Int32 = K6O_QUERY_ROWS) : Tuple(Float64, Float64)
  first_row, page_rows, reconstructed_k4, reconstructed_v4 = k6o_reconstruct_page(source, rows, page, head, 4)
  _, _, reconstructed_k6, reconstructed_v6 = k6o_reconstruct_page(source, rows, page, head, 6)
  score4 = 0.0_f64
  score6 = 0.0_f64

  query_start.upto(query_start + query_count - 1) do |query_row|
    # Only these three GQA subheads can observe a changed KV head. All other
    # query heads contribute exactly zero to the sum over 24 real heads.
    3.times do |subhead|
      query_head = head * 3 + subhead
      dense = k6o_attention(source, queries, query_row, query_head, visible, query_span: query_span)
      compact4 = k6o_attention(source, queries, query_row, query_head, visible,
        first_row, page_rows, reconstructed_k4, reconstructed_v4, query_span: query_span)
      compact6 = k6o_attention(source, queries, query_row, query_head, visible,
        first_row, page_rows, reconstructed_k6, reconstructed_v6, query_span: query_span)
      K6O_CHANNELS.times do |channel|
        delta4 = compact4[channel] - dense[channel]
        delta6 = compact6[channel] - dense[channel]
        score4 += delta4 * delta4
        score6 += delta6 * delta6
      end
    end
  end
  {score4, score6}
end

private def k6o_scores_reference(source : Array(UInt16), rows : Int32, visible : Int32,
                                 queries : Array(Float32), query_start : Int32 = 0,
                                 query_count : Int32 = K6O_QUERY_ROWS,
                                 *, query_span : Int32 = K6O_QUERY_ROWS) : Array(Tuple(Float64, Float64))
  unless rows > 0 && visible >= rows + K6O_QUERY_ROWS && visible <= source.size // K6O_ROW_VALUES &&
         source.size >= visible * K6O_ROW_VALUES && queries.size == K6O_QUERY_ROWS * K6O_QUERY_VALUES &&
         query_start >= 0 && query_count > 0 && query_start + query_count <= K6O_QUERY_ROWS &&
         query_span.in?(K6O_QUERY_ROWS..(visible - rows))
    raise ArgumentError.new("Invalid K6 output oracle shape")
  end
  source.each do |bits|
    raise ArgumentError.new("Nonfinite K6 output oracle FP16 input") if (bits & 0x7c00_u16) == 0x7c00_u16
  end
  queries.each do |value|
    raise ArgumentError.new("Nonfinite K6 output oracle query") unless value.finite?
  end

  pages = (rows + K6O_PAGE_ROWS - 1) // K6O_PAGE_ROWS
  Array(Tuple(Float64, Float64)).new(pages * K6O_HEADS) do |index|
    k6o_page_score(source, rows, visible, queries, index // K6O_HEADS, index % K6O_HEADS,
      query_start, query_count, query_span: query_span)
  end
end

private def k6o_fixture(rows : Int32, visible : Int32) : Array(UInt16)
  Array(UInt16).new(visible * K6O_ROW_VALUES) do |index|
    row = index // K6O_ROW_VALUES
    within = index % K6O_ROW_VALUES
    value = within >= 1024
    head_channel = within % 1024
    head = head_channel // K6O_CHANNELS
    channel = head_channel % K6O_CHANNELS
    raw = if value
            (((row * 23 + head * 11 + channel * 5 + channel // 5 * 3) % 113) - 56).to_f32 * 0.023_f32 +
              (head - 3).to_f32 * 0.04_f32
          else
            (((row * 19 + head * 31 + channel * 13 + channel // 7 * 17) % 97) - 48).to_f32 * 0.019_f32 +
              (head.to_f32 - 3.5_f32) * 0.05_f32
          end
    k6o_half_bits(raw)
  end
end

private def k6o_constant_fixture(rows : Int32, visible : Int32) : Array(UInt16)
  Array(UInt16).new(visible * K6O_ROW_VALUES) do |index|
    within = index % K6O_ROW_VALUES
    value = within >= 1024
    head_channel = within % 1024
    head = head_channel // K6O_CHANNELS
    channel = head_channel % K6O_CHANNELS
    raw = if value
            (head.to_f32 - 3.0_f32) * 0.25_f32 + (channel // 32).to_f32 * 0.03125_f32
          else
            (head.to_f32 - 3.5_f32) * 0.125_f32 + channel.to_f32 * 0.0009765625_f32
          end
    k6o_half_bits(raw)
  end
end

private def k6o_query_fixture : Array(Float32)
  Array(Float32).new(K6O_QUERY_ROWS * K6O_QUERY_VALUES) do |index|
    query_row = index // K6O_QUERY_VALUES
    query_head = index // K6O_CHANNELS % K6O_QUERY_HEADS
    subhead = query_head % 3
    channel = index % K6O_CHANNELS
    if query_row == K6O_QUERY_ROWS - 1
      0.5_f32 + subhead.to_f32 * 0.03125_f32 + channel.to_f32 * 0.00025_f32
    else
      code = (query_row * 73 + query_head * 31 + subhead * 53 + channel * 7 + channel // 9 * 13) % 31
      (code - 15).to_f32 * (0.021_f32 + subhead.to_f32 * 0.002_f32)
    end
  end
end

private def k6o_assert_scores(actual : Array(Tuple(Float32, Float32)),
                              expected : Array(Tuple(Float64, Float64))) : Nil
  actual.size.should eq(expected.size)
  scale = expected.max_of { |score| Math.max(score[0].abs, score[1].abs) }
  tolerance = Math.max(2.0e-5_f64, scale * 8.0e-4_f64)
  actual.each_with_index do |scores, index|
    {scores[0].to_f64, scores[1].to_f64}.each_with_index do |got, precision|
      want = expected[index][precision]
      unless got.finite? && got >= 0.0_f64 && (got - want).abs <= tolerance
        raise "K6 attention output score mismatch at page/head=#{index} precision=#{precision}: #{got} != #{want} (tolerance #{tolerance})"
      end
    end
  end
end

describe "K6 FP64 attention output oracle" do
  it "keeps a constant page exact at both quantization levels" do
    rows = 1
    visible = 9
    source = k6o_constant_fixture(rows, visible)
    scores = k6o_scores_reference(source, rows, visible, k6o_query_fixture)
    scores.size.should eq(K6O_HEADS)
    scores.each do |score|
      score[0].should eq(0.0_f64)
      score[1].should eq(0.0_f64)
    end
    scores.should eq(k6o_scores_reference(source, rows, visible, k6o_query_fixture, query_span: 8))
  end

  it "samples a split hot suffix nonuniformly and excludes dominant future pages" do
    rows = 65
    visible = 130
    query_span = 65
    positions = Array(Int32).new(K6O_QUERY_ROWS) do |index|
      visible - query_span + index * (query_span - 1) // (K6O_QUERY_ROWS - 1)
    end
    positions.should eq([65, 74, 83, 92, 101, 110, 119, 129])
    (positions[1] - positions[0]).should eq(9)
    (positions[7] - positions[6]).should eq(10)
    ((visible - 1) // K6O_PAGE_ROWS - rows // K6O_PAGE_ROWS + 1).should eq(2)

    source = k6o_fixture(rows, visible)
    queries = k6o_query_fixture
    queries.fill(0.5_f32)
    first_sample_before = k6o_scores_reference(source, rows, visible, queries, 0, 1,
      query_span: query_span)
    second_attention_before = k6o_attention(source, queries, 1, 0, visible,
      query_span: query_span)

    # These two hot pages become overwhelming keys, but query zero's sampled
    # position is row 65, so their later rows must remain causally invisible.
    (positions[0] + 1...visible).each do |row|
      8.times do |head|
        K6O_CHANNELS.times do |channel|
          source[k6o_key_offset(row, head, channel)] = k6o_half_bits(20.0_f32)
          source[k6o_value_offset(row, head, channel)] =
            k6o_half_bits(channel.even? ? 31.0_f32 : -29.0_f32)
        end
      end
    end

    first_sample_after = k6o_scores_reference(source, rows, visible, queries, 0, 1,
      query_span: query_span)
    first_sample_after.should eq(first_sample_before)
    second_attention_after = k6o_attention(source, queries, 1, 0, visible,
      query_span: query_span)
    second_attention_after.zip(second_attention_before).any? do |after_value, before_value|
      (after_value - before_value).abs > 1.0_f64
    end.should be_true
    second_attention_after.each_with_index do |value, channel|
      expected = channel.even? ? 31.0_f64 : -29.0_f64
      (value - expected).abs.should be < 1.0e-8_f64
    end

    scores = k6o_scores_reference(source, rows, visible, queries, query_span: query_span)
    scores.size.should eq(2 * K6O_HEADS)
    scores.max_of { |score| Math.max(score[0], score[1]) }.should be > 0.0_f64
  end

  it "rejects invalid query spans in the FP64 reference" do
    rows = 65
    visible = 130
    source = k6o_fixture(rows, visible)
    queries = k6o_query_fixture
    {-1, 0, 7, 66}.each do |query_span|
      expect_raises(ArgumentError) do
        k6o_scores_reference(source, rows, visible, queries, query_span: query_span)
      end
    end
  end
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/k6_pages_output"
  require "../src/ml/metal/process_lease"

  private alias K6OutputScores = ML::Dory2::Metal::K6PagesPrefix
  private alias K6OutputView = ML::Dory2::View

  private def k6o_upload_u16(values : Array(UInt16), buffers : Array(ML::MetalBuffer)) : K6OutputView
    buffer = ML::MetalBuffer.new(values.size.to_i64 * sizeof(UInt16), ML::StorageMode::Shared)
    buffers << buffer
    buffer.contents.as(UInt16*).copy_from(values.to_unsafe, values.size)
    K6OutputView.new(buffer)
  end

  private def k6o_upload_f32(values : Array(Float32), buffers : Array(ML::MetalBuffer)) : K6OutputView
    buffer = ML::MetalBuffer.new(values.size.to_i64 * sizeof(Float32), ML::StorageMode::Shared)
    buffers << buffer
    buffer.contents.as(Float32*).copy_from(values.to_unsafe, values.size)
    K6OutputView.new(buffer)
  end

  describe K6OutputScores do
    it "matches FP64 causal outputs for partial pages, distinct GQA subheads, and query-specific hot suffixes" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        rows = 65
        visible = 73
        source = k6o_fixture(rows, visible)
        queries = k6o_query_fixture
        source_view = k6o_upload_u16(source, buffers)
        query_view = k6o_upload_f32(queries, buffers)

        expected = k6o_scores_reference(source, rows, visible, queries)
        expected.size.should eq(16) # the last cold page contains one valid row
        expected.max_of { |score| Math.max(score[0], score[1]) }.should be > 1.0e-7_f64
        K6OutputScores.output_scores(source_view, rows, visible, query_view).tap do |actual|
          actual.should eq(K6OutputScores.output_scores(source_view, rows, visible, query_view, 8))
          k6o_assert_scores(actual, expected)
          actual[0].should_not eq(actual[1])
          actual[8].should_not eq(actual[9])
        end

        # Only query row 7 can see the final visible KV row. Raising that row
        # to an extreme logit must leave the first seven oracle contributions
        # unchanged and alter the full eight-query result.
        early_before = k6o_scores_reference(source, rows, visible, queries, 0, 7)
        last_row = visible - 1
        8.times do |head|
          K6O_CHANNELS.times do |channel|
            source[last_row * K6O_ROW_VALUES + head * K6O_CHANNELS + channel] = k6o_half_bits(20.0_f32)
            source[last_row * K6O_ROW_VALUES + 1024 + head * K6O_CHANNELS + channel] =
              k6o_half_bits(channel.even? ? 24.0_f32 : -24.0_f32)
          end
        end
        early_after = k6o_scores_reference(source, rows, visible, queries, 0, 7)
        early_after.should eq(early_before)
        expected_after = k6o_scores_reference(source, rows, visible, queries)
        expected_after.zip(expected).any? do |after_score, before_score|
          (after_score[0] - before_score[0]).abs > 1.0e-7_f64 ||
            (after_score[1] - before_score[1]).abs > 1.0e-7_f64
        end.should be_true
        source_view.buffer.contents.as(UInt16*).copy_from(source.to_unsafe, source.size)
        k6o_assert_scores(K6OutputScores.output_scores(source_view, rows, visible, query_view), expected_after)

        expect_raises(ArgumentError) do
          K6OutputScores.output_scores(source_view, rows, visible - 1, query_view)
        end
        short_query = K6OutputView.new(query_view.buffer, 0_i64, query_view.size - sizeof(Float32))
        expect_raises(ArgumentError) do
          K6OutputScores.output_scores(source_view, rows, visible, short_query)
        end
        {-1, 0, 7, 9}.each do |query_span|
          expect_raises(ArgumentError) do
            K6OutputScores.output_scores(source_view, rows, visible, query_view, query_span)
          end
        end
      ensure
        buffers.reverse_each(&.release)
        lease.close
      end
    end

    it "matches FP64 outputs across a split hot suffix with nonuniform causal positions" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        rows = 65
        visible = 130
        query_span = 65
        source = k6o_fixture(rows, visible)
        queries = k6o_query_fixture
        # Exercise the intermediate cutoffs too. With one dominant future
        # key the first cutoff matters but later ones can become immaterial.
        ordinary = k6o_scores_reference(source, rows, visible, queries, query_span: query_span)
        k6o_assert_scores(K6OutputScores.output_scores(k6o_upload_u16(source, buffers), rows, visible,
          k6o_upload_f32(queries, buffers), query_span), ordinary)

        queries.fill(0.5_f32)
        first_sample = visible - query_span
        (first_sample + 1...visible).each do |row|
          8.times do |head|
            K6O_CHANNELS.times do |channel|
              source[k6o_key_offset(row, head, channel)] = k6o_half_bits(20.0_f32)
              source[k6o_value_offset(row, head, channel)] =
                k6o_half_bits(channel.even? ? 31.0_f32 : -29.0_f32)
            end
          end
        end
        source_view = k6o_upload_u16(source, buffers)
        query_view = k6o_upload_f32(queries, buffers)

        expected = k6o_scores_reference(source, rows, visible, queries, query_span: query_span)
        expected.size.should eq(2 * K6O_HEADS)
        k6o_assert_scores(
          K6OutputScores.output_scores(source_view, rows, visible, query_view, query_span), expected)
      ensure
        buffers.reverse_each(&.release)
        lease.close
      end
    end

    it "handles constant pages, dominant finite logits, and rejects nonfinite inputs" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        rows = 65
        visible = 73
        source = k6o_constant_fixture(rows, visible)
        queries = k6o_query_fixture
        source_view = k6o_upload_u16(source, buffers)
        query_view = k6o_upload_f32(queries, buffers)

        constant_expected = k6o_scores_reference(source, rows, visible, queries)
        constant_expected.each do |score|
          score[0].should eq(0.0_f64)
          score[1].should eq(0.0_f64)
        end
        constant_actual = K6OutputScores.output_scores(source_view, rows, visible, query_view)
        constant_actual.each do |score|
          score[0].should eq(0.0_f32)
          score[1].should eq(0.0_f32)
        end

        source = k6o_fixture(rows, visible)
        queries.fill(0.5_f32)
        last_row = visible - 1
        8.times do |head|
          K6O_CHANNELS.times do |channel|
            source[last_row * K6O_ROW_VALUES + head * K6O_CHANNELS + channel] = k6o_half_bits(20.0_f32)
            source[last_row * K6O_ROW_VALUES + 1024 + head * K6O_CHANNELS + channel] =
              k6o_half_bits(channel.even? ? 31.0_f32 : -29.0_f32)
          end
        end
        source_view.buffer.contents.as(UInt16*).copy_from(source.to_unsafe, source.size)
        query_view.buffer.contents.as(Float32*).copy_from(queries.to_unsafe, queries.size)
        extreme_expected = k6o_scores_reference(source, rows, visible, queries)
        extreme_expected.max_of { |score| Math.max(score[0], score[1]) }.should be > 0.0_f64
        k6o_assert_scores(K6OutputScores.output_scores(source_view, rows, visible, query_view), extreme_expected)

        # Make the first cold page overwhelmingly dominant while retaining
        # enough within-page K/V variation for both precisions to have real
        # reconstruction error. The partial page and all hot rows carry tiny
        # softmax mass, so replacing them must contribute essentially zero.
        source = k6o_fixture(rows, visible)
        queries.fill(0.5_f32)
        64.times do |row|
          8.times do |head|
            K6O_CHANNELS.times do |channel|
              offset = row * K6O_ROW_VALUES + head * K6O_CHANNELS + channel
              source[offset] = k6o_half_bits(k6o_half(source[offset]) + 16.0_f32)
            end
          end
        end
        (64...visible).each do |row|
          8.times do |head|
            K6O_CHANNELS.times do |channel|
              source[row * K6O_ROW_VALUES + head * K6O_CHANNELS + channel] = k6o_half_bits(-16.0_f32)
            end
          end
        end
        source_view.buffer.contents.as(UInt16*).copy_from(source.to_unsafe, source.size)
        query_view.buffer.contents.as(Float32*).copy_from(queries.to_unsafe, queries.size)
        cold_expected = k6o_scores_reference(source, rows, visible, queries)
        cold_expected[0][0].should be > 1.0e-5_f64
        cold_expected[0][1].should be > 1.0e-5_f64
        8.times do |head|
          cold_expected[8 + head][0].should be < 1.0e-10_f64
          cold_expected[8 + head][1].should be < 1.0e-10_f64
        end
        cold_actual = K6OutputScores.output_scores(source_view, rows, visible, query_view)
        k6o_assert_scores(cold_actual, cold_expected)
        8.times do |head|
          cold_actual[8 + head][0].should be < 1.0e-6_f32
          cold_actual[8 + head][1].should be < 1.0e-6_f32
        end

        source_view.buffer.contents.as(UInt16*).value = 0x7c00_u16
        expect_raises(ArgumentError) do
          K6OutputScores.output_scores(source_view, rows, visible, query_view)
        end
        source_view.buffer.contents.as(UInt16*).value = source[0]
        query_view.buffer.contents.as(Float32*).value = Float32::NAN
        expect_raises(ArgumentError) do
          K6OutputScores.output_scores(source_view, rows, visible, query_view)
        end
      ensure
        buffers.reverse_each(&.release)
        lease.close
      end
    end
  end
{% end %}
