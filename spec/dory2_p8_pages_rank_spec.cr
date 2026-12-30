require "spec"
require "../src/ml/models/dory2/metal/p8_pages_rank"

private def p8_rank_source(rows : Int32) : Array(UInt16)
  Array(UInt16).new(rows * 2 * 8 * 128, 0_u16)
end

private def p8_rank_value_offset(row : Int32, kv_head : Int32, channel : Int32) : Int32
  row * 2 * 8 * 128 + 8 * 128 + kv_head * 128 + channel
end

private def p8_rank_set_value(source : Array(UInt16), row : Int32, channel : Int32, bits : UInt16,
                              kv_head : Int32 = 0) : Nil
  source[p8_rank_value_offset(row, kv_head, channel)] = bits
end

private def p8_rank_fill_refined_page(source : Array(UInt16), first_row : Int32, scale : UInt16,
                                      kv_head : Int32 = 0) : Nil
  32.times do |row|
    128.times do |channel|
      bits = if channel < 4
               scale
             elsif channel.even?
               0x3c00_u16
             else
               0xbc00_u16
             end
      p8_rank_set_value(source, first_row + row, channel, bits, kv_head)
    end
  end
end

private def p8_rank_fixture(prefix_rows : Int32 = 129) : Array(UInt16)
  source = p8_rank_source(prefix_rows)
  # Row zero would need five Compact4 tails if it were passed to the codec.
  # The selector must score it unchanged after making the P8 page copy.
  5.times { |channel| p8_rank_set_value(source, 0, channel, 0x5640_u16) }
  p8_rank_fill_refined_page(source, 32, 0x5640_u16)                        # four mandatory tails plus residuals
  p8_rank_fill_refined_page(source, 64, 0x4f80_u16, 1)                     # lower-gain, independent KV head
  5.times { |channel| p8_rank_set_value(source, 96, channel, 0x5640_u16) } # mandatory Wide8 page
  source
end

private def p8_rank_queries(rows : Int32) : Array(Float32)
  Array(Float32).new(rows * 24 * 128, 0.0_f32)
end

describe ML::Dory2::Metal::PagedP8Rank do
  rank = ML::Dory2::Metal::PagedP8Rank

  it "ranks exact causal output-error improvement, keeps mandatory pages, and supports a same-count uniform control" do
    source = p8_rank_fixture
    queries = p8_rank_queries(1)
    values = Slice.new(source.to_unsafe, source.size)
    q = Slice.new(queries.to_unsafe, queries.size)

    scores = rank.scores(values, 128, q)
    scores.size.should eq(4)
    scores[0].should eq(0.0_f64) # protected source row zero is exact
    scores[1].should be > scores[2]
    scores[2].should be > 0.0_f64
    scores[3].should eq(-Float64::INFINITY)

    rank.select(values, 128, q, 75).should eq([1, 2, 3])
    rank.select(values, 128, q, 75, uniform: true).should eq([0, 2, 3])
    rank.select(values, 128, q, 0).should eq([3])
    rank.select(values, 128, q, 100).should eq([1, 2, 3])
  end

  it "uses query head 23 and maps it to key/value head seven" do
    source = p8_rank_source(33)
    # Only the final cold row for KV head 7 has values to improve and a key
    # that the final grouped query head can select sharply.
    128.times do |channel|
      bits = if channel < 4
               0x5640_u16
             elsif channel.even?
               0x3c00_u16
             else
               0xbc00_u16
             end
      p8_rank_set_value(source, 31, channel, bits, 7)
    end
    source[31 * 2 * 8 * 128 + 7 * 128] = 0x4500_u16 # key[31, kv7, 0] = 5
    queries = p8_rank_queries(1)
    q = Slice.new(queries.to_unsafe, queries.size)
    uniform_score = rank.scores(Slice.new(source.to_unsafe, source.size), 32, q)[0]
    queries[23 * 128] = 100.0_f32
    focused_score = rank.scores(Slice.new(source.to_unsafe, source.size), 32,
      Slice.new(queries.to_unsafe, queries.size))[0]
    focused_score.should be > uniform_score
  end

  it "does not let a future hot key change earlier causal page scores" do
    source = p8_rank_fixture(130)
    queries = p8_rank_queries(2)
    queries[0] = 1.0_f32
    changed = source.dup
    # Query row zero is at position 128 and cannot see row 129. Query row one
    # is all zeros, so this future key also cannot change its softmax scores.
    changed[129 * 2 * 8 * 128] = 0x5640_u16
    before = rank.scores(Slice.new(source.to_unsafe, source.size), 128,
      Slice.new(queries.to_unsafe, queries.size))
    after = rank.scores(Slice.new(changed.to_unsafe, changed.size), 128,
      Slice.new(queries.to_unsafe, queries.size))
    after.should eq(before)
  end

  it "applies the page budget and uniform positions to precomputed gains" do
    scores = [0.0_f64, 12.0_f64, 4.0_f64, 0.0_f64, -Float64::INFINITY]
    rank.choose(scores, 60).should eq([1, 2, 4])
    rank.choose(scores, 60, uniform: true).should eq([1, 3, 4])
    expect_raises(ArgumentError) { rank.choose(scores, 101) }
    expect_raises(ArgumentError) { rank.choose([Float64::NAN], 50) }
  end

  it "rejects invalid layouts, overlapping queries, non-finite inputs, and percentages" do
    source = p8_rank_source(65)
    queries = p8_rank_queries(1)
    values = Slice.new(source.to_unsafe, source.size)
    q = Slice.new(queries.to_unsafe, queries.size)
    expect_raises(ArgumentError) { rank.select(values, 33, q, 10) }
    expect_raises(ArgumentError) { rank.select(values, 66, q, 10) }
    expect_raises(ArgumentError) { rank.scores(values, 32, Slice.new(queries.to_unsafe, queries.size - 1)) }
    short_source = p8_rank_source(33)
    too_many_queries = p8_rank_queries(2)
    expect_raises(ArgumentError) do
      rank.scores(Slice.new(short_source.to_unsafe, short_source.size), 32,
        Slice.new(too_many_queries.to_unsafe, too_many_queries.size))
    end
    expect_raises(ArgumentError) { rank.select(values, 32, q, -1) }
    expect_raises(ArgumentError) { rank.select(values, 32, q, 101) }

    source[0] = 0x7c00_u16
    expect_raises(ArgumentError) { rank.scores(Slice.new(source.to_unsafe, source.size), 32, q) }
    source[0] = 0_u16
    queries[0] = Float32::NAN
    expect_raises(ArgumentError) { rank.scores(values, 32, Slice.new(queries.to_unsafe, queries.size)) }
  end
end
