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

  it "keeps mandatory hybrid pages even when they exceed the optional budget" do
    attention = [-Float64::INFINITY, -Float64::INFINITY, 9.0_f64, 8.0_f64]
    reconstruction = [0.0_f64, 1.0_f64, 100.0_f64, 90.0_f64]
    rank.choose_hybrid(attention, reconstruction, 25, 100).should eq([0, 1])

    # A mandatory page with the largest reconstruction gain cannot consume an
    # optional slot or leave that slot underfilled.
    rank.choose_hybrid([-Float64::INFINITY, 0.0_f64, 0.0_f64],
      [100.0_f64, 5.0_f64, 4.0_f64], 50, 100).should eq([0, 1])
  end

  it "delegates a zero reconstruction share exactly and keeps the 100 percent endpoint reconstruction-only" do
    attention = [-Float64::INFINITY, 10.0_f64, 8.0_f64, 7.0_f64, 6.0_f64]
    reconstruction = [0.0_f64, 1.0_f64, 100.0_f64, 3.0_f64, 2.0_f64]
    rank.choose_hybrid(attention, reconstruction, 60, 0).should eq(rank.choose(attention, 60))

    # Only one reconstruction candidate is positive, so the remaining budget
    # must stay unused instead of falling back to the much larger attention gains.
    rank.choose_hybrid([20.0_f64, 19.0_f64, 18.0_f64], [0.0_f64, 4.0_f64, 0.0_f64], 100, 100)
      .should eq([1])
    rank.choose_hybrid(attention, reconstruction, 0, 100).should eq([0])
  end

  it "deduplicates reconstruction and attention phases and backfills from reconstruction gains" do
    attention = [100.0_f64, 90.0_f64, 10.0_f64, 9.0_f64]
    reconstruction = [8.0_f64, 7.0_f64, 6.0_f64, 5.0_f64]
    rank.choose_hybrid(attention, reconstruction, 100, 50).should eq([0, 1, 2, 3])

    # The reserved reconstruction slot and the one available attention slot
    # leave room for the remaining positive reconstruction candidate.
    rank.choose_hybrid([9.0_f64, 0.0_f64, 0.0_f64, 0.0_f64],
      [1.0_f64, 8.0_f64, 7.0_f64, 6.0_f64], 100, 25).should eq([0, 1, 2, 3])
    # Exact zero-share delegation does not use reconstruction backfill.
    rank.choose_hybrid([9.0_f64, 0.0_f64, 0.0_f64, 0.0_f64],
      [1.0_f64, 8.0_f64, 7.0_f64, 6.0_f64], 100, 0).should eq([0])
  end

  it "reserves nearest-integer reconstruction slots and stratifies them across the full page range" do
    attention = [7.0_f64, 6.0_f64, 5.0_f64, 4.0_f64, 3.0_f64, 2.0_f64, 1.0_f64, 8.0_f64]
    reconstruction = [1.0_f64, 2.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 9.0_f64, 8.0_f64]
    rank.choose_hybrid(attention, reconstruction, 50, 50, stratified: true).should eq([0, 1, 6, 7])

    # Three bins over ten pages use contiguous 4, 3, and 3 page spans.
    rank.choose_hybrid(Array(Float64).new(10, 100.0_f64),
      [0.0_f64, 0.0_f64, 5.0_f64, 8.0_f64, 5.0_f64, 0.0_f64, 7.0_f64, 0.0_f64, 0.0_f64, 9.0_f64],
      30, 100, stratified: true).should eq([3, 6, 9])

    # Three optional slots at 50 percent round half up to two reconstruction slots.
    rank.choose_hybrid([8.0, 0.0, 0.0, 7.0, 6.0],
      [0.0, 8.0, 7.0, 0.0, 0.0], 60, 50).should eq([0, 1, 2])

    # An empty bin releases its slot to attention before global backfill.
    rank.choose_hybrid([0.0, 0.0, 4.0, 3.0, 2.0, 1.0],
      [8.0, 7.0, 0.0, 0.0, 0.0, 0.0], 60, 50, stratified: true).should eq([0, 2, 3, 4])
  end

  it "uses lower absolute page IDs for tied gains and handles a large synthetic budget" do
    rank.choose_hybrid([0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64],
      [0.0_f64, 5.0_f64, 5.0_f64, 1.0_f64, 0.0_f64], 20, 100).should eq([1])

    count = 10_001
    attention = Array(Float64).new(count, 1.0_f64)
    reconstruction = Array(Float64).new(count, 1.0_f64)
    selected = rank.choose_hybrid(attention, reconstruction, 37, 33)
    selected.size.should eq(3_701)
    selected.should eq((0...3_701).to_a)
  end

  it "rejects mismatched arrays, invalid percentages, and non-finite hybrid scores" do
    expect_raises(ArgumentError) { rank.choose_hybrid([1.0_f64], [] of Float64, 50, 50) }
    expect_raises(ArgumentError) { rank.choose_hybrid([1.0_f64], [1.0_f64], -1, 50) }
    expect_raises(ArgumentError) { rank.choose_hybrid([1.0_f64], [1.0_f64], 50, 101) }
    expect_raises(ArgumentError) { rank.choose_hybrid([Float64::NAN], [1.0_f64], 50, 0) }
    expect_raises(ArgumentError) { rank.choose_hybrid([Float64::INFINITY], [1.0_f64], 50, 50) }
    expect_raises(ArgumentError) { rank.choose_hybrid([1.0_f64], [-Float64::INFINITY], 50, 50) }
    expect_raises(ArgumentError) { rank.choose_hybrid([1.0_f64], [Float64::NAN], 50, 50) }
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
