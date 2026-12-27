require "spec"
require "./g32_command_spans"

describe G32CommandSpans do
  it "separates host edges and internal gaps" do
    spans = [
      {start_seconds: 10.5, end_seconds: 12.0},
      {start_seconds: 13.0, end_seconds: 14.0},
      {start_seconds: 16.0, end_seconds: 18.0},
    ]
    result = G32CommandSpans.summarize(spans, 10.0, 20.0, 3)
    result.union_seconds.should eq(4.5)
    result.internal_gap_seconds.should eq(3.0)
    result.leading_seconds.should eq(0.5)
    result.trailing_seconds.should eq(2.0)
    result.envelope_seconds.should eq(7.5)
    result.max_gap_seconds.should eq(2.0)
    result.overlap_seconds.should eq(0.0)
    result.sum_seconds.should eq(4.5)
  end

  it "merges nested and overlapping spans without double counting" do
    spans = [
      {start_seconds: 19.0, end_seconds: 20.0},
      {start_seconds: 12.0, end_seconds: 14.0},
      {start_seconds: 11.0, end_seconds: 16.0},
      {start_seconds: 13.0, end_seconds: 17.0},
    ]
    result = G32CommandSpans.summarize(spans, 10.0, 21.0, 4)
    result.union_seconds.should eq(7.0)
    result.internal_gap_seconds.should eq(2.0)
    result.leading_seconds.should eq(1.0)
    result.trailing_seconds.should eq(1.0)
    result.envelope_seconds.should eq(9.0)
    result.max_gap_seconds.should eq(2.0)
    # Overlap is the multiplicity-weighted excess over the union.
    result.overlap_seconds.should eq(5.0)
    result.sum_seconds.should eq(12.0)
  end

  it "handles one command and touching commands" do
    one = G32CommandSpans.summarize([{start_seconds: 11.0, end_seconds: 14.0}], 10.0, 16.0, 1)
    one.union_seconds.should eq(3.0)
    one.envelope_seconds.should eq(3.0)
    one.leading_seconds.should eq(1.0)
    one.trailing_seconds.should eq(2.0)
    one.internal_gap_seconds.should eq(0.0)
    one.max_gap_seconds.should eq(0.0)
    touching = G32CommandSpans.summarize([
      {start_seconds: 11.0, end_seconds: 12.0},
      {start_seconds: 12.0, end_seconds: 13.0},
    ], 10.0, 14.0, 2)
    touching.union_seconds.should eq(2.0)
    touching.overlap_seconds.should eq(0.0)
    touching.internal_gap_seconds.should eq(0.0)
  end

  it "agrees with an independent occupancy count for all three-command combinations" do
    candidates = [] of NamedTuple(start_seconds: Float64, end_seconds: Float64)
    5.times do |start|
      (start + 1..5).each do |finish|
        candidates << {start_seconds: (start + 1).to_f64, end_seconds: (finish + 1).to_f64}
      end
    end
    candidates.each do |a|
      candidates.each do |b|
        candidates.each do |c|
          spans = [a, b, c]
          occupancy = (1..5).map do |tick|
            spans.count { |span| span[:start_seconds] <= tick && span[:end_seconds] > tick }
          end
          result = G32CommandSpans.summarize(spans, 1.0, 6.0, 3)
          result.union_seconds.should eq(occupancy.count { |n| n > 0 }.to_f64)
          result.sum_seconds.should eq(occupancy.sum.to_f64)
          result.overlap_seconds.should eq((occupancy.sum - occupancy.count { |n| n > 0 }).to_f64)
        end
      end
    end
  end

  it "rejects missing, nonfinite, reversed, and zero timestamps" do
    expect_raises(ArgumentError) do
      G32CommandSpans.summarize([{start_seconds: nil, end_seconds: 11.0}], 10.0, 20.0, 1)
    end
    expect_raises(ArgumentError) do
      G32CommandSpans.summarize([{start_seconds: 11.0, end_seconds: nil}], 10.0, 20.0, 1)
    end
    [{Float64::NAN, 11.0}, {11.0, Float64::INFINITY}, {0.0, 0.0},
     {12.0, 11.0}, {11.0, 11.0}].each do |start_time, end_time|
      expect_raises(ArgumentError) do
        G32CommandSpans.summarize([{start_seconds: start_time, end_seconds: end_time}], 10.0, 20.0, 1)
      end
    end
  end

  it "requires a valid host interval and the exact expected command count" do
    spans = [{start_seconds: 11.0, end_seconds: 12.0}]
    [{Float64::NAN, 20.0}, {10.0, Float64::INFINITY}, {20.0, 10.0}, {10.0, 10.0}].each do |start_time, end_time|
      expect_raises(ArgumentError) { G32CommandSpans.summarize(spans, start_time, end_time, 1) }
    end
    [0, 2].each do |count|
      expect_raises(ArgumentError) { G32CommandSpans.summarize(spans, 10.0, 20.0, count) }
    end
    expect_raises(ArgumentError) do
      G32CommandSpans.summarize([] of NamedTuple(start_seconds: Float64, end_seconds: Float64), 10.0, 20.0, 1)
    end
  end

  it "only tolerates tiny rounding outside the host interval" do
    rounded = G32CommandSpans.summarize([{start_seconds: 9.9999995, end_seconds: 20.0000005}], 10.0, 20.0, 1)
    rounded.union_seconds.should eq(10.0)
    rounded.leading_seconds.should eq(0.0)
    rounded.trailing_seconds.should eq(0.0)
    [{9.999, 12.0}, {11.0, 20.001}].each do |start_time, end_time|
      expect_raises(ArgumentError) do
        G32CommandSpans.summarize([{start_seconds: start_time, end_seconds: end_time}], 10.0, 20.0, 1)
      end
    end
  end
end
