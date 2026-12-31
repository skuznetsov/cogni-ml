require "spec"
require "../scripts/dory2_reference/qbit_reconstruction"

describe Dory2Reference::QBitReconstruction do
  reconstruction = Dory2Reference::QBitReconstruction
  gaussian = ML::GGUF::QwenQBitGaussianCodec
  half = ML::GGUF::Inkling2ColdP4Codec

  it "holds the true next tokens out of prefill and scores the shifted labels stably" do
    ids = [7, 9, 2, 0, 1]
    prompt, inputs, labels = reconstruction.heldout(ids, 2)
    prompt.should eq([7, 9])
    inputs.should eq([2, 0])
    labels.should eq([0, 1])
    ids.should eq([7, 9, 2, 0, 1])
    rows = [[10000.0_f32, 10000.0_f32], [-10000.0_f32, -9999.0_f32]]
    expected = (Math.log(2.0) + Math.log(1.0 + Math.exp(-1.0))) / 2
    reconstruction.mean_nll(rows, labels).should be_close(expected, 1e-12)
    expect_raises(ArgumentError) { reconstruction.heldout(ids, 4) }
    expect_raises(ArgumentError) { reconstruction.heldout(ids, 0) }
    expect_raises(ArgumentError) { reconstruction.mean_nll(rows, [0]) }
    expect_raises(ArgumentError) { reconstruction.mean_nll(rows, [0, -1]) }
    expect_raises(ArgumentError) { reconstruction.mean_nll([[Float32::INFINITY]], [0]) }
  end

  it "rounds finite binary16 values and adjacent midpoints to nearest even" do
    0x7c00.times do |bits|
      positive = bits.to_u16
      value = half.fp16_to_f32(positive)
      reconstruction.round_f16(value).should eq(positive)
      reconstruction.round_f16(-value).should eq(positive | 0x8000_u16)
      next if bits == 0x7bff

      following = half.fp16_to_f32((bits + 1).to_u16)
      midpoint = (value + following) * 0.5_f32
      expected = (bits.even? ? bits : bits + 1).to_u16
      reconstruction.round_f16(midpoint).should eq(expected)
      reconstruction.round_f16(-midpoint).should eq(expected | 0x8000_u16)
      midpoint_bits = midpoint.unsafe_as(UInt32)
      reconstruction.round_f16((midpoint_bits - 1_u32).unsafe_as(Float32)).should eq(positive)
      reconstruction.round_f16((midpoint_bits + 1_u32).unsafe_as(Float32)).should eq((bits + 1).to_u16)
    end
  end

  it "rejects nonfinite and overflowing results" do
    [Float32::NAN, Float32::INFINITY, -Float32::INFINITY, 65520.0_f32, -65520.0_f32].each do |value|
      expect_raises(ArgumentError) { reconstruction.round_f16(value) }
    end
    reconstruction.round_f16(65519.0_f32).should eq(0x7bff_u16)
  end

  it "uses separate 128-value Gaussian blocks and leaves unselected heads intact" do
    heads = 16
    rows = 3
    values = 128
    original = Array(UInt16).new(rows * heads * values) do |i|
      head = i // values
      channel = i % values
      reconstruction.round_f16((((channel * 37 + head * 19) % 257) - 128).to_f32 / (11 + head).to_f32)
    end
    [4, 6, 8].each do |precision|
      [{0, 16}, {0, 8}, {8, 8}].each do |(first, count)|
        actual = original.dup
        bytes = reconstruction.reconstruct!(Slice.new(actual.to_unsafe, actual.size), rows, heads, first, count, precision)
        bytes.should eq(rows * count * (8 + 16 * precision))
        rows.times do |row|
          heads.times do |head|
            offset = (row * heads + head) * values
            if head.in?(first...(first + count))
              input = Array(Float32).new(values) { |i| half.fp16_to_f32(original[offset + i]) }
              decoded = gaussian.decode(gaussian.encode(input, values, precision))
              values.times do |i|
                expected = precision == 4 ? ML::Float16Bits.truncate_f32(decoded[i]) : reconstruction.round_f16(decoded[i])
                actual[offset + i].should eq(expected)
              end
            else
              actual[offset, values].should eq(original[offset, values])
            end
          end
        end
      end
    end
  end

  it "preserves only values outside the two-sided reconstruction range when requested" do
    # One head of alternating signs with two large tails, one constant head,
    # and one untouched head. Code 255 is near zero in this sign convention.
    original = Array(UInt16).new(3 * 128) { |i| reconstruction.round_f16(i.even? ? 1.0_f32 : -1.0_f32) }
    original[128] = reconstruction.round_f16(100.0_f32)
    original[255] = reconstruction.round_f16(-100.0_f32)
    (256...384).each { |i| original[i] = reconstruction.round_f16(-2.0_f32) }
    [6, 8].each do |precision|
      plain = original.dup
      kept = original.dup
      base = reconstruction.reconstruct!(Slice.new(plain.to_unsafe, plain.size), 1, 3, 1, 2, precision)
      stats = reconstruction.reconstruct_with_stats!(Slice.new(kept.to_unsafe, kept.size), 1, 3, 1, 2, precision, keep_outliers: true)
      stats.packed_bytes.should eq(base + 2 * 2 + 2 * 3)
      stats.tail_exceptions.should eq(2)
      kept.first(128).should eq(original.first(128))
      kept[256, 128].should eq(original[256, 128])
      plain[129].should_not eq(original[129])
      kept[129, 126].should eq(plain[129, 126])
      {128, 255}.each do |i|
        plain[i].should_not eq(original[i])
        kept[i].should eq(original[i])
      end
    end
    expect_raises(ArgumentError) do
      reconstruction.reconstruct!(Slice.new(original.to_unsafe, original.size), 1, 3, 0, 1, 4, keep_outliers: true)
    end
  end

  it "refines P8 heads by stored-half error after preserving every mandatory tail" do
    limit = (0...256).max_of { |raw| gaussian.reconstruct_raw_code(raw.to_u8, 8).abs }
    [0, 1, 3, 4, 6].each do |tail_count|
      input = Array(UInt16).new(128) do |i|
        value = if i < tail_count
                  i.even? ? 100.0_f32 : -100.0_f32
                else
                  [1.0_f32, -1.0_f32, 0.375_f32, -0.375_f32][i % 4]
                end
        reconstruction.round_f16(value)
      end
      values = input.map { |bits| half.fp16_to_f32(bits) }
      encoded = gaussian.encode(values, 128, 8)
      decoded = gaussian.decode(encoded)
      mean, sigma = gaussian.tile_moments(encoded, 0)
      tails = (0...128).select { |i| sigma != 0 && ((values[i] - mean) / sigma).abs > limit }
      tails.size.should eq(tail_count)
      ranked = (0...128).reject { |i| tails.includes?(i) }.map do |i|
        stored = half.fp16_to_f32(reconstruction.round_f16(decoded[i]))
        {i, (values[i] - stored).abs}
      end.select { |entry| entry[1] > 0 }.sort_by { |entry| {-entry[1], entry[0]} }
      if tail_count == 0
        ranked.size.should be >= 4
        ranked[0][1].should eq(ranked[1][1]) # repeated values exercise channel-order ties
      end
      extra = Math.min(Math.max(0, 4 - tails.size), ranked.size)
      kept = tails + ranked.first(extra).map { |entry| entry[0] }
      expected = Array(UInt16).new(128) do |i|
        kept.includes?(i) ? input[i] : reconstruction.round_f16(decoded[i])
      end

      actual = input.dup
      bytes = reconstruction.reconstruct!(Slice.new(actual.to_unsafe, actual.size), 1, 1, 0, 1, 8,
        keep_outliers: true, refine: true)
      actual.should eq(expected)
      bytes.should eq(encoded.payload.size + sizeof(UInt16) + kept.size * 3)

      unrefined = input.dup
      explicit_off = input.dup
      default_bytes = reconstruction.reconstruct!(Slice.new(unrefined.to_unsafe, unrefined.size), 1, 1, 0, 1, 8,
        keep_outliers: true)
      off_bytes = reconstruction.reconstruct!(Slice.new(explicit_off.to_unsafe, explicit_off.size), 1, 1, 0, 1, 8,
        keep_outliers: true, refine: false)
      explicit_off.should eq(unrefined)
      off_bytes.should eq(default_bytes)
      default_bytes.should eq(encoded.payload.size + sizeof(UInt16) + tails.size * 3)
    end
  end

  it "allows fewer than four exceptions when no stored-half errors remain" do
    input = Array(UInt16).new(128, reconstruction.round_f16(-2.0_f32))
    bytes = reconstruction.reconstruct!(Slice.new(input.to_unsafe, input.size), 1, 1, 0, 1, 8,
      keep_outliers: true, refine: true)
    bytes.should eq(136 + sizeof(UInt16))
    input.should eq(Array(UInt16).new(128, reconstruction.round_f16(-2.0_f32)))
  end

  it "ranks the rounded store per head and breaks equal errors by channel" do
    # Channel 110 has more error than 55 before rounding. The stored-half
    # errors tie, so channel 55 wins the fourth exception.
    original = Array(UInt16).new(2 * 3 * 128) do |i|
      value = (((i % 128 * 37 + 39) % 257) - 128).to_f32 / 31.0_f32
      reconstruction.round_f16(value)
    end
    plain = original.dup
    reconstruction.reconstruct!(Slice.new(plain.to_unsafe, plain.size), 2, 3, 1, 1, 8, keep_outliers: true)
    expected = plain.dup
    {1, 4}.each do |head|
      {96, 34, 61, 55}.each do |channel|
        i = head * 128 + channel
        plain[i].should_not eq(original[i])
        expected[i] = original[i]
      end
      plain[head * 128 + 110].should_not eq(original[head * 128 + 110])
    end
    actual = original.dup
    bytes = reconstruction.reconstruct!(Slice.new(actual.to_unsafe, actual.size), 2, 3, 1, 1, 8,
      keep_outliers: true, refine: true)
    actual.should eq(expected)
    bytes.should eq(2 * (136 + sizeof(UInt16) + 4 * 3))
  end

  it "validates refinement even for an empty span" do
    empty = Slice(UInt16).empty
    [4, 6, 8].each do |precision|
      expect_raises(ArgumentError) { reconstruction.reconstruct!(empty, 0, 1, 0, 1, precision, refine: true) }
    end
    [4, 6].each do |precision|
      expect_raises(ArgumentError) do
        reconstruction.reconstruct!(empty, 0, 1, 0, 1, precision, keep_outliers: true, refine: true)
      end
    end
    reconstruction.reconstruct!(empty, 0, 1, 0, 1, 8, keep_outliers: true, refine: true).should eq(0)
  end

  it "rejects invalid spans and nonfinite source heads" do
    data = Array(UInt16).new(128, 0_u16)
    expect_raises(ArgumentError) { reconstruction.reconstruct!(Slice.new(data.to_unsafe, data.size), 1, 1, 0, 2, 6) }
    expect_raises(ArgumentError) { reconstruction.reconstruct!(Slice.new(data.to_unsafe, data.size), 1, 1, 0, 1, 5) }
    expect_raises(ArgumentError, /too small/) { reconstruction.reconstruct!(Slice.new(data.to_unsafe, data.size), 2, 1, 0, 1, 6) }
    data[17] = 0x7c00_u16
    expect_raises(ArgumentError, /finite/) { reconstruction.reconstruct!(Slice.new(data.to_unsafe, data.size), 1, 1, 0, 1, 6) }
    reconstruction.reconstruct!(Slice(UInt16).empty, 0, 1, 0, 1, 8).should eq(0)
  end
end
