require "spec"
require "../src/ml/models/dory2/metal/p8_codec"
require "../scripts/dory2_reference/qbit_reconstruction"

describe ML::Dory2::Metal::P8Codec do
  codec = ML::Dory2::Metal::P8Codec
  gaussian = ML::GGUF::QwenQBitGaussianCodec
  half = ML::GGUF::Inkling2ColdP4Codec
  reference = Dory2Reference::QBitReconstruction

  it "exports the Gaussian encoder's exact Float32 decision thresholds for Metal" do
    boundaries = gaussian.raw_code_boundaries
    boundaries.size.should eq(127)
    boundaries.each_with_index do |x, i|
      below = (x.unsafe_as(UInt32) - 1_u32).unsafe_as(Float32)
      above = (x.unsafe_as(UInt32) + 1_u32).unsafe_as(Float32)
      gaussian.quantize_raw_code(below).should eq(i)
      gaussian.quantize_raw_code(x).should eq(i)
      gaussian.quantize_raw_code(above).should eq(i + 1)
      gaussian.quantize_raw_code(-below).should eq(255 - i)
      gaussian.quantize_raw_code(-x).should eq(255 - i)
      gaussian.quantize_raw_code(-above).should eq(254 - i)
    end
  end

  it "matches Gaussian codes and moments and the P8-tail reconstruction for each head" do
    heads = 5
    source = Array(UInt16).new(heads * 128) do |i|
      channel = i % 128
      case i // 128
      when 0 then 0x8000_u16
      when 1 then reference.round_f16(-0.375_f32)
      when 2 then reference.round_f16((((channel * 37) % 257) - 128).to_f32 / 17)
      when 3
        case channel
        when   0 then reference.round_f16(100.0_f32)
        when 127 then reference.round_f16(-100.0_f32)
        else          reference.round_f16(channel.even? ? 1.0_f32 : -1.0_f32)
        end
      else
        bits = ((channel * 911 + 17) % 0x7c00).to_u16
        channel.even? ? bits : bits | 0x8000_u16
      end
    end
    packed = Bytes.new(heads * ML::Dory2::Metal::P8Codec::HEAD_BYTES, 0xa5_u8)
    codec.pack!(Slice.new(source.to_unsafe, source.size), packed)
    restored = source.dup
    reference.reconstruct!(Slice.new(restored.to_unsafe, restored.size), 1, heads, 0, heads, 8, keep_outliers: true)
    limit = (0...256).max_of { |i| gaussian.reconstruct_raw_code(i.to_u8, 8).abs }

    heads.times do |head|
      values = Array(Float32).new(128) { |i| half.fp16_to_f32(source[head * 128 + i]) }
      encoded = gaussian.encode(values, 128, 8)
      mean, sigma = gaussian.tile_moments(encoded, 0)
      row = packed[head * ML::Dory2::Metal::P8Codec::HEAD_BYTES, ML::Dory2::Metal::P8Codec::HEAD_BYTES]
      row[128, 8].should eq(encoded.payload[0, 8])
      tails = [] of Int32
      128.times do |channel|
        raw = 0_u8
        bit_index = 127 - (channel ^ 7)
        8.times do |plane|
          raw |= 1_u8 << (7 - plane) if (encoded.payload[8 + plane * 16 + bit_index // 8] & (1_u8 << (bit_index % 8))) != 0
        end
        row[channel].should eq(raw)
        tails << channel if sigma != 0 && ((values[channel] - mean) / sigma).abs > limit
        reconstructed = mean + sigma * codec.levels[raw]
        expected = tails.last? == channel ? source[head * 128 + channel] : reference.round_f16(reconstructed)
        expected.should eq(restored[head * 128 + channel])
      end
      tails.size.should be <= 8
      8.times do |slot|
        channel = tails[slot]?
        row[136 + slot].should eq(channel ? channel.to_u8 : 255_u8)
        bits = IO::ByteFormat::LittleEndian.decode(UInt16, row[144 + slot * 2, 2])
        bits.should eq(channel ? source[head * 128 + channel] : 0_u16)
      end
    end
  end

  it "stores all eight tails in channel order and preserves a negative-zero tail" do
    source = Array(UInt16).new(256, 0_u16)
    channels = [0, 17, 32, 63, 64, 99, 126, 127]
    channels.each_with_index do |channel, i|
      source[channel] = reference.round_f16(i.even? ? 100.0_f32 : -100.0_f32)
    end
    (128...256).each { |i| source[i] = reference.round_f16(1.0_f32) }
    source[128 + 37] = 0x8000_u16
    packed = Bytes.new(320, 0xa5_u8)
    codec.pack!(Slice.new(source.to_unsafe, source.size), packed)
    8.times do |slot|
      packed[136 + slot].should eq(channels[slot].to_u8)
      IO::ByteFormat::LittleEndian.decode(UInt16, packed[144 + 2 * slot, 2]).should eq(source[channels[slot]])
    end
    packed[160 + 136].should eq(37_u8)
    IO::ByteFormat::LittleEndian.decode(UInt16, packed[160 + 144, 2]).should eq(0x8000_u16)
    packed[160 + 137, 7].all? { |byte| byte == 255_u8 }.should be_true
    packed[160 + 146, 14].all? { |byte| byte == 0_u8 }.should be_true
  end

  it "matches canonical codes and moments for mixed-scale binary16 heads" do
    rng = Random.new(0x50484338_u64)
    heads = 256
    source = Array(UInt16).new(heads * 128) do |i|
      channel = i % 128
      case i // 128
      when 0 then channel.even? ? 0x7bff_u16 : 0xfbff_u16
      when 1 then channel.even? ? 0x0001_u16 : 0x8001_u16
      when 2 then channel < 126 ? (channel.even? ? 0x7bff_u16 : 0xfbff_u16) : (channel - 126).to_u16
      else
        bits = rng.rand(65_536).to_u16
        (bits & 0x7c00_u16) >= 0x7800_u16 ? (bits & 0x83ff_u16) | 0x7400_u16 : bits
      end
    end
    packed = Bytes.new(heads * 160)
    codec.pack!(Slice.new(source.to_unsafe, source.size), packed)
    heads.times do |head|
      values = Array(Float32).new(128) { |i| half.fp16_to_f32(source[head * 128 + i]) }
      encoded = gaussian.encode(values, 128, 8)
      row = packed[head * 160, 160]
      row[128, 8].should eq(encoded.payload[0, 8])
      128.times do |channel|
        raw = 0_u8
        bit_index = 127 - (channel ^ 7)
        8.times do |plane|
          raw |= 1_u8 << (7 - plane) if (encoded.payload[8 + plane * 16 + bit_index // 8] & (1_u8 << (bit_index % 8))) != 0
        end
        row[channel].should eq(raw)
      end
    end
  end

  it "exposes the exact 256 reconstruction levels and fixed layout" do
    ML::Dory2::Metal::P8Codec::HEAD_BYTES.should eq(160)
    ML::Dory2::Metal::P8Codec::ROW_BYTES.should eq(16 * 160)
    levels = codec.levels
    levels.size.should eq(256)
    256.times do |i|
      levels[i].unsafe_as(UInt32).should eq(gaussian.reconstruct_raw_code(i.to_u8, 8).unsafe_as(UInt32))
    end
    levels[0] = 0.0_f32
    codec.levels[0].should_not eq(0.0_f32)
  end

  it "rejects finite heads whose non-tail reconstruction overflows FP16" do
    source = Array(UInt16).new(128, 0_u16)
    8.times { |i| source[i] = 0x7bff_u16 }
    reference_copy = source.dup
    expect_raises(ArgumentError, /overflows FP16/) do
      reference.reconstruct!(Slice.new(reference_copy.to_unsafe, 128), 1, 1, 0, 1, 8, keep_outliers: true)
    end
    expect_raises(ArgumentError, /overflows FP16/) do
      codec.pack!(Slice.new(source.to_unsafe, 128), Bytes.new(160))
    end
  end

  it "rejects malformed lengths and nonfinite halves, including a later head" do
    source = Array(UInt16).new(256, 0_u16)
    input = Slice.new(source.to_unsafe, source.size)
    expect_raises(ArgumentError) { codec.pack!(input[0, 127], Bytes.new(160)) }
    expect_raises(ArgumentError) { codec.pack!(input, Bytes.new(319)) }
    expect_raises(ArgumentError) { codec.pack!(input, Bytes.new(321)) }
    [0x7c00_u16, 0xfc00_u16, 0x7e01_u16].each do |bad|
      source[255] = bad
      expect_raises(ArgumentError, /finite/) { codec.pack!(input, Bytes.new(320)) }
    end
    codec.pack!(Slice(UInt16).empty, Bytes.empty)
    expect_raises(ArgumentError) { codec.pack!(Slice(UInt16).empty, Bytes.new(1)) }
  end

  it "packs zero through four compact tails and reconstructs the reference exactly" do
    channels = [0, 17, 63, 127]
    source = Array(UInt16).new(6 * 128, 0_u16)
    5.times do |head|
      channels.first(head).each_with_index do |channel, i|
        source[head * 128 + channel] = reference.round_f16(i.even? ? 100.125_f32 : -100.25_f32)
      end
    end
    (5 * 128...6 * 128).each { |i| source[i] = reference.round_f16(1.0_f32) }
    source[5 * 128 + 37] = 0x8000_u16
    input = Slice.new(source.to_unsafe, source.size)
    compact = Bytes.new(6 * 144, 0xa5_u8)
    wide = Bytes.new(6 * 160)
    codec.pack!(input, compact, compact: true)
    codec.pack!(input, wide)
    restored = source.dup
    reference.reconstruct!(Slice.new(restored.to_unsafe, restored.size), 1, 6, 0, 6, 8, keep_outliers: true)
    levels = codec.levels
    6.times do |head|
      row = compact[head * 144, 144]
      wide_row = wide[head * 160, 160]
      row[128, 8].should eq(wide_row[128, 8])
      mean = IO::ByteFormat::LittleEndian.decode(UInt32, row[128, 4]).unsafe_as(Float32)
      sigma = IO::ByteFormat::LittleEndian.decode(UInt32, row[132, 4]).unsafe_as(Float32)
      tails = wide_row[136, 8].take_while { |i| i != 255_u8 }
      tails.size.should eq(head < 5 ? head : 1)
      4.times do |slot|
        row[136 + slot].should eq(tails[slot]? || 255_u8)
        row[140 + slot].should eq(slot < tails.size ? (source[head * 128 + tails[slot].to_i] >> 8).to_u8 : 0_u8)
      end
      128.times do |channel|
        if slot = tails.index(channel.to_u8)
          bits = (row[140 + slot].to_u16 << 8) | row[channel].to_u16
          bits.should eq(source[head * 128 + channel])
          bits.should eq(restored[head * 128 + channel])
        else
          row[channel].should eq(wide_row[channel])
          reference.round_f16(mean + sigma * levels[row[channel]]).should eq(restored[head * 128 + channel])
        end
      end
    end
    compact[5 * 144 + 37].should eq(0_u8)
    compact[5 * 144 + 140].should eq(0x80_u8)
  end

  it "reconstructs identical FP16 bits from compact and wide heads" do
    # The first five heads have zero through four mandatory tails. The
    # last two make negative zero and a subnormal mandatory exceptions.
    channels = {0, 17, 63, 127}
    source = Array(UInt16).new(7 * 128) do |i|
      head = i // 128
      channel = i % 128
      if head >= 5
        channel == 37 ? (head == 5 ? 0x8000_u16 : 0x0001_u16) : 0x3c00_u16
      elsif (tail = channels.index(channel)) && tail < head
        reference.round_f16(tail.even? ? 100.125_f32 : -100.25_f32)
      elsif channel == 37
        0x8000_u16
      else
        reference.round_f16(channel.even? ? 1.0_f32 : -1.0_f32)
      end
    end
    input = Slice.new(source.to_unsafe, source.size)
    levels = codec.levels
    [false, true].each do |refine|
      compact = Bytes.new(7 * 144)
      wide = Bytes.new(7 * 160)
      codec.pack!(input, compact, compact: true, refine: refine)
      codec.pack!(input, wide, refine: refine)
      7.times do |head|
        c = compact[head * 144, 144]
        w = wide[head * 160, 160]
        c[128, 8].should eq(w[128, 8])
        (0...4).count { |slot| c[136 + slot] != 255_u8 }.should eq(head < 5 ? head : 1) unless refine
        (0...4).any? { |slot| c[136 + slot] == 37_u8 }.should be_true if head >= 5
        mean = IO::ByteFormat::LittleEndian.decode(UInt32, c[128, 4]).unsafe_as(Float32)
        sigma = IO::ByteFormat::LittleEndian.decode(UInt32, c[132, 4]).unsafe_as(Float32)
        128.times do |channel|
          cslot = (0...4).find { |slot| c[136 + slot] == channel }
          wslot = (0...8).find { |slot| w[136 + slot] == channel }
          cslot.should eq(wslot)
          compact_bits = if cslot
                           (c[140 + cslot].to_u16 << 8) | c[channel].to_u16
                         else
                           reference.round_f16(mean + sigma * levels[c[channel]])
                         end
          wide_bits = if wslot
                        IO::ByteFormat::LittleEndian.decode(UInt16, w[144 + 2 * wslot, 2])
                      else
                        reference.round_f16(mean + sigma * levels[w[channel]])
                      end
          compact_bits.should eq(wide_bits)
          compact_bits.should eq(source[head * 128 + channel]) if cslot
        end
      end
    end
  end

  it "requests wide storage for five through eight tails and permits wide repacking" do
    (5..8).each do |count|
      source = Array(UInt16).new(128, 0_u16)
      count.times { |i| source[i * 13] = reference.round_f16(i.even? ? 100.0_f32 : -100.0_f32) }
      input = Slice.new(source.to_unsafe, source.size)
      expect_raises(ML::Dory2::Metal::P8Codec::NeedsWide) do
        codec.pack!(input, Bytes.new(144), compact: true)
      end
      wide = Bytes.new(160)
      codec.pack!(input, wide)
      count.times { |i| wide[136 + i].should eq((i * 13).to_u8) }
    end
  end

  it "validates compact lengths and nonfinite values" do
    ML::Dory2::Metal::P8Codec::COMPACT_HEAD_BYTES.should eq(144)
    ML::Dory2::Metal::P8Codec::COMPACT_ROW_BYTES.should eq(2304)
    source = Array(UInt16).new(128, 0_u16)
    input = Slice.new(source.to_unsafe, source.size)
    expect_raises(ArgumentError) { codec.pack!(input[0, 127], Bytes.new(144), compact: true) }
    expect_raises(ArgumentError) { codec.pack!(input, Bytes.new(143), compact: true) }
    expect_raises(ArgumentError) { codec.pack!(input, Bytes.new(160), compact: true) }
    expect_raises(ArgumentError) { codec.pack!(input, Bytes.new(144)) }
    source[127] = 0x7c00_u16
    expect_raises(ArgumentError, /finite/) { codec.pack!(input, Bytes.new(144), compact: true) }
    codec.pack!(Slice(UInt16).empty, Bytes.empty, compact: true)
  end

  it "refines the largest rounded errors with stable ties in both layouts" do
    limit = (0...256).max_of { |i| gaussian.reconstruct_raw_code(i.to_u8, 8).abs }
    (0..9).each do |example|
      source = Array(UInt16).new(128) do |channel|
        case example
        when 0 then reference.round_f16(1.0_f32)
        when 1 then reference.round_f16(channel < 96 ? 1.0_f32 : 2.0_f32)
        else        channel % 13 == 0 && channel // 13 < example - 1 ? reference.round_f16((channel // 13).even? ? 100.0_f32 : -100.0_f32) : 0_u16
        end
      end
      input = Slice.new(source.to_unsafe, source.size)
      values = Array(Float32).new(128) { |i| half.fp16_to_f32(source[i]) }
      encoded = gaussian.encode(values, 128, 8)
      mean, sigma = gaussian.tile_moments(encoded, 0)
      mandatory = (0...128).select { |i| sigma != 0 && ((values[i] - mean) / sigma).abs > limit }
      mandatory.size.should eq(example < 2 ? 0 : example - 1)
      restored = source.dup
      reference.reconstruct!(Slice.new(restored.to_unsafe, 128), 1, 1, 0, 1, 8, keep_outliers: true)
      errors = Array(Float32).new(128) { |i| (values[i] - half.fp16_to_f32(restored[i])).abs }
      candidates = (0...128).select { |i| !mandatory.includes?(i) && errors[i] > 0.0_f32 }
      extra = candidates.sort_by { |i| {-errors[i], i} }.first(Math.max(0, 4 - mandatory.size))
      expected = (mandatory + extra).sort
      expected.should eq([] of Int32) if example == 0
      expected.should eq([96, 97, 98, 99]) if example == 1

      plain = Bytes.new(160)
      wide = Bytes.new(160)
      codec.pack!(input, plain)
      codec.pack!(input, wide, refine: true)
      wide[0, 136].should eq(plain[0, 136])
      wide[136, 8].take_while { |i| i != 255_u8 }.map(&.to_i).should eq(expected)
      8.times do |slot|
        bits = IO::ByteFormat::LittleEndian.decode(UInt16, wide[144 + 2 * slot, 2])
        bits.should eq(slot < expected.size ? source[expected[slot]] : 0_u16)
      end
      wide.should eq(plain) if mandatory.size >= 4

      compact = Bytes.new(144)
      if mandatory.size > 4
        expect_raises(ML::Dory2::Metal::P8Codec::NeedsWide) { codec.pack!(input, compact, compact: true, refine: true) }
      else
        codec.pack!(input, compact, compact: true, refine: true)
        compact[128, 8].should eq(wide[128, 8])
        compact[136, 4].take_while { |i| i != 255_u8 }.map(&.to_i).should eq(expected)
        4.times do |slot|
          compact[140 + slot].should eq(slot < expected.size ? (source[expected[slot]] >> 8).to_u8 : 0_u8)
        end
        128.times do |channel|
          compact[channel].should eq(expected.includes?(channel) ? (source[channel] & 0xff_u16).to_u8 : wide[channel])
        end
      end
    end
  end

  it "still rejects overflowing reconstructions when refinement is enabled" do
    source = Array(UInt16).new(128, 0_u16)
    8.times { |i| source[i] = 0x7bff_u16 }
    input = Slice.new(source.to_unsafe, source.size)
    expect_raises(ArgumentError, /overflows FP16/) { codec.pack!(input, Bytes.new(160), refine: true) }
    expect_raises(ArgumentError, /overflows FP16/) { codec.pack!(input, Bytes.new(144), compact: true, refine: true) }
  end
end
