require "spec"
require "../src/ml/models/dory2/metal/p8_pages_codec"

private alias PagedP8 = ML::Dory2::Metal::PagedP8Codec
private alias P8 = ML::Dory2::Metal::P8Codec
private alias Half = ML::GGUF::Inkling2ColdP4Codec

private def p8_page_fixture : Array(UInt16)
  source = Array(UInt16).new(PagedP8::PAGE_VALUES, 0_u16)
  1.upto(PagedP8::ROWS_PER_PAGE - 1) do |row|
    PagedP8::HEADS_PER_ROW.times do |head|
      base = (row * PagedP8::VALUES_PER_ROW + head * PagedP8::VALUES_PER_HEAD)
      PagedP8::VALUES_PER_HEAD.times do |channel|
        # A narrow finite range gives many small reconstruction residuals while
        # avoiding mandatory Wide tails.
        source[base + channel] = (0x3800 + ((channel * 193 + head * 53 + row * 101) % 1024)).to_u16
      end
    end
  end
  source
end

private def p8_source(rows : Int32) : Array(UInt16)
  Array(UInt16).new(rows * PagedP8::VALUES_PER_ROW, 0_u16)
end

describe PagedP8 do
  it "matches native Compact4 refinement and spends Wide8 slots on more residuals" do
    source = p8_page_fixture
    input = Slice.new(source.to_unsafe, source.size)
    result = PagedP8.candidates(input)
    compact = result.compact.not_nil!
    compact_decoded = result.compact_decoded.not_nil!
    wide_decoded = result.wide_decoded

    native_compact = Bytes.new(PagedP8::COMPACT_PAGE_BYTES, 0_u8)
    P8.pack!(input, native_compact, compact: true, refine: true)
    compact.should eq(native_compact)

    compact_error = 0.0_f64
    wide_error = 0.0_f64
    source.each_with_index do |bits, i|
      value = Half.fp16_to_f32(bits).to_f64
      compact_delta = value - Half.fp16_to_f32(compact_decoded[i]).to_f64
      wide_delta = value - Half.fp16_to_f32(wide_decoded[i]).to_f64
      compact_error += compact_delta * compact_delta
      wide_error += wide_delta * wide_delta
    end
    wide_error.should be < compact_error
    wide_error.should be <= compact_error
  end

  it "marks pages with more than four mandatory outliers Wide and preserves row zero" do
    source = p8_source(32)
    source[0] = 0x8000_u16
    source[1] = 0x0001_u16
    head = PagedP8::VALUES_PER_ROW + 3 * PagedP8::VALUES_PER_HEAD
    [0, 17, 32, 63, 99].each_with_index do |channel, index|
      source[head + channel] = index.even? ? 0x5640_u16 : 0xd640_u16
    end

    candidates = PagedP8.candidates(Slice.new(source.to_unsafe, source.size))
    candidates.compact.should be_nil
    [0, 17, 32, 63, 99].each do |channel|
      candidates.wide_decoded[PagedP8::VALUES_PER_ROW + 3 * PagedP8::VALUES_PER_HEAD + channel].should eq(source[head + channel])
    end

    expect_raises(ArgumentError, /requires Wide/) do
      PagedP8.pack(Slice.new(source.to_unsafe, source.size), [] of Int32)
    end
    packed = PagedP8.pack(Slice.new(source.to_unsafe, source.size), [0])
    entry = IO::ByteFormat::LittleEndian.decode(UInt32, packed[PagedP8::DIRECTORY_OFFSET, 4])
    (entry & 1_u32).should eq(1_u32)
    (entry & 0xffff_fffe_u32).should eq(4112_u32)
    PagedP8.validate!(packed, 32)
    restored = PagedP8.decode(packed, 32)
    PagedP8::VALUES_PER_ROW.times { |i| restored[i].should eq(source[i]) }
  end

  it "uses absolute aligned offsets and preserves headers and mandatory tails across mixed pages" do
    source = p8_source(64)
    source[0] = 0x8000_u16
    source[1] = 0x0001_u16
    second_head = 32 * PagedP8::VALUES_PER_ROW + 4 * PagedP8::VALUES_PER_HEAD
    [3, 22, 43, 71, 95].each_with_index do |channel, index|
      source[second_head + channel] = index.even? ? 0x5640_u16 : 0xd640_u16
    end

    packed = PagedP8.pack(Slice.new(source.to_unsafe, source.size), [1])
    first_entry = IO::ByteFormat::LittleEndian.decode(UInt32, packed[PagedP8::DIRECTORY_OFFSET, 4])
    second_entry = IO::ByteFormat::LittleEndian.decode(UInt32, packed[PagedP8::DIRECTORY_OFFSET + 4, 4])
    (first_entry & 1_u32).should eq(0_u32)
    (first_entry & 0xffff_fffe_u32).should eq(4112_u32)
    (second_entry & 1_u32).should eq(1_u32)
    (second_entry & 0xffff_fffe_u32).should eq((4112 + PagedP8::COMPACT_PAGE_BYTES).to_u32)
    restored = PagedP8.decode(packed, 64)
    PagedP8::VALUES_PER_ROW.times { |i| restored[i].should eq(source[i]) }
    [3, 22, 43, 71, 95].each do |channel|
      restored[second_head + channel].should eq(source[second_head + channel])
    end
  end

  it "rejects malformed directories, page extents, row counts, and overflowing inputs" do
    source = p8_source(32)
    packed = PagedP8.pack(Slice.new(source.to_unsafe, source.size), [] of Int32)
    expect_raises(ArgumentError) { PagedP8.validate!(packed[0, packed.size - 1], 32) }
    expect_raises(ArgumentError) { PagedP8.validate!(packed, 31) }
    expect_raises(ArgumentError) { PagedP8.validate!(Bytes.empty, 262_144) }

    bad_offset = packed.dup
    IO::ByteFormat::LittleEndian.encode(4114_u32, bad_offset[PagedP8::DIRECTORY_OFFSET, 4])
    expect_raises(ArgumentError, /offsets/) { PagedP8.validate!(bad_offset, 32) }
    expect_raises(ArgumentError, /offsets/) { PagedP8.validate_directory!(bad_offset, 32) }
    bad_header = packed.dup
    IO::ByteFormat::LittleEndian.encode(0x7c00_u16, bad_header[0, 2])
    expect_raises(ArgumentError, /nonfinite/) { PagedP8.validate_directory!(bad_header, 32) }

    bad_dummy = packed.dup
    IO::ByteFormat::LittleEndian.encode(0x3f80_0000_u32, bad_dummy[4112 + 128, 4])
    expect_raises(ArgumentError, /dummy/) { PagedP8.validate!(bad_dummy, 32) }

    overflow = p8_source(32)
    base = PagedP8::VALUES_PER_ROW
    8.times { |channel| overflow[base + channel] = 0x7bff_u16 }
    expect_raises(ArgumentError, /overflows FP16/) do
      PagedP8.candidates(Slice.new(overflow.to_unsafe, overflow.size))
    end
  end
end
