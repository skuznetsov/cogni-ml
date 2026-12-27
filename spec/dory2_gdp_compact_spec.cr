require "spec"
require "../src/ml/models/dory2/metal/gdp_compact"

private alias GDPCompact = ML::Dory2::Metal::GDPCompact

private def gdp_compact_read_u16(bytes : Bytes, offset : Int32) : UInt16
  bytes[offset].to_u16 | (bytes[offset + 1].to_u16 << 8)
end

private def gdp_compact_write_u16(bytes : Bytes, offset : Int32, value : UInt16) : Nil
  bytes[offset] = (value & 0xff_u16).to_u8
  bytes[offset + 1] = (value >> 8).to_u8
end

private def gdp_compact_test_half(exponent : Int32, fraction : Int32) : UInt16
  ((exponent << 10) | fraction).to_u16
end

private def gdp_compact_fixture(rows : Int32) : Bytes
  source = Bytes.new(rows * GDPCompact::Q4_NATIVE_ROW_BYTES)
  bases = [{0, 3}, {2, 0}, {15, 7}]
  rows.times do |row|
    base_d, base_min = bases[row]
    GDPCompact::Q4_BLOCKS_PER_ROW.times do |block|
      native = row * GDPCompact::Q4_NATIVE_ROW_BYTES + block * GDPCompact::Q4_BLOCK_BYTES
      d_exp = base_d + block % 8
      min_exp = base_min + block % 8
      d_frac = (row * 101 + block * 29 + 7) % 1024
      min_frac = (row * 53 + block * 47 + 11) % 1024
      d_bits = gdp_compact_test_half(d_exp, d_frac)
      min_bits = gdp_compact_test_half(min_exp, min_frac)

      if row == 0 && block == 0
        d_bits = 0_u16
      elsif row == 0 && block == 1
        d_bits = 0x0007_u16
      end
      gdp_compact_write_u16(source, native, d_bits)
      gdp_compact_write_u16(source, native + 2, min_bits)
      12.times do |i|
        source[native + 4 + i] = ((row * 19 + block * 7 + i * 13) & 0xff).to_u8
      end
      128.times do |i|
        source[native + 16 + i] = ((row * 31 + block * 11 + i * 17) & 0xff).to_u8
      end
    end
  end
  source
end

private def gdp_compact_decode_pair(row : Bytes, block : Int32) : {UInt16, UInt16}
  bit = block * 26
  offset = GDPCompact::Q4_CODES_BYTES_PER_ROW + GDPCompact::Q4_SCALE_BYTES_PER_ROW + bit // 8
  shift = bit % 8
  word = row[offset].to_u32 |
         (row[offset + 1].to_u32 << 8) |
         (row[offset + 2].to_u32 << 16) |
         (row[offset + 3].to_u32 << 24)
  pair = word >> shift
  d_code = pair & 0x1fff_u32
  min_code = (pair >> 13) & 0x1fff_u32
  exponents = row[GDPCompact::Q4_ROW_BYTES - 1]
  base_d = (exponents & 0x0f_u8).to_u32
  base_min = (exponents >> 4).to_u32
  d_half = (((base_d + (d_code >> 10)) << 10) | (d_code & 0x03ff_u32)).to_u16
  min_half = (((base_min + (min_code >> 10)) << 10) | (min_code & 0x03ff_u32)).to_u16
  {d_half, min_half}
end

describe GDPCompact do
  it "packs Q4_K rows to 1720 bytes and reconstructs every header and code exactly" do
    rows = 3
    source = gdp_compact_fixture(rows)
    packed = Bytes.new(rows * GDPCompact::Q4_ROW_BYTES, 0xa5_u8)
    GDPCompact.pack_q4_k_matrix!(source, rows, packed)

    packed.size.should eq(rows * GDPCompact::Q4_ROW_BYTES)
    GDPCompact::Q4_ROW_BYTES.should eq(1720)
    (GDPCompact::Q4_ROW_BYTES % 8).should eq(0)
    (rows * GDPCompact::Q4_NATIVE_ROW_BYTES - packed.size).should eq(rows * 8)

    rows.times do |row|
      packed_row = packed[row * GDPCompact::Q4_ROW_BYTES, GDPCompact::Q4_ROW_BYTES]
      GDPCompact::Q4_BLOCKS_PER_ROW.times do |block|
        native = row * GDPCompact::Q4_NATIVE_ROW_BYTES + block * GDPCompact::Q4_BLOCK_BYTES
        d_half, min_half = gdp_compact_decode_pair(packed_row, block)
        d_half.should eq(gdp_compact_read_u16(source, native))
        min_half.should eq(gdp_compact_read_u16(source, native + 2))

        scale_offset = GDPCompact::Q4_CODES_BYTES_PER_ROW + block * 12
        12.times do |i|
          packed_row[scale_offset + i].should eq(source[native + 4 + i])
        end

        code_offset = block * 128
        128.times do |i|
          packed_row[code_offset + i].should eq(source[native + 16 + i])
        end
      end
    end
  end

  it "rejects signed, nonfinite, or wider-than-eight-exponent rows without publishing partial output" do
    original = gdp_compact_fixture(3)
    mutations = [
      {0, 0x8001_u16},                               # Negative finite d.
      {0, 0x7c00_u16},                               # Infinite d.
      {11 * GDPCompact::Q4_BLOCK_BYTES, 0x2001_u16}, # Row span exceeds seven.
    ]

    mutations.each do |(target, bits)|
      source = original.dup
      gdp_compact_write_u16(source, target, bits)
      packed = Bytes.new(3 * GDPCompact::Q4_ROW_BYTES, 0xa5_u8)
      expect_raises(GDPCompact::NeedsWide) do
        GDPCompact.pack_q4_k_matrix!(source, 3, packed)
      end
      packed.all? { |byte| byte == 0xa5_u8 }.should be_true
    end

    source = original.dup
    12.times do |block|
      native = 2 * GDPCompact::Q4_NATIVE_ROW_BYTES + block * GDPCompact::Q4_BLOCK_BYTES
      gdp_compact_write_u16(source, native, 0x4000_u16)
      gdp_compact_write_u16(source, native + 2, 0x4000_u16)
    end
    packed = Bytes.new(3 * GDPCompact::Q4_ROW_BYTES, 0xa5_u8)
    expect_raises(GDPCompact::NeedsWide) do
      GDPCompact.pack_q4_k_matrix!(source, 3, packed)
    end
    packed.all? { |byte| byte == 0xa5_u8 }.should be_true
  end

  it "rejects read-only or overlapping storage before writing" do
    raw = gdp_compact_fixture(1)
    backing = Bytes.new(raw.size + 32)
    backing[16, raw.size].copy_from(raw)
    expected = backing.dup
    [0, 16, 32].each do |offset|
      expect_raises(ArgumentError, /overlap/i) do
        GDPCompact.pack_q4_k_matrix!(backing[16, raw.size], 1, backing[offset, GDPCompact::Q4_ROW_BYTES])
      end
      backing.should eq(expected)
    end
    readonly = Bytes.new(backing.to_unsafe, GDPCompact::Q4_ROW_BYTES, read_only: true)
    expect_raises(ArgumentError, /read-only/i) { GDPCompact.pack_q4_k_matrix!(raw, 1, readonly) }
    backing.should eq(expected)
  end

  it "rejects incorrect extents before writing" do
    expect_raises(ArgumentError) { GDPCompact.pack_q4_k_matrix!(Bytes.empty, 0, Bytes.empty) }
    source = gdp_compact_fixture(1)
    packed = Bytes.new(GDPCompact::Q4_ROW_BYTES - 1, 0xa5_u8)
    expect_raises(ArgumentError) do
      GDPCompact.pack_q4_k_matrix!(source, 1, packed)
    end
    packed.all? { |byte| byte == 0xa5_u8 }.should be_true
    expect_raises(ArgumentError) do
      GDPCompact.pack_q4_k_matrix!(source[0, source.size - 1], 1, Bytes.new(GDPCompact::Q4_ROW_BYTES))
    end
    expect_raises(ArgumentError) do
      GDPCompact.pack_q4_k_matrix!(source, -1, Bytes.empty)
    end
  end
end
