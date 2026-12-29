require "spec"
require "../src/ml/models/dory2/metal/gdp_slim"

private alias GDPSlim = ML::Dory2::Metal::GDPSlim

private def gdp_slim_write_u16(bytes : Bytes, offset : Int32, value : UInt16) : Nil
  bytes[offset] = (value & 0xff_u16).to_u8
  bytes[offset + 1] = (value >> 8).to_u8
end

private def gdp_slim_fixture(rows : Int32) : Bytes
  source = Bytes.new(rows * GDPSlim::Q6_NATIVE_ROW_BYTES)
  rows.times do |row|
    GDPSlim::Q6_BLOCKS_PER_ROW.times do |block|
      native = row * GDPSlim::Q6_NATIVE_ROW_BYTES + block * GDPSlim::Q6_BLOCK_BYTES
      GDPSlim::Q6_CODE_BYTES_PER_BLOCK.times do |i|
        source[native + i] = ((row * 37 + block * 19 + i * 11) & 0xff).to_u8
      end
      omitted = (row * 7 + block * 5) % GDPSlim::Q6_SCALE_BYTES_PER_BLOCK
      GDPSlim::Q6_SCALE_BYTES_PER_BLOCK.times do |i|
        value = ((row * 41 + block * 23 + i * 13) & 0xff).to_u8
        value = 0x7f_u8 if value == 0x80_u8
        source[native + GDPSlim::Q6_CODE_BYTES_PER_BLOCK + i] = value
      end
      source[native + GDPSlim::Q6_CODE_BYTES_PER_BLOCK + omitted] = 0x80_u8
      gdp_slim_write_u16(source, native + GDPSlim::Q6_D_OFFSET,
        ((row * 997 + block * 137 + 0x3555) & 0xffff).to_u16)
    end
  end
  source
end

private def gdp_slim_scale_index(row : Bytes, block : Int32) : Int32
  packed = row[GDPSlim::Q6_SCALE_INDEX_OFFSET + block // 2]
  block.even? ? (packed & 0x0f_u8).to_i : (packed >> 4).to_i
end

private def gdp_slim_scale(row : Bytes, block : Int32, scale : Int32) : UInt8
  omitted = gdp_slim_scale_index(row, block)
  return 0x80_u8 if scale == omitted
  packed = scale < omitted ? scale : scale - 1
  row[GDPSlim::Q6_CODES_BYTES_PER_ROW + block * 15 + packed]
end

private def gdp_slim_simd_pair_scale(row : Bytes, block : Int32, scale : Int32) : UInt8
  omitted = gdp_slim_scale_index(row, block)
  return 0x80_u8 if scale == omitted

  pair_block = (block // 2) * 2
  packed = scale < omitted ? scale : scale - 1
  pair_offset = GDPSlim::Q6_CODES_BYTES_PER_ROW + pair_block * 15
  byte_offset = (block - pair_block) * 15 + packed
  word_offset = pair_offset + (byte_offset // 2) * 2
  word = row[word_offset].to_u16 | (row[word_offset + 1].to_u16 << 8)
  ((word >> ((byte_offset & 1) * 8)) & 0xff_u16).to_u8
end

describe GDPSlim do
  it "packs Q6_K GDP rows to 2514 bytes and reconstructs every code, scale, index, and d exactly" do
    rows = 3
    source = gdp_slim_fixture(rows)
    packed = Bytes.new(rows * GDPSlim::Q6_ROW_BYTES, 0xa5_u8)
    GDPSlim.pack_q6_k_matrix!(source, rows, packed)

    GDPSlim::Q6_ROW_BYTES.should eq(2514)
    (GDPSlim::Q6_ROW_BYTES % 2).should eq(0)
    (GDPSlim::Q6_NATIVE_ROW_BYTES - GDPSlim::Q6_ROW_BYTES).should eq(6)
    (rows * GDPSlim::Q6_NATIVE_ROW_BYTES - packed.size).should eq(rows * 6)

    rows.times do |row|
      packed_row = packed[row * GDPSlim::Q6_ROW_BYTES, GDPSlim::Q6_ROW_BYTES]
      GDPSlim::Q6_BLOCKS_PER_ROW.times do |block|
        native = row * GDPSlim::Q6_NATIVE_ROW_BYTES + block * GDPSlim::Q6_BLOCK_BYTES
        code_offset = block * GDPSlim::Q6_CODE_BYTES_PER_BLOCK
        GDPSlim::Q6_CODE_BYTES_PER_BLOCK.times do |i|
          packed_row[code_offset + i].should eq(source[native + i])
        end

        GDPSlim::Q6_SCALE_BYTES_PER_BLOCK.times do |scale|
          gdp_slim_scale(packed_row, block, scale).should eq(
            source[native + GDPSlim::Q6_CODE_BYTES_PER_BLOCK + scale])
        end

        packed_d = GDPSlim::Q6_D_VALUES_OFFSET + block * 2
        2.times do |i|
          packed_row[packed_d + i].should eq(source[native + GDPSlim::Q6_D_OFFSET + i])
        end
      end
    end
  end

  it "models the aligned SIMD pair gather across every signed scale and omission boundary" do
    rows = 3
    source = gdp_slim_fixture(rows)
    packed = Bytes.new(rows * GDPSlim::Q6_ROW_BYTES)
    GDPSlim.pack_q6_k_matrix!(source, rows, packed)
    omitted_seen = Array(Bool).new(16, false)

    rows.times do |row|
      packed_row = packed[row * GDPSlim::Q6_ROW_BYTES, GDPSlim::Q6_ROW_BYTES]
      GDPSlim::Q6_BLOCKS_PER_ROW.times do |block|
        omitted = gdp_slim_scale_index(packed_row, block)
        omitted_seen[omitted] = true
        pair_start = GDPSlim::Q6_CODES_BYTES_PER_ROW + (block // 2) * 30
        (pair_start % 2).should eq(0)
        (pair_start + 30 <= GDPSlim::Q6_CODES_BYTES_PER_ROW + GDPSlim::Q6_PACKED_SCALES_PER_ROW).should be_true

        GDPSlim::Q6_SCALE_BYTES_PER_BLOCK.times do |scale|
          gdp_slim_simd_pair_scale(packed_row, block, scale).should eq(
            source[row * GDPSlim::Q6_NATIVE_ROW_BYTES + block * GDPSlim::Q6_BLOCK_BYTES +
                   GDPSlim::Q6_CODE_BYTES_PER_BLOCK + scale])
        end
      end
    end

    omitted_seen.all? { |seen| seen }.should be_true
    # One two-block pair reads the 30 retained bytes as 15 aligned halfwords.
    ((GDPSlim::Q6_BLOCKS_PER_ROW // 2) * 15 * 2).should eq(GDPSlim::Q6_PACKED_SCALES_PER_ROW)
  end

  it "rejects a Q6_K matrix without one -128 scale in every block before writing" do
    source = gdp_slim_fixture(2)
    native = GDPSlim::Q6_NATIVE_ROW_BYTES + 7 * GDPSlim::Q6_BLOCK_BYTES
    GDPSlim::Q6_SCALE_BYTES_PER_BLOCK.times do |i|
      source[native + GDPSlim::Q6_CODE_BYTES_PER_BLOCK + i] = i.to_u8
    end
    packed = Bytes.new(2 * GDPSlim::Q6_ROW_BYTES, 0xa5_u8)

    expect_raises(GDPSlim::NeedsWide) do
      GDPSlim.pack_q6_k_matrix!(source, 2, packed)
    end
    packed.all? { |byte| byte == 0xa5_u8 }.should be_true
  end

  it "rejects overlapping, read-only, and incorrectly sized buffers before writing" do
    source = gdp_slim_fixture(1)
    backing = Bytes.new(GDPSlim::Q6_NATIVE_ROW_BYTES + 32)
    backing[16, source.size].copy_from(source)
    expected = backing.dup

    expect_raises(ArgumentError, /overlap/i) do
      GDPSlim.pack_q6_k_matrix!(backing[16, source.size], 1,
        backing[0, GDPSlim::Q6_ROW_BYTES])
    end
    backing.should eq(expected)

    readonly = Bytes.new(backing.to_unsafe, GDPSlim::Q6_ROW_BYTES, read_only: true)
    expect_raises(ArgumentError, /read-only/i) do
      GDPSlim.pack_q6_k_matrix!(source, 1, readonly)
    end
    expect_raises(ArgumentError) do
      GDPSlim.pack_q6_k_matrix!(source, 1, Bytes.new(GDPSlim::Q6_ROW_BYTES - 1))
    end
    expect_raises(ArgumentError) do
      GDPSlim.pack_q6_k_matrix!(source[0, source.size - 1], 1, Bytes.new(GDPSlim::Q6_ROW_BYTES))
    end
    backing.should eq(expected)
  end
end
