require "spec"
require "../src/ml/models/dory2/metal/q4_short"

private alias Q4Short = ML::Dory2::Metal::Q4Short

private def q4_short_read_u16(bytes : Bytes, offset : Int32) : UInt16
  bytes[offset].to_u16 | (bytes[offset + 1].to_u16 << 8)
end

private def q4_short_write_u16(bytes : Bytes, offset : Int32, value : UInt16) : Nil
  bytes[offset] = (value & 0xff_u16).to_u8
  bytes[offset + 1] = (value >> 8).to_u8
end

private def q4_short_test_half(exponent : Int32, fraction : Int32) : UInt16
  ((exponent << 10) | fraction).to_u16
end

private def q4_short_write_descriptors(bytes : Bytes, offset : Int32,
                                       scale : Array(UInt8), minimum : Array(UInt8)) : Nil
  4.times do |i|
    bytes[offset + i] = (scale[i] | ((scale[i + 4] >> 4) << 6)).to_u8
    bytes[offset + 4 + i] = (minimum[i] | ((minimum[i + 4] >> 4) << 6)).to_u8
    bytes[offset + 8 + i] = ((scale[i + 4] & 0x0f_u8) | ((minimum[i + 4] & 0x0f_u8) << 4)).to_u8
  end
end

private def q4_short_read_descriptors(bytes : Bytes, offset : Int32) : {Array(UInt8), Array(UInt8)}
  scale = Array(UInt8).new(8, 0_u8)
  minimum = Array(UInt8).new(8, 0_u8)
  4.times do |i|
    scale[i] = bytes[offset + i] & 63_u8
    minimum[i] = bytes[offset + 4 + i] & 63_u8
    scale[i + 4] = (bytes[offset + 8 + i] & 0x0f_u8) | ((bytes[offset + i] >> 6) << 4)
    minimum[i + 4] = (bytes[offset + 8 + i] >> 4) | ((bytes[offset + 4 + i] >> 6) << 4)
  end
  {scale, minimum}
end

private def q4_short_fixture(rows : Int32) : Bytes
  source = Bytes.new(rows * 1728)
  bases = [{0, 3}, {2, 0}, {8, 7}]
  rows.times do |row|
    base_d, base_min = bases[row]
    12.times do |block|
      native = row * 1728 + block * 144
      d = q4_short_test_half(base_d + block % 8, (row * 103 + block * 31 + 9) % 1024)
      minimum = q4_short_test_half(base_min + block % 8, (row * 59 + block * 43 + 13) % 1024)
      if row == 0 && block == 0
        d = 0_u16
      elsif row == 0 && block == 1
        d = 0x0007_u16
      end
      q4_short_write_u16(source, native, d)
      q4_short_write_u16(source, native + 2, minimum)

      if row == 1
        q4_short_write_descriptors(source, native + 4, Array(UInt8).new(8, 0_u8), Array(UInt8).new(8, 0_u8))
      else
        scale = Array(UInt8).new(8) { |i| ((row * 11 + block * 7 + i * 3) % 63).to_u8 }
        minimum_codes = Array(UInt8).new(8) { |i| ((row * 5 + block * 13 + i * 9) % 63).to_u8 }
        scale[7] = 63_u8
        minimum_codes[5] = 63_u8
        q4_short_write_descriptors(source, native + 4, scale, minimum_codes)
      end

      128.times do |i|
        source[native + 16 + i] = ((row * 31 + block * 17 + i * 23) & 0xff).to_u8
      end
    end
  end
  source
end

private def q4_short_read_packed_vector(row : Bytes, vector : Int32) : Array(UInt8)
  bit = vector * 45
  byte = bit // 8
  shift = bit % 8
  count = (shift + 45 + 7) // 8
  window = 0_u64
  count.times do |i|
    window |= row[1536 + byte + i].to_u64 << (8 * i)
  end
  packed = window >> shift
  index = (packed & 7_u64).to_i
  values = Array(UInt8).new(8, 0_u8)
  field = 0
  8.times do |i|
    next if i == index
    values[i] = ((packed >> (3 + field * 6)) & 63_u64).to_u8
    field += 1
  end
  if index == 7 && values[0] == 63_u8 && values[1..].all?(&.zero?)
    return Array(UInt8).new(8, 0_u8)
  end
  values[index] = 63_u8
  values
end

private def q4_short_read_pair(row : Bytes, block : Int32) : {UInt16, UInt16}
  bit = block * 26
  offset = 1671 + bit // 8
  shift = bit % 8
  window = row[offset].to_u32 |
           (row[offset + 1].to_u32 << 8) |
           (row[offset + 2].to_u32 << 16) |
           (row[offset + 3].to_u32 << 24)
  packed = window >> shift
  d_code = packed & 0x1fff_u32
  minimum_code = (packed >> 13) & 0x1fff_u32
  bases = row[1710]
  d_half = ((((bases & 0x0f_u8).to_u32 + (d_code >> 10)) << 10) | (d_code & 0x03ff_u32)).to_u16
  min_half = ((((bases >> 4).to_u32 + (minimum_code >> 10)) << 10) | (minimum_code & 0x03ff_u32)).to_u16
  {d_half, min_half}
end

describe Q4Short do
  it "packs each exact Q4_K row to 1712 bytes and reconstructs codes, descriptors and scales" do
    rows = 3
    source = q4_short_fixture(rows)
    packed = Bytes.new(rows * Q4Short::ROW_BYTES, 0xa5_u8)
    Q4Short.pack!(source, packed)

    Q4Short::ROW_BYTES.should eq(1712)
    (Q4Short::ROW_BYTES % 16).should eq(0)
    (rows * 1728 - packed.size).should eq(rows * 16)
    rows.times do |row|
      packed_row = packed[row * Q4Short::ROW_BYTES, Q4Short::ROW_BYTES]
      12.times do |block|
        native = row * 1728 + block * 144
        d, minimum = q4_short_read_pair(packed_row, block)
        d.should eq(q4_short_read_u16(source, native))
        minimum.should eq(q4_short_read_u16(source, native + 2))
        scales, minima = q4_short_read_descriptors(source, native + 4)
        q4_short_read_packed_vector(packed_row, block * 2).should eq(scales)
        q4_short_read_packed_vector(packed_row, block * 2 + 1).should eq(minima)
        128.times do |i|
          packed_row[block * 128 + i].should eq(source[native + 16 + i])
        end
      end
      packed_row[1711].should eq(0_u8)
    end
  end

  it "rejects unsupported exponent and descriptor inputs before publishing bytes" do
    original = q4_short_fixture(3)
    mutations = [
      {0, 0x8001_u16},
      {0, 0x7c00_u16},
      {11 * 144, q4_short_test_half(8, 3)},
    ]
    mutations.each do |(target, bits)|
      source = original.dup
      q4_short_write_u16(source, target, bits)
      packed = Bytes.new(3 * Q4Short::ROW_BYTES, 0xa5_u8)
      expect_raises(Q4Short::NeedsWide) { Q4Short.pack!(source, packed) }
      packed.all? { |byte| byte == 0xa5_u8 }.should be_true
    end

    source = original.dup
    bad_scale = Array(UInt8).new(8, 1_u8)
    bad_minimum = Array(UInt8).new(8, 2_u8)
    q4_short_write_descriptors(source, 4, bad_scale, bad_minimum)
    packed = Bytes.new(3 * Q4Short::ROW_BYTES, 0xa5_u8)
    expect_raises(Q4Short::NeedsWide) { Q4Short.pack!(source, packed) }
    packed.all? { |byte| byte == 0xa5_u8 }.should be_true
  end

  it "rejects invalid extents, read-only output and overlapping buffers" do
    source = q4_short_fixture(1)
    expect_raises(ArgumentError) { Q4Short.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { Q4Short.pack!(source, Bytes.new(Q4Short::ROW_BYTES - 1)) }

    backing = Bytes.new(source.size + Q4Short::ROW_BYTES + 32)
    backing[16, source.size].copy_from(source)
    expected = backing.dup
    expect_raises(ArgumentError, /overlap/i) do
      Q4Short.pack!(backing[16, source.size], backing[16, Q4Short::ROW_BYTES])
    end
    backing.should eq(expected)
    readonly = Bytes.new(backing.to_unsafe, Q4Short::ROW_BYTES, read_only: true)
    expect_raises(ArgumentError, /read-only/i) { Q4Short.pack!(source, readonly) }
    backing.should eq(expected)
  end
end
