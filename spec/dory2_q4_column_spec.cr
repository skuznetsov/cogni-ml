require "spec"
require "../src/ml/models/dory2/metal/q4_column"

private alias Q4Column = ML::Dory2::Metal::Q4Column

private def q4_column_read_u16(bytes : Bytes, offset : Int32) : UInt16
  bytes[offset].to_u16 | (bytes[offset + 1].to_u16 << 8)
end

private def q4_column_read_u32(bytes : Bytes, offset : Int32) : UInt32
  bytes[offset].to_u32 |
    (bytes[offset + 1].to_u32 << 8) |
    (bytes[offset + 2].to_u32 << 16) |
    (bytes[offset + 3].to_u32 << 24)
end

private def q4_column_write_u16(bytes : Bytes, offset : Int32, value : UInt16) : Nil
  bytes[offset] = (value & 0xff_u16).to_u8
  bytes[offset + 1] = (value >> 8).to_u8
end

# Independent inverse: walk native block/segment positions and unpack the
# per-block low values and per-wave high fields, rather than mirroring pack!'s
# wave-major code and metadata loops.
private def q4_column_inverse(packed : Bytes) : Bytes
  rows = packed.size // Q4Column::ROW_BYTES
  native = Bytes.new(rows * Q4Column::NATIVE_ROW_BYTES)
  rows.times do |row|
    pair = row // 2
    row_in_pair = row % 2
    pair_offset = pair * Q4Column::PAIR_BYTES
    code_offset = pair_offset + row_in_pair * Q4Column::CODES_ROW_BYTES
    metadata_offset = pair_offset + Q4Column::CODES_PAIR_BYTES + row_in_pair * Q4Column::METADATA_ROW_BYTES
    native_row = row * Q4Column::NATIVE_ROW_BYTES

    12.times do |block|
      wave = block // 4
      ix = block % 4
      native_block = native_row + block * 144
      low = q4_column_read_u16(packed, metadata_offset + block * 2)
      high_word = q4_column_read_u32(packed, metadata_offset + 24 + ix * 4)
      field = (high_word >> (wave * 10)) & 0x3ff_u32
      d = (low & 0xff_u16) | (((field & 0x1f_u32).to_u16) << 8)
      biased = (low >> 8) | ((((field >> 5) & 0x1f_u32).to_u16) << 8)
      dmin = (d.to_i32 + biased.to_i32 - 4096).to_u16
      q4_column_write_u16(native, native_block, d)
      q4_column_write_u16(native, native_block + 2, dmin)

      descriptor = metadata_offset + 40 + block * 12
      12.times { |i| native[native_block + 4 + i] = packed[descriptor + i] }

      8.times do |segment|
        lane = ix * 8 + segment
        packed_lane = code_offset + wave * 512 + lane * 16
        8.times do |byte|
          native[native_block + 16 + segment * 8 + byte] = packed[packed_lane + byte]
          native[native_block + 80 + segment * 8 + byte] = packed[packed_lane + 8 + byte]
        end
      end
    end
  end
  native
end

private def q4_column_fixture(rows : Int32) : Bytes
  choices = [
    {4096_u16, 0_u16},    # biased 0
    {4096_u16, 8191_u16}, # biased 8191
    {0_u16, 0_u16},       # biased 4096
    {8191_u16, 8191_u16},
    {8191_u16, 4095_u16},  # biased 0
    {8191_u16, 12286_u16}, # biased 8191, d_min exceeds 13 bits
    {1_u16, 0_u16},
    {4095_u16, 4095_u16},
  ]
  native = Bytes.new(rows * Q4Column::NATIVE_ROW_BYTES, 0_u8)
  rows.times do |row|
    12.times do |block|
      offset = row * Q4Column::NATIVE_ROW_BYTES + block * 144
      d, dmin = choices[(row * 3 + block * 5) % choices.size]
      q4_column_write_u16(native, offset, d)
      q4_column_write_u16(native, offset + 2, dmin)
      12.times do |i|
        native[offset + 4 + i] = ((row * 67 + block * 23 + i * 41 + 0x93) & 0xff).to_u8
      end
      128.times do |i|
        native[offset + 16 + i] = ((row * 31 + block * 59 + i * 17 + i // 7) & 0xff).to_u8
      end
    end
  end
  native
end

describe Q4Column do
  it "packs paired rows losslessly with the documented 1720-byte layout" do
    Q4Column::NATIVE_ROW_BYTES.should eq(1728)
    Q4Column::ROW_BYTES.should eq(1720)
    Q4Column::CODES_ROW_BYTES.should eq(1536)
    Q4Column::CODES_PAIR_BYTES.should eq(3072)
    Q4Column::METADATA_ROW_BYTES.should eq(184)
    Q4Column::PAIR_BYTES.should eq(3440)

    source = q4_column_fixture(4)
    original = source.dup
    packed = Bytes.new(2 * Q4Column::PAIR_BYTES, 0xa5_u8)
    Q4Column.pack!(source, packed).should be_nil

    source.should eq(original)
    q4_column_inverse(packed).should eq(source)

    2.times do |pair|
      pair_offset = pair * Q4Column::PAIR_BYTES
      2.times do |row_in_pair|
        metadata = pair_offset + Q4Column::CODES_PAIR_BYTES + row_in_pair * Q4Column::METADATA_ROW_BYTES
        12.times do |block|
          native_block = (pair * 2 + row_in_pair) * Q4Column::NATIVE_ROW_BYTES + block * 144
          d = q4_column_read_u16(source, native_block)
          dmin = q4_column_read_u16(source, native_block + 2)
          biased = dmin.to_i32 - d.to_i32 + 4096
          low = q4_column_read_u16(packed, metadata + block * 2)
          low.should eq((d & 0xff_u16) | ((biased.to_u16 & 0xff_u16) << 8))

          wave = block // 4
          ix = block % 4
          high_word = q4_column_read_u32(packed, metadata + 24 + ix * 4)
          field = (high_word >> (10 * wave)) & 0x3ff_u32
          field.should eq((d.to_u32 >> 8) | ((biased.to_u32 >> 8) << 5))
          (high_word >> 30).should eq(0_u32)

          descriptor = metadata + 40 + block * 12
          12.times { |i| packed[descriptor + i].should eq(source[native_block + 4 + i]) }
        end
      end
    end
  end

  it "preserves unaligned slices and surrounding canaries" do
    source_size = 4 * Q4Column::NATIVE_ROW_BYTES
    target_size = 2 * Q4Column::PAIR_BYTES
    source_storage = Bytes.new(source_size + 19, 0x36_u8)
    fixture = q4_column_fixture(4)
    source_size.times { |i| source_storage[i + 7] = fixture[i] }
    original = source_storage.dup
    target_storage = Bytes.new(target_size + 23, 0xc9_u8)
    source = Bytes.new(source_storage.to_unsafe + 7, source_size, read_only: true)
    target = target_storage[11, target_size]

    Q4Column.pack!(source, target)

    source_storage.should eq(original)
    q4_column_inverse(target).should eq(fixture)
    target_storage[0, 11].all? { |b| b == 0xc9_u8 }.should be_true
    target_storage[11 + target_size, 12].all? { |b| b == 0xc9_u8 }.should be_true
  end

  it "rejects unsupported headers before writing any destination bytes" do
    invalid_headers = [
      {0x2000_u16, 0_u16},    # d exceeds 13 bits
      {0x8000_u16, 0_u16},    # negative zero d
      {0x7c00_u16, 0_u16},    # infinite d
      {0x7e00_u16, 0_u16},    # NaN d
      {4096_u16, 0x8000_u16}, # negative zero d_min
      {4096_u16, 0xfc00_u16}, # negative infinity d_min
      {4096_u16, 0x7c00_u16}, # infinite d_min
      {4096_u16, 0x7e00_u16}, # NaN d_min
      {0_u16, 8191_u16},      # biased value exceeds 13 bits
      {8191_u16, 0_u16},      # biased value is negative
    ]
    invalid_headers.each do |(d, dmin)|
      source = q4_column_fixture(4)
      late_block = 3 * Q4Column::NATIVE_ROW_BYTES + 11 * 144
      q4_column_write_u16(source, late_block, d)
      q4_column_write_u16(source, late_block + 2, dmin)
      target = Bytes.new(2 * Q4Column::PAIR_BYTES, 0xa5_u8)
      original_target = target.dup
      expect_raises(ArgumentError, /header|half|represent/i) { Q4Column.pack!(source, target) }
      target.should eq(original_target)
    end
  end

  it "rejects odd, empty or mismatched extents before writing" do
    target = Bytes.new(Q4Column::PAIR_BYTES, 0xa5_u8)
    expect_raises(ArgumentError, /size/i) { Q4Column.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError, /size/i) { Q4Column.pack!(Bytes.new(3 * 1728), Bytes.empty) }
    [1, 3455, 3457, 2 * 3456 - 1].each do |size|
      source = Bytes.new(size, 0x3c_u8)
      expect_raises(ArgumentError, /size/i) { Q4Column.pack!(source, target) }
      target.all? { |b| b == 0xa5_u8 }.should be_true
    end
    [Q4Column::PAIR_BYTES - 1, Q4Column::PAIR_BYTES + 1, 2 * Q4Column::PAIR_BYTES].each do |size|
      destination = Bytes.new(size, 0xa5_u8)
      expect_raises(ArgumentError, /size/i) do
        Q4Column.pack!(Bytes.new(Q4Column::NATIVE_PAIR_BYTES, 0_u8), destination)
      end
      destination.all? { |b| b == 0xa5_u8 }.should be_true
    end
  end

  it "rejects read-only and overlapping destinations without mutation" do
    backing = Bytes.new(Q4Column::NATIVE_PAIR_BYTES + Q4Column::PAIR_BYTES + 4, 0x5a_u8)
    original = backing.dup
    [{1, 2}, {2, 1}, {0, 0}, {0, 1}].each do |(source_offset, target_offset)|
      expect_raises(ArgumentError, /overlap/i) do
        Q4Column.pack!(backing[source_offset, Q4Column::NATIVE_PAIR_BYTES], backing[target_offset, Q4Column::PAIR_BYTES])
      end
      backing.should eq(original)
    end
    readonly = Bytes.new(backing.to_unsafe, Q4Column::PAIR_BYTES, read_only: true)
    expect_raises(ArgumentError, /read.only/i) do
      Q4Column.pack!(Bytes.new(Q4Column::NATIVE_PAIR_BYTES, 0_u8), readonly)
    end
    backing.should eq(original)
  end
end
