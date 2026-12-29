require "spec"
require "../src/ml/models/dory2/metal/q4_direct"

private alias Q4Direct = ML::Dory2::Metal::Q4Direct

private def q4_direct_read_u16(bytes : Bytes, offset : Int32) : UInt16
  bytes[offset].to_u16 | (bytes[offset + 1].to_u16 << 8)
end

private def q4_direct_write_u16(bytes : Bytes, offset : Int32, value : UInt16) : Nil
  bytes[offset] = value.to_u8
  bytes[offset + 1] = (value >> 8).to_u8
end

private def q4_direct_fixture(rows : Int32) : Bytes
  Bytes.new(rows * 1728) do |i|
    ((i * 73 + i // 11 * 13 + 0x5b) & 255).to_u8
  end
end

# Test-side inverse, expressed in native block order rather than the packer's
# wave/lane loops. The descriptor inverse follows the Q4_K 6-bit bit layout.
private def q4_direct_inverse(packed : Bytes) : Bytes
  rows = packed.size // Q4Direct::ROW_BYTES
  native = Bytes.new(rows * 1728)
  rows.times do |row|
    packed_row = row * Q4Direct::ROW_BYTES
    native_row = row * 1728
    12.times do |block|
      native_block = native_row + block * 144
      packed[packed_row + 1536 + block * 4, 4].each_with_index do |byte, i|
        native[native_block + i] = byte
      end

      scales = Array(UInt8).new(8, 0_u8)
      minima = Array(UInt8).new(8, 0_u8)
      2.times do |iq|
        desc = packed_row + 1584 + block * 16 + iq * 8
        i = iq * 2
        scales[i] = packed[desc]
        scales[i + 1] = packed[desc + 1]
        minima[i] = packed[desc + 2]
        minima[i + 1] = packed[desc + 3]
        scales[i + 4] = packed[desc + 4]
        scales[i + 5] = packed[desc + 5]
        minima[i + 4] = packed[desc + 6]
        minima[i + 5] = packed[desc + 7]
      end
      4.times do |i|
        native[native_block + 4 + i] = scales[i] | ((scales[i + 4] >> 4) << 6)
        native[native_block + 8 + i] = minima[i] | ((minima[i + 4] >> 4) << 6)
        native[native_block + 12 + i] = (scales[i + 4] & 0x0f_u8) |
                                        ((minima[i + 4] & 0x0f_u8) << 4)
      end
    end

    3.times do |wave|
      32.times do |lane|
        block = 4 * wave + lane // 8
        segment = lane % 8
        code = packed_row + wave * 512 + lane * 16
        native_code = native_row + block * 144 + 16 + segment * 8
        8.times do |i|
          native[native_code + i] = packed[code + i]
          native[native_code + 64 + i] = packed[code + 8 + i]
        end
      end
    end
  end
  native
end

private def q4_direct_descriptor_values(source : Bytes, block_offset : Int32) : {Array(UInt8), Array(UInt8)}
  scales = Array(UInt8).new(8, 0_u8)
  minima = Array(UInt8).new(8, 0_u8)
  4.times do |i|
    scales[i] = source[block_offset + 4 + i] & 63_u8
    minima[i] = source[block_offset + 8 + i] & 63_u8
    scales[i + 4] = (source[block_offset + 12 + i] & 0x0f_u8) |
                    ((source[block_offset + 4 + i] >> 6) << 4)
    minima[i + 4] = (source[block_offset + 12 + i] >> 4) |
                    ((source[block_offset + 8 + i] >> 6) << 4)
  end
  {scales, minima}
end

describe Q4Direct do
  it "packs every code chunk and directly addressed scale/minimum pair, with exact reconstruction" do
    rows = 3
    source = q4_direct_fixture(rows)
    packed = Bytes.new(rows * Q4Direct::ROW_BYTES, 0xa5_u8)
    Q4Direct.pack!(source, packed).should be_nil

    Q4Direct::ROW_BYTES.should eq(1776)
    (Q4Direct::ROW_BYTES % 16).should eq(0)
    rows.times do |row|
      packed_row = row * Q4Direct::ROW_BYTES
      native_row = row * 1728
      3.times do |wave|
        32.times do |lane|
          block = 4 * wave + lane // 8
          segment = lane % 8
          code = packed_row + wave * 512 + lane * 16
          native_code = native_row + block * 144 + 16 + segment * 8
          8.times do |i|
            packed[code + i].should eq(source[native_code + i])
            packed[code + 8 + i].should eq(source[native_code + 64 + i])
          end
        end
      end

      12.times do |block|
        native_block = native_row + block * 144
        dh = packed_row + 1536 + block * 4
        4.times { |i| packed[dh + i].should eq(source[native_block + i]) }
        scales, minima = q4_direct_descriptor_values(source, native_block)
        2.times do |iq|
          offset = packed_row + 1584 + block * 16 + iq * 8
          i = iq * 2
          packed[offset].should eq(scales[i])
          packed[offset + 1].should eq(scales[i + 1])
          packed[offset + 2].should eq(minima[i])
          packed[offset + 3].should eq(minima[i + 1])
          packed[offset + 4].should eq(scales[i + 4])
          packed[offset + 5].should eq(scales[i + 5])
          packed[offset + 6].should eq(minima[i + 4])
          packed[offset + 7].should eq(minima[i + 5])
        end
      end
    end
    q4_direct_inverse(packed).should eq(source)
  end

  it "accepts unaligned disjoint slices, preserves source and respects canaries" do
    source_size = 2 * 1728
    target_size = 2 * Q4Direct::ROW_BYTES
    source_storage = Bytes.new(source_size + 19, 0x36_u8)
    source_size.times { |i| source_storage[i + 7] = ((i * 53 + i // 7) & 255).to_u8 }
    original = source_storage.dup
    target_storage = Bytes.new(target_size + 23, 0xc9_u8)
    source = Bytes.new(source_storage.to_unsafe + 7, source_size, read_only: true)
    target = target_storage[11, target_size]

    Q4Direct.pack!(source, target)

    source_storage.should eq(original)
    q4_direct_inverse(target).should eq(source)
    target_storage[0, 11].all? { |b| b == 0xc9_u8 }.should be_true
    target_storage[11 + target_size, 12].all? { |b| b == 0xc9_u8 }.should be_true
  end

  it "rejects invalid extents, read-only targets and overlap before writing" do
    expect_raises(ArgumentError, /size/i) { Q4Direct.pack!(Bytes.empty, Bytes.empty) }
    [[1727, 1776], [1728, 1775], [1728, 1777], [3456, 1776], [3456, 3553]].each do |(src_size, dst_size)|
      source = Bytes.new(src_size, 0x3c_u8)
      target = Bytes.new(dst_size, 0xa5_u8)
      expect_raises(ArgumentError, /size/i) { Q4Direct.pack!(source, target) }
      target.all? { |b| b == 0xa5_u8 }.should be_true
    end

    backing = Bytes.new(1776 + 1728 + 8, 0x5a_u8)
    original = backing.dup
    expect_raises(ArgumentError, /overlap/i) do
      Q4Direct.pack!(backing[0, 1728], backing[1, 1776])
    end
    backing.should eq(original)
    expect_raises(ArgumentError, /overlap/i) do
      Q4Direct.pack!(backing[1, 1728], backing[0, 1776])
    end
    backing.should eq(original)

    readonly = Bytes.new(backing.to_unsafe, Q4Direct::ROW_BYTES, read_only: true)
    expect_raises(ArgumentError, /read.only/i) { Q4Direct.pack!(q4_direct_fixture(1), readonly) }
    backing.should eq(original)
  end
end
