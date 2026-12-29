require "spec"
require "../src/ml/models/dory2/metal/q4_fixed"

private alias Q4Fixed = ML::Dory2::Metal::Q4Fixed

private def q4_fixed_read_u24(bytes : Bytes, offset : Int32) : UInt32
  bytes[offset].to_u32 | (bytes[offset + 1].to_u32 << 8) | (bytes[offset + 2].to_u32 << 16)
end

private def q4_fixed_native_descriptors(bytes : Bytes, offset : Int32) : {Array(UInt8), Array(UInt8)}
  scale = Array(UInt8).new(8, 0_u8)
  minimum = Array(UInt8).new(8, 0_u8)
  4.times do |i|
    scale_lo = bytes[offset + i]
    minimum_lo = bytes[offset + 4 + i]
    high_nibbles = bytes[offset + 8 + i]
    scale[i] = scale_lo & 63_u8
    minimum[i] = minimum_lo & 63_u8
    scale[i + 4] = (high_nibbles & 15_u8) | ((scale_lo >> 6) << 4)
    minimum[i + 4] = (high_nibbles >> 4) | ((minimum_lo >> 6) << 4)
  end
  {scale, minimum}
end

private def q4_fixed_restore_native_descriptors(bytes : Bytes, offset : Int32,
                                                scale : Array(UInt8), minimum : Array(UInt8)) : Nil
  4.times do |i|
    bytes[offset + i] = (scale[i] & 63_u8) | ((scale[i + 4] >> 4) << 6)
    bytes[offset + 4 + i] = (minimum[i] & 63_u8) | ((minimum[i + 4] >> 4) << 6)
    bytes[offset + 8 + i] = (scale[i + 4] & 15_u8) | ((minimum[i + 4] & 15_u8) << 4)
  end
end

# This inverse walks native blocks and wave lanes independently of pack!'s
# three-wave loop, then rebuilds the native six-bit Q4_K descriptor bytes.
private def q4_fixed_inverse(packed : Bytes) : Bytes
  native = Bytes.new(packed.size)
  (packed.size // Q4Fixed::ROW_BYTES).times do |row|
    packed_row = row * Q4Fixed::ROW_BYTES
    native_row = row * Q4Fixed::NATIVE_ROW_BYTES
    12.times do |block|
      native_block = native_row + block * 144
      packed_header = packed_row + Q4Fixed::CODES_ROW_BYTES + block * 4
      4.times { |i| native[native_block + i] = packed[packed_header + i] }

      scale = Array(UInt8).new(8, 0_u8)
      minimum = Array(UInt8).new(8, 0_u8)
      2.times do |iq|
        metadata = packed_row + Q4Fixed::DESCRIPTORS_OFFSET + block * 12 + iq * 6
        scale_word = q4_fixed_read_u24(packed, metadata)
        minimum_word = q4_fixed_read_u24(packed, metadata + 3)
        first = iq * 2
        scale[first] = (scale_word & 63_u32).to_u8
        scale[first + 1] = ((scale_word >> 6) & 63_u32).to_u8
        scale[first + 4] = ((scale_word >> 12) & 63_u32).to_u8
        scale[first + 5] = ((scale_word >> 18) & 63_u32).to_u8
        minimum[first] = (minimum_word & 63_u32).to_u8
        minimum[first + 1] = ((minimum_word >> 6) & 63_u32).to_u8
        minimum[first + 4] = ((minimum_word >> 12) & 63_u32).to_u8
        minimum[first + 5] = ((minimum_word >> 18) & 63_u32).to_u8
      end
      q4_fixed_restore_native_descriptors(native, native_block + 4, scale, minimum)

      wave = block // 4
      block_in_wave = block % 4
      8.times do |segment|
        source_segment = packed_row + wave * 512 + (block_in_wave * 8 + segment) * 16
        8.times do |byte|
          native[native_block + 16 + segment * 8 + byte] = packed[source_segment + byte]
          native[native_block + 16 + 64 + segment * 8 + byte] = packed[source_segment + 8 + byte]
        end
      end
    end
  end
  native
end

private def q4_fixed_fixture(rows : Int32) : Bytes
  Bytes.new(rows * 1728) do |i|
    ((i * 73 + i // 11 * 29 + i // 257 * 47 + 193) & 255).to_u8
  end
end

describe Q4Fixed do
  it "preserves every code and metadata bit in multiple exact-size rows" do
    Q4Fixed::ROW_BYTES.should eq(1728)
    Q4Fixed::NATIVE_ROW_BYTES.should eq(1728)
    (Q4Fixed::CODES_ROW_BYTES + 48 + 144).should eq(Q4Fixed::ROW_BYTES)
    last_iq = Q4Fixed::DESCRIPTORS_OFFSET + 11 * 12 + 6
    (last_iq + 3).should eq(Q4Fixed::ROW_BYTES - 3)
    (last_iq + 5).should eq(Q4Fixed::ROW_BYTES - 1)

    source = q4_fixed_fixture(3)
    packed = Bytes.new(source.size, 0xa5_u8)
    original = source.dup
    Q4Fixed.pack!(source, packed).should be_nil
    source.should eq(original)
    q4_fixed_inverse(packed).should eq(source)

    3.times do |row|
      packed_row = packed[row * Q4Fixed::ROW_BYTES, Q4Fixed::ROW_BYTES]
      12.times do |block|
        record = Q4Fixed::DESCRIPTORS_OFFSET + block * 12
        2.times do |iq|
          scale, minimum = q4_fixed_native_descriptors(source, row * 1728 + block * 144 + 4)
          meta = record + iq * 6
          first = iq * 2
          q4_fixed_read_u24(packed_row, meta).should eq(
            scale[first].to_u32 | (scale[first + 1].to_u32 << 6) |
            (scale[first + 4].to_u32 << 12) | (scale[first + 5].to_u32 << 18))
          q4_fixed_read_u24(packed_row, meta + 3).should eq(
            minimum[first].to_u32 | (minimum[first + 1].to_u32 << 6) |
            (minimum[first + 4].to_u32 << 12) | (minimum[first + 5].to_u32 << 18))
        end
      end
    end
  end

  it "detects damage independently in code, d/min and packed descriptors" do
    source = q4_fixed_fixture(1)
    packed = Bytes.new(Q4Fixed::ROW_BYTES, 0_u8)
    Q4Fixed.pack!(source, packed)
    [0, Q4Fixed::CODES_ROW_BYTES, Q4Fixed::DESCRIPTORS_OFFSET + 143].each do |offset|
      damaged = packed.dup
      damaged[offset] ^= 1_u8
      q4_fixed_inverse(damaged).should_not eq(source)
    end
  end

  it "supports unaligned slices and preserves source and destination canaries" do
    size = 2 * Q4Fixed::ROW_BYTES
    source_storage = Bytes.new(size + 19, 0x36_u8)
    size.times { |i| source_storage[i + 7] = ((i * 53 + i // 7) & 255).to_u8 }
    original = source_storage.dup
    target_storage = Bytes.new(size + 23, 0xc9_u8)
    source = Bytes.new(source_storage.to_unsafe + 7, size, read_only: true)
    target = target_storage[11, size]

    Q4Fixed.pack!(source, target)

    source_storage.should eq(original)
    q4_fixed_inverse(target).should eq(source)
    target_storage[0, 11].all? { |b| b == 0xc9_u8 }.should be_true
    target_storage[11 + size, 12].all? { |b| b == 0xc9_u8 }.should be_true
  end

  it "rejects invalid sizes, read-only destinations and overlapping buffers before writing" do
    expect_raises(ArgumentError, /size/i) { Q4Fixed.pack!(Bytes.empty, Bytes.empty) }
    [1, 1727, 1729, 3455].each do |size|
      target = Bytes.new(size, 0xa5_u8)
      expect_raises(ArgumentError, /size/i) { Q4Fixed.pack!(Bytes.new(size, 0x3c_u8), target) }
      target.all? { |b| b == 0xa5_u8 }.should be_true
    end
    [1727, 1729, 3456].each do |target_size|
      target = Bytes.new(target_size, 0xa5_u8)
      expect_raises(ArgumentError, /size/i) { Q4Fixed.pack!(Bytes.new(1728, 0x3c_u8), target) }
      target.all? { |b| b == 0xa5_u8 }.should be_true
    end

    backing = Bytes.new(2 * Q4Fixed::ROW_BYTES + 2, 0x5a_u8)
    original = backing.dup
    [{0, 0}, {0, 1}, {1, 0}, {0, 1727}, {1727, 0}].each do |(src_offset, dst_offset)|
      expect_raises(ArgumentError, /overlap/i) do
        Q4Fixed.pack!(backing[src_offset, 1728], backing[dst_offset, 1728])
      end
      backing.should eq(original)
    end
    readonly = Bytes.new(backing.to_unsafe, Q4Fixed::ROW_BYTES, read_only: true)
    expect_raises(ArgumentError, /read.only/i) { Q4Fixed.pack!(Bytes.new(1728), readonly) }
    backing.should eq(original)
  end
end
