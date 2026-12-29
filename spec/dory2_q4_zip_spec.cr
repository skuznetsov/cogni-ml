require "spec"
require "../src/ml/models/dory2/metal/q4_zip"

private alias Q4Zip = ML::Dory2::Metal::Q4Zip

# Map a native byte to its location in the pair, independently of the
# packer's wave/lane traversal.
private def q4_zip_destination(row_in_pair : Int32, native_offset : Int32) : Int32
  block = native_offset // 144
  within = native_offset % 144
  wave = block // 4
  ix = block % 4
  base = wave * 1152
  return base + 1024 + (row_in_pair * 4 + ix) * 16 + within if within < 16

  payload = within - 16
  half = payload // 64
  lane = ix * 8 + (payload % 64) // 8
  base + half * 512 + lane * 16 + row_in_pair * 8 + payload % 8
end

private def q4_zip_inverse(packed : Bytes) : Bytes
  native = Bytes.new(packed.size)
  (packed.size // 3456).times do |pair|
    2.times do |row|
      1728.times do |i|
        native[pair * 3456 + row * 1728 + i] = packed[pair * 3456 + q4_zip_destination(row, i)]
      end
    end
  end
  native
end

describe Q4Zip do
  it "permutes every byte of multiple pairs and reconstructs native data" do
    Q4Zip::ROW_BYTES.should eq(1728)
    Q4Zip::PAIR_BYTES.should eq(3456)
    destinations = Array(Bool).new(3456, false)
    2.times do |row|
      1728.times do |i|
        dest = q4_zip_destination(row, i)
        (0...3456).includes?(dest).should be_true
        destinations[dest].should be_false
        destinations[dest] = true
      end
    end
    destinations.all?.should be_true

    # Two byte planes distinguish every position across both pairs.
    2.times do |plane|
      source = Bytes.new(2 * 3456) { |i| ((i >> (plane * 8)) & 255).to_u8 }
      packed = Bytes.new(source.size, 0xa5_u8)
      Q4Zip.pack!(source, packed).should be_nil
      2.times do |pair|
        2.times do |row|
          1728.times do |i|
            packed[pair * 3456 + q4_zip_destination(row, i)].should eq(source[pair * 3456 + row * 1728 + i])
          end
        end
      end
      q4_zip_inverse(packed).should eq(source)
    end
  end

  it "preserves unaligned slices, source bytes and surrounding canaries" do
    size = 2 * 3456
    source_storage = Bytes.new(size + 19, 0x36_u8)
    size.times { |i| source_storage[i + 7] = ((i * 53 + i // 7) & 255).to_u8 }
    original = source_storage.dup
    target_storage = Bytes.new(size + 23, 0xc9_u8)
    source = Bytes.new(source_storage.to_unsafe + 7, size, read_only: true)
    target = target_storage[11, size]
    Q4Zip.pack!(source, target)
    source_storage.should eq(original)
    q4_zip_inverse(target).should eq(source)
    target_storage[0, 11].all? { |b| b == 0xc9_u8 }.should be_true
    target_storage[11 + size, 12].all? { |b| b == 0xc9_u8 }.should be_true
  end

  it "accepts adjacent slices in either order" do
    2.times do |order|
      storage = Bytes.new(2 * 3456 + 2, 0x5a_u8)
      source_offset = order == 0 ? 1 : 1 + 3456
      target_offset = order == 0 ? 1 + 3456 : 1
      source = storage[source_offset, 3456]
      3456.times { |i| source[i] = ((i * 19 + i // 9) & 255).to_u8 }
      original = source.dup
      target = storage[target_offset, 3456]
      Q4Zip.pack!(source, target)
      source.should eq(original)
      q4_zip_inverse(target).should eq(original)
      storage[0].should eq(0x5a_u8)
      storage[-1].should eq(0x5a_u8)
    end
  end

  it "rejects invalid extents and odd row counts before writing" do
    expect_raises(ArgumentError, /size/i) { Q4Zip.pack!(Bytes.empty, Bytes.empty) }
    [1, 1727, 1728, 1729, 3455, 3457, 5184].each do |size|
      source = Bytes.new(size, 0x3c_u8)
      target = Bytes.new(size, 0xa5_u8)
      expect_raises(ArgumentError, /size/i) { Q4Zip.pack!(source, target) }
      target.all? { |b| b == 0xa5_u8 }.should be_true
    end
    [[0, 3456], [3456, 0], [3456, 3455], [3456, 3457], [3456, 6912], [6912, 3456]].each do |(src_size, dst_size)|
      source = Bytes.new(src_size, 0x3c_u8)
      target = Bytes.new(dst_size, 0xa5_u8)
      expect_raises(ArgumentError, /size/i) { Q4Zip.pack!(source, target) }
      target.all? { |b| b == 0xa5_u8 }.should be_true
    end
  end

  it "rejects read-only destinations and overlaps before writing" do
    storage = Bytes.new(2 * 3456 + 2, 0x5a_u8)
    original = storage.dup
    [{0, 0}, {0, 1}, {1, 0}, {0, 3455}, {3455, 0}].each do |(src_offset, dst_offset)|
      expect_raises(ArgumentError, /overlap/i) do
        Q4Zip.pack!(storage[src_offset, 3456], storage[dst_offset, 3456])
      end
      storage.should eq(original)
    end
    readonly = Bytes.new(storage.to_unsafe, 3456, read_only: true)
    expect_raises(ArgumentError, /read.only/i) { Q4Zip.pack!(Bytes.new(3456), readonly) }
    storage.should eq(original)
  end
end
