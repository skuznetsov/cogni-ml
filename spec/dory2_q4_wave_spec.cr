require "spec"
require "../src/ml/models/dory2/metal/q4_wave"

private alias Q4Wave = ML::Dory2::Metal::Q4Wave

# Map each native byte independently into the specified wave layout. This
# oracle walks native block offsets, unlike the packer's wave and lane loop.
private def q4_wave_destination(native_offset : Int32) : Int32
  block = native_offset // 144
  within = native_offset % 144
  return 1536 + block * 16 + within if within < 16

  payload = within - 16
  half = payload // 64
  group = (payload % 64) // 8
  lane = (block % 4) * 8 + group
  (block // 4) * 512 + lane * 16 + half * 8 + payload % 8
end

private def q4_wave_inverse(packed : Bytes) : Bytes
  native = Bytes.new(packed.size)
  (packed.size // 1728).times do |row|
    1728.times do |i|
      native[row * 1728 + i] = packed[row * 1728 + q4_wave_destination(i)]
    end
  end
  native
end

describe Q4Wave do
  it "reorders every byte of multiple rows and reconstructs the native data" do
    Q4Wave::ROW_BYTES.should eq(1728)
    destinations = Array(Bool).new(1728, false)
    1728.times do |i|
      dest = q4_wave_destination(i)
      (0...1728).includes?(dest).should be_true
      destinations[dest].should be_false
      destinations[dest] = true
    end
    destinations.all?.should be_true

    # The low and high byte planes distinguish all positions, including
    # headers, across the two rows. The third row exercises arbitrary bits.
    source = Bytes.new(3 * 1728) do |i|
      if i < 1728
        (i & 255).to_u8
      elsif i < 2 * 1728
        ((i - 1728) >> 8).to_u8
      else
        ((i * 73 + i // 13 * 31 + 137) & 255).to_u8
      end
    end
    packed = Bytes.new(source.size, 0xa5_u8)
    Q4Wave.pack!(source, packed).should be_nil
    3.times do |row|
      1728.times do |i|
        packed[row * 1728 + q4_wave_destination(i)].should eq(source[row * 1728 + i])
      end
    end
    q4_wave_inverse(packed).should eq(source)
  end

  it "preserves unaligned slices, source bytes and surrounding canaries" do
    size = 2 * 1728
    source_storage = Bytes.new(size + 19, 0x36_u8)
    size.times { |i| source_storage[i + 7] = ((i * 53 + i // 7) & 255).to_u8 }
    original = source_storage.dup
    target_storage = Bytes.new(size + 23, 0xc9_u8)
    source = Bytes.new(source_storage.to_unsafe + 7, size, read_only: true)
    target = target_storage[11, size]
    Q4Wave.pack!(source, target)
    source_storage.should eq(original)
    q4_wave_inverse(target).should eq(source)
    target_storage[0, 11].all? { |b| b == 0xc9_u8 }.should be_true
    target_storage[11 + size, 12].all? { |b| b == 0xc9_u8 }.should be_true
  end

  it "accepts adjacent slices in either order" do
    2.times do |order|
      storage = Bytes.new(2 * 1728 + 2, 0x5a_u8)
      source_offset = order == 0 ? 1 : 1 + 1728
      target_offset = order == 0 ? 1 + 1728 : 1
      source = storage[source_offset, 1728]
      1728.times { |i| source[i] = ((i * 19 + i // 9) & 255).to_u8 }
      original = source.dup
      target = storage[target_offset, 1728]
      Q4Wave.pack!(source, target)
      source.should eq(original)
      q4_wave_inverse(target).should eq(original)
      storage[0].should eq(0x5a_u8)
      storage[-1].should eq(0x5a_u8)
    end
  end

  it "rejects empty and incorrect extents before writing" do
    expect_raises(ArgumentError, /size/i) { Q4Wave.pack!(Bytes.empty, Bytes.empty) }
    [1, 1727, 1729, 3455].each do |size|
      source = Bytes.new(size, 0x3c_u8)
      target = Bytes.new(size, 0xa5_u8)
      expect_raises(ArgumentError, /size/i) { Q4Wave.pack!(source, target) }
      target.all? { |b| b == 0xa5_u8 }.should be_true
    end
    [[0, 1728], [1728, 0], [1728, 1727], [1728, 1729], [1728, 3456], [3456, 1728]].each do |(src_size, dst_size)|
      source = Bytes.new(src_size, 0x3c_u8)
      target = Bytes.new(dst_size, 0xa5_u8)
      expect_raises(ArgumentError, /size/i) { Q4Wave.pack!(source, target) }
      target.all? { |b| b == 0xa5_u8 }.should be_true
    end
  end

  it "rejects read-only destinations and every direction of overlap before writing" do
    storage = Bytes.new(2 * 1728 + 2, 0x5a_u8)
    original = storage.dup
    [{0, 0}, {0, 1}, {1, 0}, {0, 1727}, {1727, 0}].each do |(src_offset, dst_offset)|
      expect_raises(ArgumentError, /overlap/i) do
        Q4Wave.pack!(storage[src_offset, 1728], storage[dst_offset, 1728])
      end
      storage.should eq(original)
    end
    readonly = Bytes.new(storage.to_unsafe, 1728, read_only: true)
    expect_raises(ArgumentError, /read.only/i) { Q4Wave.pack!(Bytes.new(1728), readonly) }
    storage.should eq(original)
  end
end
