require "spec"
require "./g32_split"

# Build native Q4_K blocks without relying on the split implementation.
private def make_source(modes : Array(String), seed : UInt64) : Bytes
  random = Random.new(seed)
  raw = Bytes.new(modes.size * 1728)
  modes.each_with_index do |mode, row|
    12.times do |block|
      base = row * 1728 + block * 144
      tagged = case mode
               when "all", "bounds" then true
               when "sweep"         then block * 8 + 7 >= row
               when "edges"         then block == 0 || block == 11
               when "none"          then false
               else                      random.rand(2) == 1
               end
      d = (0x0401 + random.rand(0x7000)) | (tagged ? 0x8000 : 0)
      dm = random.rand(0x7c00) | (random.rand(2) << 15)
      raw[base] = (d & 255).to_u8
      raw[base + 1] = (d >> 8).to_u8
      raw[base + 2] = (dm & 255).to_u8
      raw[base + 3] = (dm >> 8).to_u8
      sc = Array(Int32).new(8) { random.rand(64) }
      mn = Array(Int32).new(8) { random.rand(1..63) }
      if tagged
        if mode == "all"
          8.times { |g| sc[g] = random.rand(8) }
        elsif mode == "sweep"
          8.times { |g| sc[g] = block * 8 + g < row ? 8 : 7 }
        elsif mode == "bounds"
          sc = [0, 7, 8, 63, 1, 6, 9, 62]
          mn = [1, 0, 0, 63, 63, 1, 62, 0]
        elsif mode == "edges"
          8.times { |g| sc[g] = random.rand(8..63) }
          sc[0] = 2 if block == 0
          sc[7] = 3 if block == 11
        else
          sc[0] = random.rand(8)
        end
      end
      # A separate, direct encoding of the native 12-byte scale table.
      4.times do |g|
        raw[base + 4 + g] = (sc[g] | ((sc[g + 4] >> 4) << 6)).to_u8
        raw[base + 8 + g] = (mn[g] | ((mn[g + 4] >> 4) << 6)).to_u8
        raw[base + 12 + g] = ((sc[g + 4] & 15) | ((mn[g + 4] & 15) << 4)).to_u8
      end
      128.times { |i| raw[base + 16 + i] = random.rand(256).to_u8 }
    end
  end
  raw
end

private def native_scale(raw : Bytes, base : Int32, group : Int32) : Tuple(Int32, Int32)
  if group < 4
    {raw[base + 4 + group].to_i & 63, raw[base + 8 + group].to_i & 63}
  else
    k = group - 4
    low = raw[base + 12 + k].to_i
    {((raw[base + 4 + k].to_i >> 6) << 4) | (low & 15),
     ((raw[base + 8 + k].to_i >> 6) << 4) | (low >> 4)}
  end
end

# Invert the stream format back to exact native bytes. The oracle uses only
# IDs, scale descriptors and the specified nibble mapping.
private def restore_source(packed : Bytes) : Bytes
  raise "Incomplete split row" unless packed.size % 1872 == 0
  raw = Bytes.new(packed.size // 1872 * 1728, 0_u8)
  (packed.size // 1872).times do |row|
    p = row * 1872
    r = row * 1728
    seen = Array(Bool).new(96, false)
    12.times do |block|
      4.times { |i| raw[r + block * 144 + i] = packed[p + block * 4 + i] }
    end
    96.times do |stream_group|
      id = packed[p + 48 + stream_group].to_i
      raise "Invalid group permutation" if id >= 96 || seen[id]
      seen[id] = true
      base = r + (id // 8) * 144
      group = id % 8
      descriptor = packed[p + 144 + 2 * stream_group].to_i |
                   (packed[p + 145 + 2 * stream_group].to_i << 8)
      sc = descriptor & 63
      mn = (descriptor >> 6) & 63
      k = group % 4
      if group < 4
        raw[base + 4 + k] = raw[base + 4 + k] | sc.to_u8
        raw[base + 8 + k] = raw[base + 8 + k] | mn.to_u8
      else
        raw[base + 4 + k] = raw[base + 4 + k] | ((sc >> 4) << 6).to_u8
        raw[base + 8 + k] = raw[base + 8 + k] | ((mn >> 4) << 6).to_u8
        raw[base + 12 + k] = ((sc & 15) | ((mn & 15) << 4)).to_u8
      end
      16.times do |j|
        q = packed[p + 336 + stream_group * 16 + j].to_i
        shift = (group % 2) * 4
        at = base + 16 + (group // 2) * 32 + j
        raw[at] = raw[at] | ((q & 15) << shift).to_u8
        raw[at + 16] = raw[at + 16] | ((q >> 4) << shift).to_u8
      end
    end
  end
  raw
end

private def check_order(source : Bytes, packed : Bytes) : Nil
  (source.size // 1728).times do |row|
    ids = [] of Int32
    linear = [] of Int32
    gaussian = [] of Int32
    96.times do |id|
      base = row * 1728 + (id // 8) * 144
      sc, _ = native_scale(source, base, id % 8)
      tagged = (source[base + 1] & 0x80_u8) != 0
      (tagged && sc < 8 ? gaussian : linear) << id
    end
    p = row * 1872
    96.times { |i| ids << packed[p + 48 + i].to_i }
    ids.should eq(linear + gaussian)
    count = ((packed[p + 147].to_i >> 4) << 4) | (packed[p + 145].to_i >> 4)
    count.should eq(linear.size)
    96.times do |i|
      high = packed[p + 145 + 2 * i].to_i >> 4
      high.should eq(i == 0 ? (count & 15) : i == 1 ? (count >> 4) : 0)
      id = ids[i]
      base = row * 1728 + (id // 8) * 144
      sc, mn = native_scale(source, base, id % 8)
      descriptor = packed[p + 144 + 2 * i].to_i | (packed[p + 145 + 2 * i].to_i << 8)
      (descriptor & 0xfff).should eq(sc | (mn << 6))
    end
  end
end

describe Dory2Reference::G32::Split do
  it "preserves native bytes and stable stream order for all, none, edge and random groups" do
    [1_u64, 72381_u64, 990027_u64].each do |seed|
      source = make_source(["all", "none", "edges", "bounds", "random", "random", "all", "none"], seed)
      original = source.dup
      packed = Bytes.new(8 * 1872, 0xa5_u8)
      Dory2Reference::G32::Split.pack!(source, packed)
      source.should eq(original)
      check_order(source, packed)
      restore_source(packed).should eq(source)
    end
  end

  it "encodes every linear count from zero to 96, including both tail boundaries" do
    # Row n has n linear groups, then 96 - n Gaussian groups.
    source = make_source(Array.new(97, "sweep"), 573_u64)
    packed = Bytes.new(97 * 1872)
    Dory2Reference::G32::Split.pack!(source, packed)
    97.times do |n|
      row = packed[n * 1872, 1872]
      ((row[145] >> 4) | (row[147] & 0xf0)).should eq(n)
    end
    check_order(source, packed)
    restore_source(packed).should eq(source)
  end

  it "detects a wrong permutation with the independent inverse" do
    source = make_source(["none"], 42_u64)
    packed = Bytes.new(1872)
    Dory2Reference::G32::Split.pack!(source, packed)
    packed[48], packed[49] = packed[49], packed[48]
    restore_source(packed).should_not eq(source)
    packed[48] = packed[49]
    expect_raises(Exception) { restore_source(packed) }
  end

  it "rejects invalid sizes, read-only targets and overlapping slices before writing" do
    expect_raises(ArgumentError) { Dory2Reference::G32::Split.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Split.pack!(Bytes.new(1727), Bytes.new(1872)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Split.pack!(Bytes.new(1728), Bytes.new(1871)) }
    backing = Bytes.new(3601, 0x55_u8)
    snapshot = backing.dup
    frozen = Bytes.new(backing.to_unsafe, 1872, read_only: true)
    expect_raises(ArgumentError) { Dory2Reference::G32::Split.pack!(Bytes.new(1728), frozen) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Split.pack!(backing[0, 1728], backing[0, 1872]) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Split.pack!(backing[0, 1728], backing[1727, 1872]) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Split.pack!(backing[1871, 1728], backing[0, 1872]) }
    backing.should eq(snapshot)
    Dory2Reference::G32::Split.pack!(backing[0, 1728], backing[1728, 1872])
    restore_source(backing[1728, 1872]).should eq(backing[0, 1728])
  end
end
