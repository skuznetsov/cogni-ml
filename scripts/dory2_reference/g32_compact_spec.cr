require "spec"
require "./g32_compact"
require "./g32_direct"
require "./g32_dense"

# Encode native Q4_K tables directly, with a shuffled Gaussian group set
# for each requested linear count. Tag only blocks with at least one Gaussian group.
private def compact_sources(counts : Array(Int32), seed : UInt64) : Bytes
  random = Random.new(seed)
  source = Bytes.new(counts.size * 1728)
  counts.each_with_index do |linear_count, row|
    ids = (0...96).to_a
    (95).downto(1) do |i|
      j = random.rand(i + 1)
      ids[i], ids[j] = ids[j], ids[i]
    end
    gaussian = Array(Bool).new(96, false)
    (96 - linear_count).times { |i| gaussian[ids[i]] = true }
    12.times do |block|
      base = row * 1728 + block * 144
      source[base] = random.rand(256).to_u8
      source[base + 1] = random.rand(1..123).to_u8
      source[base + 1] |= 0x80_u8 if gaussian[block * 8, 8].any?
      source[base + 2] = random.rand(256).to_u8
      source[base + 3] = random.rand(124).to_u8
      scales = Array(Int32).new(8) do |g|
        gaussian[block * 8 + g] ? random.rand(8) : random.rand(8..63)
      end
      mins = Array(Int32).new(8) { |g| scales[g] == 0 ? random.rand(1..63) : random.rand(64) }
      4.times do |g|
        source[base + 4 + g] = (scales[g] | ((scales[g + 4] >> 4) << 6)).to_u8
        source[base + 8 + g] = (mins[g] | ((mins[g + 4] >> 4) << 6)).to_u8
        source[base + 12 + g] = ((scales[g + 4] & 15) | ((mins[g + 4] & 15) << 4)).to_u8
      end
      128.times { |i| source[base + 16 + i] = random.rand(256).to_u8 }
    end
  end
  source
end

# Reconstruct the split ABI from the compact bytes alone. Stable partition
# of native IDs by mask supplies the IDs and payload positions.
private def expand_compact(compact : Bytes) : Bytes
  raise ArgumentError.new("Incomplete compact row") unless compact.size % 1744 == 0
  split = Bytes.new(compact.size // 1744 * 1872)
  (compact.size // 1744).times do |row|
    c = row * 1744
    s = row * 1872
    raise ArgumentError.new("Nonzero reserved bytes") unless compact[c + 61, 3] == Bytes[0, 0, 0]
    linear = [] of Int32
    gaussian = [] of Int32
    96.times do |id|
      ((compact[c + 48 + id // 8] >> (id % 8)) & 1 == 0 ? linear : gaussian) << id
    end
    count = compact[c + 60].to_i
    raise ArgumentError.new("Inconsistent linear count") unless count == linear.size
    split[s, 48].copy_from(compact[c, 48])
    (linear + gaussian).each_with_index do |id, index|
      split[s + 48 + index] = id.to_u8
      pair = c + 64 + (index // 2) * 3
      descriptor = if index.even?
                     compact[pair].to_i | ((compact[pair + 1].to_i & 15) << 8)
                   else
                     (compact[pair + 1].to_i >> 4) | (compact[pair + 2].to_i << 4)
                   end
      descriptor |= (count & 15) << 12 if index == 0
      descriptor |= (count >> 4) << 12 if index == 1
      split[s + 144 + 2 * index] = (descriptor & 255).to_u8
      split[s + 145 + 2 * index] = (descriptor >> 8).to_u8
    end
    split[s + 336, 1536].copy_from(compact[c + 208, 1536])
  end
  split
end

describe Dory2Reference::G32::Compact do
  it "encodes literal all-linear and all-Gaussian rows and mixed block tags" do
    source = Bytes.new(3 * 1728, 0_u8)
    3.times do |row|
      12.times do |block|
        base = row * 1728 + block * 144
        tagged = row == 1 || (row == 2 && block.even?)
        source[base + 1] = tagged ? 0x94_u8 : 0x14_u8
        # A scale code of one is linear in untagged blocks.
        source[base + 4, 4].fill(1_u8)
        source[base + 12, 4].fill(1_u8)
      end
    end
    compact = Bytes.new(3 * 1744, 0xa5_u8)
    Dory2Reference::G32::Compact.pack!(source, compact)
    compact[48, 12].should eq(Bytes.new(12, 0_u8))
    compact[60].should eq(96)
    compact[1744 + 48, 12].should eq(Bytes.new(12, 0xff_u8))
    compact[1744 + 60].should eq(0)
    12.times do |block|
      compact[2 * 1744 + 48 + block].should eq(block.even? ? 0xff_u8 : 0_u8)
    end
    compact[2 * 1744 + 60].should eq(48)
    split = Bytes.new(3 * 1872)
    Dory2Reference::G32::Split.pack!(source, split)
    expand_compact(compact).should eq(split)

    # Swapping unlike bits preserves the population count and still
    # changes the mapping. Only comparison with the original catches it.
    compact[2 * 1744 + 48] ^= 1_u8
    compact[2 * 1744 + 49] ^= 1_u8
    expand_compact(compact).should_not eq(split)
  end

  it "matches the split ABI for shuffled groups at every linear count" do
    [1_u64, 8902_u64, 77401_u64].each do |seed|
      counts = (0..96).to_a.reverse
      source = compact_sources(counts, seed)
      original = source.dup
      compact = Bytes.new(counts.size * 1744, 0xa5_u8)
      split = Bytes.new(counts.size * 1872)
      Dory2Reference::G32::Compact.pack!(source, compact)
      Dory2Reference::G32::Split.pack!(source, split)
      source.should eq(original)
      expand_compact(compact).should eq(split)
      counts.each_with_index do |count, row|
        compact[row * 1744 + 60].should eq(count)
      end
    end
  end

  it "detects reserved bytes, inconsistent counts and mask corruption on expansion" do
    source = compact_sources([48], 735_u64)
    compact = Bytes.new(1744)
    Dory2Reference::G32::Compact.pack!(source, compact)
    damaged = compact.dup
    damaged[61] = 1_u8
    expect_raises(ArgumentError) { expand_compact(damaged) }
    damaged = compact.dup
    damaged[60] ^= 1_u8
    expect_raises(ArgumentError) { expand_compact(damaged) }
    damaged = compact.dup
    damaged[48] ^= 1_u8
    expect_raises(ArgumentError) { expand_compact(damaged) }
    expect_raises(ArgumentError) { expand_compact(compact[0, 1743]) }
  end

  it "rejects invalid sizes, read-only targets and overlapping slices before writing" do
    expect_raises(ArgumentError) { Dory2Reference::G32::Compact.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Compact.pack!(Bytes.new(1727), Bytes.new(1744)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Compact.pack!(Bytes.new(1728), Bytes.new(1743)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Compact.pack!(Bytes.new(1728), Bytes.new(3488)) }
    backing = Bytes.new(3472, 0x55_u8)
    snapshot = backing.dup
    frozen = Bytes.new(backing.to_unsafe, 1744, read_only: true)
    expect_raises(ArgumentError) { Dory2Reference::G32::Compact.pack!(Bytes.new(1728), frozen) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Compact.pack!(backing[0, 1728], backing[0, 1744]) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Compact.pack!(backing[0, 1728], backing[1727, 1744]) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Compact.pack!(backing[1743, 1728], backing[0, 1744]) }
    backing.should eq(snapshot)
    Dory2Reference::G32::Compact.pack!(backing[0, 1728], backing[1728, 1744])
    expected = Bytes.new(1872)
    Dory2Reference::G32::Split.pack!(backing[0, 1728], expected)
    expand_compact(backing[1728, 1744]).should eq(expected)
    Dory2Reference::G32::Compact.pack!(backing[1744, 1728], backing[0, 1744])
    Dory2Reference::G32::Split.pack!(backing[1744, 1728], expected)
    expand_compact(backing[0, 1744]).should eq(expected)
  end
end

# Reconstruct the complete Split ABI independently of the native source.
private def expand_direct(bytes : Bytes) : Bytes
  raise ArgumentError.new("Incomplete direct row") unless bytes.size % 1792 == 0
  result = Bytes.new(bytes.size // 1792 * 1872)
  (bytes.size // 1792).times do |row|
    d = row * 1792
    s = row * 1872
    result[s, 48].copy_from(bytes[d, 48])
    upper = Array(Int32).new(96) { |i| bytes[d + 49 + 2*i].to_i >> 4 }
    hot = (bytes[d + 255] & 128) != 0
    count = hot ? (upper[80] | (upper[81] << 4)) : bytes[d + 245].to_i
    raise ArgumentError.new("Invalid count") unless count <= 96
    prefix = [0] + (0...5).map { |i| bytes[d + 240 + i].to_i } + [count]
    96.times do |i|
      id = if hot
             i < 80 ? i + upper[i] : (bytes[d + 240 + i - 80].to_i & 127)
           else
             linear = i < count
             bucket = (0...6).find do |k|
               linear ? i < prefix[k + 1] : i - count < (k + 1)*16 - prefix[k + 1]
             end
             raise ArgumentError.new("Invalid bucket") unless bucket
             bucket * 16 + upper[i]
           end
      raise ArgumentError.new("Invalid ID") unless id < 96
      result[s + 48 + i] = id.to_u8
      result[s + 144 + 2*i] = bytes[d + 48 + 2*i]
      result[s + 145 + 2*i] = bytes[d + 49 + 2*i] & 15_u8
    end
    result[s + 145] |= ((count & 15) << 4).to_u8
    result[s + 147] |= (count & 240).to_u8
    result[s + 336, 1536].copy_from(bytes[d + 256, 1536])
  end
  result
end

private def direct_forced(overflow : Bool) : Bytes
  source = Bytes.new(1728)
  12.times do |block|
    b = block * 144
    source[b + 1] = 0xbc_u8
    8.times do |g|
      id = block * 8 + g
      gaussian = overflow ? id < 16 : (id < 15 || id == 95)
      sc = gaussian ? 1_u8 : 8_u8
      if g < 4
        source[b + 4 + g] = sc
      else
        source[b + 12 + g - 4] = sc
      end
    end
    128.times { |i| source[b + 16 + i] = ((block * 37 + i * 11) & 255).to_u8 }
  end
  source
end

describe Dory2Reference::G32::Direct do
  it "reconstructs Split at every count and several permutations" do
    [1_u64, 8902_u64, 77401_u64].each do |seed|
      source = compact_sources((0..96).to_a, seed)
      original = source.dup
      direct = Bytes.new(97 * 1792, 0xa5_u8)
      split = Bytes.new(97 * 1872)
      Dory2Reference::G32::Direct.pack!(source, direct)
      Dory2Reference::G32::Split.pack!(source, split)
      source.should eq(original)
      expand_direct(direct).should eq(split)
    end
  end

  it "covers the 80-linear offset limit and overflow" do
    [false, true].each do |overflow|
      source = direct_forced(overflow)
      direct = Bytes.new(1792)
      split = Bytes.new(1872)
      Dory2Reference::G32::Direct.pack!(source, direct)
      Dory2Reference::G32::Split.pack!(source, split)
      split[48 + 79].should eq(overflow ? 95 : 94)
      ((direct[255] & 128) != 0).should eq(!overflow)
      expand_direct(direct).should eq(split)
    end
  end

  it "rejects invalid, read-only and overlapping buffers before writing" do
    expect_raises(ArgumentError) { Dory2Reference::G32::Direct.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Direct.pack!(Bytes.new(1727), Bytes.new(1792)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Direct.pack!(Bytes.new(1728), Bytes.new(1791)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Direct.pack!(Bytes.new(1728), Bytes.new(3584)) }
    backing = Bytes.new(3520, 0x55_u8)
    snapshot = backing.dup
    frozen = Bytes.new(backing.to_unsafe, 1792, read_only: true)
    expect_raises(ArgumentError) { Dory2Reference::G32::Direct.pack!(Bytes.new(1728), frozen) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Direct.pack!(backing[0, 1728], backing[1727, 1792]) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Direct.pack!(backing[1791, 1728], backing[0, 1792]) }
    backing.should eq(snapshot)
  end
end

# Decode the dense native-order descriptors and recover the complete Split ABI.
private def expand_dense(bytes : Bytes) : Bytes
  raise ArgumentError.new("Incomplete dense row") unless bytes.size % 1728 == 0
  result = Bytes.new(bytes.size // 1728 * 1872)
  (bytes.size // 1728).times do |row|
    d = row * 1728
    s = row * 1872
    result[s, 48].copy_from(bytes[d, 48])
    descriptors = StaticArray(Int32, 96).new(0)
    32.times do |lane|
      p = d + 48 + 4 * lane
      b0, b1, b2, b3 = bytes[p].to_i, bytes[p + 1].to_i, bytes[p + 2].to_i, bytes[p + 3].to_i
      top = (bytes[d + 176 + lane // 2].to_i >> (4 * (lane % 2))) & 15
      descriptors[lane] = b0 | ((b1 & 15) << 8)
      descriptors[lane + 32] = (b1 >> 4) | (b2 << 4)
      descriptors[lane + 64] = b3 | (top << 8)
    end
    linear = [] of Int32
    gaussian = [] of Int32
    96.times do |id|
      tagged = (bytes[d + (id // 8) * 4 + 1] & 128) != 0
      (tagged && (descriptors[id] & 63) < 8 ? gaussian : linear) << id
    end
    (linear + gaussian).each_with_index do |id, index|
      result[s + 48 + index] = id.to_u8
      descriptor = descriptors[id]
      descriptor |= (linear.size & 15) << 12 if index == 0
      descriptor |= (linear.size >> 4) << 12 if index == 1
      result[s + 144 + 2 * index] = (descriptor & 255).to_u8
      result[s + 145 + 2 * index] = (descriptor >> 8).to_u8
    end
    result[s + 336, 1536].copy_from(bytes[d + 192, 1536])
  end
  result
end

describe Dory2Reference::G32::Dense do
  it "reconstructs Split for all counts and shuffled native group IDs" do
    [1_u64, 8902_u64, 77401_u64].each do |seed|
      source = compact_sources((0..96).to_a, seed)
      original = source.dup
      dense = Bytes.new(97 * 1728, 0xa5_u8)
      split = Bytes.new(97 * 1872)
      Dory2Reference::G32::Dense.pack!(source, dense)
      Dory2Reference::G32::Split.pack!(source, split)
      source.should eq(original)
      expand_dense(dense).should eq(split)
    end
  end

  it "keeps untagged small scale codes linear" do
    source = Bytes.new(1728)
    12.times do |block|
      b = block * 144
      source[b + 1] = block.even? ? 0x80_u8 : 0_u8
      source[b + 4, 4].fill(1_u8)
      source[b + 12, 4].fill(1_u8)
      128.times { |i| source[b + 16 + i] = ((block * 37 + i * 11) & 255).to_u8 }
    end
    dense = Bytes.new(1728)
    split = Bytes.new(1872)
    Dory2Reference::G32::Dense.pack!(source, dense)
    Dory2Reference::G32::Split.pack!(source, split)
    ((split[145] >> 4) | (split[147] & 0xf0_u8)).should eq(48)
    expand_dense(dense).should eq(split)
    expect_raises(ArgumentError) { expand_dense(dense[0, 1727]) }
  end

  it "rejects malformed and overlapping buffers before writing and accepts unaligned slices" do
    expect_raises(ArgumentError) { Dory2Reference::G32::Dense.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Dense.pack!(Bytes.new(1727), Bytes.new(1728)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Dense.pack!(Bytes.new(1728), Bytes.new(1727)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Dense.pack!(Bytes.new(1728), Bytes.new(3456)) }
    backing = Bytes.new(3461, 0x55_u8)
    snapshot = backing.dup
    frozen = Bytes.new(backing.to_unsafe + 1, 1728, read_only: true)
    expect_raises(ArgumentError) { Dory2Reference::G32::Dense.pack!(Bytes.new(1728), frozen) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Dense.pack!(backing[1, 1728], backing[1, 1728]) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Dense.pack!(backing[1, 1728], backing[1728, 1728]) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Dense.pack!(backing[1728, 1728], backing[1, 1728]) }
    backing.should eq(snapshot)

    expected = Bytes.new(1872)
    Dory2Reference::G32::Dense.pack!(backing[1, 1728], backing[1730, 1728])
    Dory2Reference::G32::Split.pack!(backing[1, 1728], expected)
    expand_dense(backing[1730, 1728]).should eq(expected)
    backing[0].should eq(snapshot[0])
    backing[1729].should eq(snapshot[1729])
    backing[3458, 3].should eq(snapshot[3458, 3])

    Dory2Reference::G32::Dense.pack!(backing[1730, 1728], backing[1, 1728])
    Dory2Reference::G32::Split.pack!(backing[1730, 1728], expected)
    expand_dense(backing[1, 1728]).should eq(expected)
  end
end
