require "spec"
require "./g32_prime"

# Encode native scale tables independently of the packers.
private def prime_block(source : Bytes, base : Int32, tagged : Bool, low_mask : Int32, salt : Int32) : Nil
  source[base] = (salt & 255).to_u8
  source[base + 1] = tagged ? 0x94_u8 : 0x14_u8
  source[base + 2] = ((salt * 17) & 255).to_u8
  source[base + 3] = 0x28_u8
  scales = Array(Int32).new(8) do |group|
    if (low_mask & (1 << group)) != 0
      (salt + group) & 7
    else
      8 + ((salt * 7 + group * 13) % 56)
    end
  end
  mins = Array(Int32).new(8) { |group| (salt * 11 + group * 19) & 63 }
  4.times do |group|
    source[base + 4 + group] = (scales[group] | ((scales[group + 4] >> 4) << 6)).to_u8
    source[base + 8 + group] = (mins[group] | ((mins[group + 4] >> 4) << 6)).to_u8
    source[base + 12 + group] = ((scales[group + 4] & 15) | ((mins[group + 4] & 15) << 4)).to_u8
  end
  128.times { |i| source[base + 16 + i] = ((salt * 23 + i * 37) & 255).to_u8 }
end

# Decode native six-bit scale codes directly to derive the shader sidecar.
private def prime_metadata(source : Bytes, row : Int32) : Bytes
  result = Bytes.new(4, 0_u8)
  gaussian = 0
  12.times do |block|
    base = row * 1728 + block * 144
    tagged = (source[base + 1] & 0x80_u8) != 0
    8.times do |group|
      sc = if group < 4
             source[base + 4 + group].to_i & 63
           else
             k = group - 4
             ((source[base + 4 + k].to_i >> 6) << 4) | (source[base + 12 + k].to_i & 15)
           end
      if sc < 8
        if tagged
          gaussian += 1
        else
          result[0] = 1_u8
        end
      end
    end
    result[1 + block // 4] = gaussian.to_u8 if block % 4 == 3
  end
  result
end

private def check_prime(source : Bytes, packed : Bytes) : Nil
  rows = source.size // 1728
  dense = Bytes.new(source.size, 0x5a_u8)
  Dory2Reference::G32::Dense.pack!(source, dense)
  packed[0, source.size].should eq(dense)
  rows.times do |row|
    packed[source.size + row * 4, 4].should eq(prime_metadata(source, row))
  end
end

describe Dory2Reference::G32::Prime do
  it "keeps Dense rows and encodes every tagged and untagged low-code mask" do
    source = Bytes.new(512 * 1728)
    512.times do |row|
      12.times do |block|
        prime_block(source, row * 1728 + block * 144, row >= 256, row & 255, row + block * 31)
      end
    end
    packed = Bytes.new(512 * Dory2Reference::G32::Prime::STORAGE_PER_ROW, 0xa5_u8)
    Dory2Reference::G32::Prime.pack!(source, packed)
    check_prime(source, packed)
  end

  it "encodes every Gaussian count with mixed blocks and all prefix boundaries" do
    source = Bytes.new(97 * 1728)
    97.times do |row|
      12.times do |block|
        mask = 0
        8.times do |group|
          id = block * 8 + group
          mask |= 1 << group if (id * 37 + 13) % 96 < row
        end
        prime_block(source, row * 1728 + block * 144, true, mask, row + block)
      end
    end
    packed = Bytes.new(97 * Dory2Reference::G32::Prime::STORAGE_PER_ROW)
    Dory2Reference::G32::Prime.pack!(source, packed)
    check_prime(source, packed)
    97.times { |row| packed[97 * 1728 + row * 4 + 3].should eq(row) }
  end

  it "handles mixed tags and low codes across 32 and 64 group boundaries" do
    source = Bytes.new(1728)
    12.times do |block|
      tagged = block != 2 && block != 9
      mask = case block
             when 2, 9     then 0xff
             when 3, 7, 11 then 0x81
             else               0
             end
      prime_block(source, block * 144, tagged, mask, block + 5)
    end
    packed = Bytes.new(1732)
    Dory2Reference::G32::Prime.pack!(source, packed)
    packed[1728, 4].should eq(Bytes[1, 2, 4, 6])
    check_prime(source, packed)
  end

  it "supports unaligned disjoint slices and read-only source without touching sentinels" do
    backing = Bytes.new(1 + 2 * 1728 + 3 + 2 * 1732 + 2, 0xa5_u8)
    source = backing[1, 2 * 1728]
    24.times { |block| prime_block(source, block * 144, block.even?, (block * 71) & 255, block) }
    original = source.dup
    readonly = Bytes.new(source.to_unsafe, source.size, read_only: true)
    target = backing[1 + 2 * 1728 + 3, 2 * 1732]
    Dory2Reference::G32::Prime.pack!(readonly, target)
    check_prime(source, target)
    source.should eq(original)
    backing[0].should eq(0xa5)
    backing[1 + 2 * 1728, 3].should eq(Bytes[0xa5, 0xa5, 0xa5])
    backing[-2, 2].should eq(Bytes[0xa5, 0xa5])
  end

  it "rejects invalid lengths, read-only targets and overlap including the sidecar before writing" do
    prime = Dory2Reference::G32::Prime
    expect_raises(ArgumentError) { prime.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { prime.pack!(Bytes.new(1727), Bytes.new(1732)) }
    expect_raises(ArgumentError) { prime.pack!(Bytes.new(1728), Bytes.new(1731)) }
    expect_raises(ArgumentError) { prime.pack!(Bytes.new(1728), Bytes.new(1736)) }
    expect_raises(ArgumentError) { prime.pack!(Bytes.new(3456), Bytes.new(1732)) }
    backing = Bytes.new(2 * 1732 + 1728, 0x55_u8)
    snapshot = backing.dup
    frozen = Bytes.new(backing.to_unsafe, 1732, read_only: true)
    expect_raises(ArgumentError) { prime.pack!(Bytes.new(1728), frozen) }
    expect_raises(ArgumentError) { prime.pack!(backing[0, 1728], backing[0, 1732]) }
    # The source overlaps only the target's four-byte sidecar.
    expect_raises(ArgumentError) { prime.pack!(backing[1728, 1728], backing[0, 1732]) }
    # The target starts before the source and overlaps only in its sidecar.
    expect_raises(ArgumentError) { prime.pack!(backing[1731, 1728], backing[0, 1732]) }
    expect_raises(ArgumentError) { prime.pack!(backing[0, 1728], backing[1727, 1732]) }
    backing.should eq(snapshot)
    prime.pack!(backing[1732, 1728], backing[0, 1732])
    check_prime(backing[1732, 1728], backing[0, 1732])
  end
end
