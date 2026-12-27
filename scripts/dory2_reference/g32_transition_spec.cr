require "spec"
require "./g32_transition"

private def transition_sources(linear_counts : Array(Int32), seed : UInt64) : Bytes
  random = Random.new(seed)
  source = Bytes.new(linear_counts.size * 1728, 0_u8)
  linear_counts.each_with_index do |linear_count, row|
    ids = (0...96).to_a
    95.downto(1) do |i|
      j = random.rand(i + 1)
      ids[i], ids[j] = ids[j], ids[i]
    end
    gaussian = Array(Bool).new(96, false)
    (96 - linear_count).times { |i| gaussian[ids[i]] = true }

    12.times do |block|
      base = row * 1728 + block * 144
      tagged = false
      8.times { |group| tagged ||= gaussian[block * 8 + group] }
      source[base + 1] = tagged ? 0x94_u8 : 0x14_u8
      scales = Array(Int32).new(8) do |group|
        gaussian[block * 8 + group] ? random.rand(8) : random.rand(8..63)
      end
      minimums = Array(Int32).new(8) { random.rand(64) }
      4.times do |group|
        source[base + 4 + group] = (scales[group] | ((scales[group + 4] >> 4) << 6)).to_u8
        source[base + 8 + group] = (minimums[group] | ((minimums[group + 4] >> 4) << 6)).to_u8
        source[base + 12 + group] = ((scales[group + 4] & 15) | ((minimums[group + 4] & 15) << 4)).to_u8
      end
      128.times { |i| source[base + 16 + i] = random.rand(256).to_u8 }
    end
  end
  source
end

private def expand_transition(packed : Bytes) : Bytes
  raise ArgumentError.new("Incomplete transition rows") unless packed.size > 0 && packed.size % Dory2Reference::G32::Transition::ROW_BYTES == 0
  rows = packed.size // Dory2Reference::G32::Transition::ROW_BYTES
  split = Bytes.new(rows * Dory2Reference::G32::Split::ROW_BYTES)
  rows.times do |row_index|
    source = packed[row_index * Dory2Reference::G32::Transition::ROW_BYTES, Dory2Reference::G32::Transition::ROW_BYTES]
    target = split[row_index * Dory2Reference::G32::Split::ROW_BYTES, Dory2Reference::G32::Split::ROW_BYTES]
    target[0, 48].copy_from(source[0, 48])
    linear_count = source[Dory2Reference::G32::Transition::CONTROL_OFFSET + 5].to_i
    96.times do |stream_index|
      id = Dory2Reference::G32::Transition.group_id(source, stream_index)
      slot = stream_index & 15
      wave = stream_index >> 4
      record = Dory2Reference::G32::Transition::HEADER_BYTES +
               Dory2Reference::G32::Transition::RECORD_BYTES * slot + 2 * wave
      word = source[record].to_i | (source[record + 1].to_i << 8)
      descriptor = word & 4095
      descriptor |= (linear_count & 15) << 12 if stream_index == 0
      descriptor |= (linear_count >> 4) << 12 if stream_index == 1
      target[48 + stream_index] = id.to_u8
      target[144 + 2 * stream_index] = (descriptor & 255).to_u8
      target[145 + 2 * stream_index] = ((descriptor >> 8) & 255).to_u8
    end
    target[336, 1536].copy_from(source[Dory2Reference::G32::Transition::CODES_OFFSET, 1536])
  end
  split
end

describe Dory2Reference::G32::Transition do
  it "round-trips every legal linear count and the exact Split stream" do
    raw = transition_sources((0..96).to_a, 0x72f1_u64)
    original = raw.dup
    packed = Bytes.new(97 * Dory2Reference::G32::Transition::ROW_BYTES, 0xa5_u8)
    split = Bytes.new(97 * Dory2Reference::G32::Split::ROW_BYTES)

    Dory2Reference::G32::Transition.pack!(raw, packed)
    Dory2Reference::G32::Split.pack!(raw, split)

    raw.should eq(original)
    expand_transition(packed).should eq(split)
    packed.size.should eq(97 * 1784)
    97.times do |row|
      row_bytes = packed[row * 1784, 1784]
      count = row_bytes[245].to_i
      count.should eq(row)
      cuts = row_bytes[240, 5]
      4.times { |i| cuts[i].to_i.should be <= (i + 1) * 16 }
      cuts[4].to_i.should be <= 80
      row_bytes[246, 2].should eq(Bytes.new(2, 0_u8))
    end
  end

  it "keeps untagged low scales linear and rejects invalid row or group bounds" do
    raw = Bytes.new(1728, 0_u8)
    12.times do |block|
      base = block * 144
      # Small scales in an untagged block remain linear in Q4_K.
      raw[base + 1] = 0x14_u8
      raw[base + 4, 4].fill(1_u8)
      raw[base + 12, 4].fill(1_u8)
    end
    packed = Bytes.new(Dory2Reference::G32::Transition::ROW_BYTES)
    Dory2Reference::G32::Transition.pack!(raw, packed)
    packed[245].should eq(96)
    row = packed[0, Dory2Reference::G32::Transition::ROW_BYTES]
    96.times do |index|
      Dory2Reference::G32::Transition.group_id(row, index).should eq(index)
    end
    expect_raises(ArgumentError) { Dory2Reference::G32::Transition.group_id(row, -1) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Transition.group_id(row, 96) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Transition.group_id(row[0, 1783], 0) }
  end

  it "rejects invalid and overlapping pack buffers before writing" do
    expect_raises(ArgumentError) { Dory2Reference::G32::Transition.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Transition.pack!(Bytes.new(1727), Bytes.new(1784)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Transition.pack!(Bytes.new(1728), Bytes.new(1783)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Transition.pack!(Bytes.new(1728), Bytes.new(3568)) }

    backing = Bytes.new(3570, 0x5a_u8)
    original = backing.dup
    frozen = Bytes.new(backing.to_unsafe + 1, 1784, read_only: true)
    expect_raises(ArgumentError) { Dory2Reference::G32::Transition.pack!(Bytes.new(1728), frozen) }
    expect_raises(ArgumentError) { Dory2Reference::G32::Transition.pack!(backing[1, 1728], backing[1, 1784]) }
    backing.should eq(original)

    Dory2Reference::G32::Transition.pack!(backing[1, 1728], backing[1785, 1784])
    backing[0].should eq(original[0])
    backing[1784].should eq(original[1784])
    backing[3569].should eq(original[3569])
  end
end
