require "spec"
require "./g32_six_direct"
require "./g32_sources"
require "./g32_split"

private def direct_source(counts : Array(Int32), selection : Symbol) : Bytes
  random = Random.new(0x51d1_u64)
  raw = Bytes.new(counts.size * 1728, 0_u8)
  counts.each_with_index do |count, row|
    ids = (0...96).to_a
    if selection == :last
      ids.reverse!
    elsif selection == :random
      95.downto(1) do |i|
        j = random.rand(i + 1)
        ids[i], ids[j] = ids[j], ids[i]
      end
    end
    linear = Array(Bool).new(96, false)
    ids.first(count).each { |id| linear[id] = true }
    12.times do |block|
      base = row * 1728 + block * 144
      raw[base] = random.rand(256).to_u8
      raw[base + 1] = 0xa4_u8
      raw[base + 2] = random.rand(256).to_u8
      raw[base + 3] = random.rand(256).to_u8
      8.times do |group|
        id = block * 8 + group
        scale = linear[id] ? random.rand(56) + 8 : random.rand(8)
        minimum = random.rand(64)
        if group < 4
          raw[base + 4 + group] = scale.to_u8
          raw[base + 8 + group] = minimum.to_u8
        else
          k = group - 4
          raw[base + 4 + k] |= ((scale >> 4) << 6).to_u8
          raw[base + 8 + k] |= ((minimum >> 4) << 6).to_u8
          raw[base + 12 + k] = ((scale & 15) | ((minimum & 15) << 4)).to_u8
        end
        shift = (group & 1) * 4
        codes = base + 16 + (group // 2) * 32
        32.times do |lane|
          code = random.rand(16)
          raw[codes + lane] |= (code << shift).to_u8
        end
      end
    end
  end
  raw
end

private def direct_check(raw : Bytes, packed : Bytes) : Nil
  rows = raw.size // Dory2Reference::G32::SixDirect::SOURCE_ROW
  split = Bytes.new(rows * Dory2Reference::G32::Split::ROW_BYTES)
  Dory2Reference::G32::Split.pack!(raw, split)
  rows.times do |row|
    reference = split[row * Dory2Reference::G32::Split::ROW_BYTES, Dory2Reference::G32::Split::ROW_BYTES]
    candidate = packed[row * Dory2Reference::G32::SixDirect::ROW_BYTES, Dory2Reference::G32::SixDirect::ROW_BYTES]
    candidate[0, 48].should eq(reference[0, 48])
    candidate[304, 1536].should eq(reference[336, 1536])
    count = (reference[145].to_i >> 4) | (reference[147].to_i & 0xf0)
    Dory2Reference::G32::SixDirect.linear_count(candidate).should eq(count)
    96.times do |stream|
      descriptor = reference[144 + 2 * stream].to_i | ((reference[145 + 2 * stream].to_i & 15) << 8)
      Dory2Reference::G32::SixDirect.descriptor(candidate, stream).should eq(descriptor)
      Dory2Reference::G32::SixDirect.group_id(candidate, stream).should eq(reference[48 + stream].to_i)
    end
  end
end

describe "G32 Six Direct" do
  it "selects only the direct Six source and keeps the Six kernel" do
    source = Dory2Reference::G32::Sources::SIX
    tag = "#define DORY2_G32_SIX_DIRECT 1"
    source.includes?(tag).should eq({{ flag?(:dory2_six_direct) }})
    source.should contain("#define DORY2_G32_SIX 1")
    source.should contain("kernel void dory2_g32_six_up")
    Dory2Reference::G32::Sources::STRIPE.should_not contain(tag)
    Dory2Reference::G32::Sources::TRANSITION.should_not contain(tag)
    Dory2Reference::G32::Sources::DIRECT.should_not contain(tag)
  end

  it "round trips every linear count and extreme and shuffled ID order" do
    counts = (0..96).to_a
    [:first, :last, :random].each do |selection|
      raw = direct_source(counts, selection)
      original = raw.dup
      packed = Bytes.new(counts.size * Dory2Reference::G32::SixDirect::ROW_BYTES, 0xa5_u8)
      Dory2Reference::G32::SixDirect.pack!(raw, packed)
      raw.should eq(original)
      direct_check(raw, packed)
    end
  end

  it "detects damaged direct ID and descriptor fields" do
    raw = direct_source([80], :last)
    packed = Bytes.new(Dory2Reference::G32::SixDirect::ROW_BYTES)
    Dory2Reference::G32::SixDirect.pack!(raw, packed)
    stream = 80
    original_id = Dory2Reference::G32::SixDirect.group_id(packed, stream)
    original_desc = Dory2Reference::G32::SixDirect.descriptor(packed, stream)
    metadata = Dory2Reference::G32::SixDirect::RECORD_OFFSET + 16 * (stream & 15)
    entry_bit = 20 * (stream >> 4)
    id_bit = entry_bit + 12
    id_mutant = packed.dup
    id_mutant[metadata + id_bit // 8] ^= (1 << (id_bit & 7)).to_u8
    Dory2Reference::G32::SixDirect.group_id(id_mutant, stream).should_not eq(original_id)
    desc_mutant = packed.dup
    desc_mutant[metadata + entry_bit // 8] ^= (1 << (entry_bit & 7)).to_u8
    Dory2Reference::G32::SixDirect.descriptor(desc_mutant, stream).should_not eq(original_desc)
  end

  it "checks buffer sizes, mutability and overlap before writing" do
    row_bytes = Dory2Reference::G32::SixDirect::ROW_BYTES
    backing = Bytes.new(1728 + row_bytes + 4, 0x5a_u8)
    snapshot = backing.dup
    expect_raises(ArgumentError) { Dory2Reference::G32::SixDirect.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { Dory2Reference::G32::SixDirect.pack!(Bytes.new(1727), Bytes.new(row_bytes)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::SixDirect.pack!(Bytes.new(1728), Bytes.new(row_bytes - 1)) }
    expect_raises(ArgumentError) { Dory2Reference::G32::SixDirect.pack!(backing[0, 1728], backing[1727, row_bytes]) }
    frozen = Bytes.new(backing.to_unsafe + 1729, row_bytes, read_only: true)
    expect_raises(ArgumentError) { Dory2Reference::G32::SixDirect.pack!(backing[0, 1728], frozen) }
    backing.should eq(snapshot)
  end
end
