require "spec"
require "./g32_six_lag"
require "./g32_sources"

private def lag_source(counts : Array(Int32), selection : Symbol) : Bytes
  random = Random.new(0x51a6_u64)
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
      tagged = (block * 8...block * 8 + 8).any? { |id| !linear[id] }
      raw[base] = random.rand(256).to_u8
      raw[base + 1] = (tagged ? 0xb8 : 0x38).to_u8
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

private def lag_check(raw : Bytes, packed : Bytes) : Nil
  rows = raw.size // Dory2Reference::G32::SixLag::SOURCE_ROW
  split = Bytes.new(rows * Dory2Reference::G32::Split::ROW_BYTES)
  Dory2Reference::G32::Split.pack!(raw, split)
  rows.times do |row|
    reference = split[row * Dory2Reference::G32::Split::ROW_BYTES, Dory2Reference::G32::Split::ROW_BYTES]
    candidate = packed[row * Dory2Reference::G32::SixLag::ROW_BYTES, Dory2Reference::G32::SixLag::ROW_BYTES]
    count = (reference[145].to_i >> 4) | (reference[147].to_i & 0xf0)
    Dory2Reference::G32::SixLag.linear_count(candidate).should eq(count)
    (candidate[0, 48]).should eq(reference[0, 48])
    (candidate[248, 1536]).should eq(reference[336, 1536])
    (candidate[247] & 0x80 != 0).should eq(count >= 80)
    96.times do |stream|
      descriptor = reference[144 + 2 * stream].to_i | ((reference[145 + 2 * stream].to_i & 15) << 8)
      Dory2Reference::G32::SixLag.descriptor(candidate, stream).should eq(descriptor)
      Dory2Reference::G32::SixLag.group_id(candidate, stream).should eq(reference[48 + stream].to_i)
    end
  end
end

describe "G32 Six Lag" do
  it "round trips every count with first, last and shuffled native IDs" do
    counts = (0..96).to_a
    [:first, :last, :random].each do |selection|
      raw = lag_source(counts, selection)
      original = raw.dup
      packed = Bytes.new(counts.size * Dory2Reference::G32::SixLag::ROW_BYTES, 0xa5_u8)
      Dory2Reference::G32::SixLag.pack!(raw, packed)
      raw.should eq(original)
      lag_check(raw, packed)
    end
  end

  it "disambiguates both exact-80 boundaries without a rank table" do
    [:first, :last].each do |selection|
      raw = lag_source([80], selection)
      packed = Bytes.new(Dory2Reference::G32::SixLag::ROW_BYTES)
      Dory2Reference::G32::SixLag.pack!(raw, packed)
      split = Bytes.new(Dory2Reference::G32::Split::ROW_BYTES)
      Dory2Reference::G32::Split.pack!(raw, split)
      lag_check(raw, packed)
      if selection == :first
        80.times { |stream| Dory2Reference::G32::SixLag.group_id(packed, stream).should eq(stream) }
      else
        80.times { |stream| Dory2Reference::G32::SixLag.group_id(packed, stream).should eq(stream + 16) }
      end
    end
  end

  it "detects a corrupted direct-tail ID as a negative control" do
    raw = lag_source([80], :last)
    packed = Bytes.new(Dory2Reference::G32::SixLag::ROW_BYTES)
    Dory2Reference::G32::SixLag.pack!(raw, packed)
    Dory2Reference::G32::SixLag.group_id(packed, 80).should eq(0)
    mutant = packed.dup
    mutant[240] ^= 1_u8
    Dory2Reference::G32::SixLag.group_id(mutant, 80).should_not eq(0)
  end

  it "selects only the opt-in Six source and preserves the six-wave kernel" do
    source = Dory2Reference::G32::Sources::SIX
    source.includes?("#define DORY2_G32_SIX_LAG 1").should eq({{ flag?(:dory2_six_lag) }})
    source.should contain("#define DORY2_G32_SIX 1")
    source.should contain("#define DORY2_G32_STRIPE 1")
    source.should contain("kernel void dory2_g32_six_up")
    Dory2Reference::G32::Sources::STRIPE.should_not contain("#define DORY2_G32_SIX_LAG 1")
    Dory2Reference::G32::Sources::TRANSITION.should_not contain("#define DORY2_G32_SIX_LAG 1")
    Dory2Reference::G32::Sources::DIRECT.should_not contain("#define DORY2_G32_SIX_LAG 1")
  end

  it "checks buffer sizes, mutability and overlap before writing" do
    lag = Dory2Reference::G32::SixLag
    row_bytes = Dory2Reference::G32::SixLag::ROW_BYTES
    backing = Bytes.new(1728 + row_bytes + 4, 0x5a_u8)
    snapshot = backing.dup
    expect_raises(ArgumentError) { lag.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { lag.pack!(Bytes.new(1727), Bytes.new(row_bytes)) }
    expect_raises(ArgumentError) { lag.pack!(Bytes.new(1728), Bytes.new(row_bytes - 1)) }
    expect_raises(ArgumentError) { lag.pack!(backing[0, 1728], backing[1727, row_bytes]) }
    frozen = Bytes.new(backing.to_unsafe + 1729, row_bytes, read_only: true)
    expect_raises(ArgumentError) { lag.pack!(backing[0, 1728], frozen) }
    backing.should eq(snapshot)
  end
end
