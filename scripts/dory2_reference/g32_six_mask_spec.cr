require "spec"
require "./g32_six_mask"
require "./g32_sources"
require "./g32_stripe"
require "./g32_transition"

# Construct native Q4_K blocks with exactly the requested number of linear
# groups. The selection can force the largest possible lag at the hot boundary.
private def mask_source(counts : Array(Int32), selection : Symbol) : Bytes
  random = Random.new(0x392a7_u64)
  raw = Bytes.new(counts.size * 1728)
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
      scales = Array(Int32).new(8) do |group|
        linear[block * 8 + group] ? random.rand(56) + 8 : random.rand(8)
      end
      mins = Array(Int32).new(8) { random.rand(64) }
      4.times do |group|
        raw[base + 4 + group] = (scales[group] | ((scales[group + 4] >> 4) << 6)).to_u8
        raw[base + 8 + group] = (mins[group] | ((mins[group + 4] >> 4) << 6)).to_u8
        raw[base + 12 + group] = ((scales[group + 4] & 15) | ((mins[group + 4] & 15) << 4)).to_u8
      end
      128.times { |i| raw[base + 16 + i] = random.rand(256).to_u8 }
    end
  end
  raw
end

# Compare the complete packed data and every recovered ID to Stripe. Cold
# rows also check the controls against Transition's independently packed cuts.
private def mask_check(raw : Bytes, packed : Bytes) : Nil
  rows = raw.size // 1728
  stripe = Bytes.new(rows * Dory2Reference::G32::Stripe::ROW_BYTES)
  transition = Bytes.new(rows * Dory2Reference::G32::Transition::ROW_BYTES)
  Dory2Reference::G32::Stripe.pack!(raw, stripe)
  Dory2Reference::G32::Transition.pack!(raw, transition)

  rows.times do |row|
    s = stripe[row * 1840, 1840]
    t = transition[row * 1784, 1784]
    m = packed[row * 1792, 1792]
    m[0, 48].should eq(s[0, 48])
    m[256, 1536].should eq(s[304, 1536])
    count = t[245].to_i
    if count >= 81
      (m[48] & 0x80).should eq(0_u8)
      16.times { |slot| (m[48 + slot] >> 3).to_i.should eq(96 - count) }
    else
      m[48].to_i.should eq(0x80 | count)
      m[49, 5].should eq(t[240, 5])
      m[54, 10].should eq(Bytes.new(10))
    end

    96.times do |stream|
      slot = stream & 15
      wave = stream >> 4
      sr = 48 + 16 * slot
      smeta = 0_u32
      4.times { |b| smeta |= s[sr + 12 + b].to_u32 << (8 * b) }
      sw = s[sr + 2 * wave].to_i | (s[sr + 2 * wave + 1].to_i << 8)
      stripe_id = (sw >> 12) | ((((smeta >> (3 * wave)) & 7).to_i) << 4)
      mr = 64 + 12 * slot + 2 * wave
      mw = m[mr].to_i | (m[mr + 1].to_i << 8)
      (mw & 0xfff).should eq(sw & 0xfff)
      mask_id = if count >= 81
                  wave < 5 ? stream + (mw >> 12) : (mw >> 12) | ((m[48 + slot].to_i & 7) << 4)
                else
                  linear = stream < (m[48].to_i & 0x7f)
                  rank = linear ? stream : stream - count
                  high = 0
                  5.times do |bucket|
                    cut = m[49 + bucket].to_i
                    threshold = linear ? cut : 16 * (bucket + 1) - cut
                    high += 1 if rank >= threshold
                  end
                  (high << 4) | (mw >> 12)
                end
      # For cold rows the low nibble in the record must also be preserved.
      (mw >> 12).should eq(stripe_id & 15) if count < 81
      mask_id.should eq(stripe_id)
      if count >= 81 && wave < 5
        (mw >> 12).should eq(stripe_id - stream)
      end
    end
  end
end

describe Dory2Reference::G32::SixMask do
  it "isolates the masked Six decoder from other Stripe routes" do
    tag = "#define DORY2_G32_SIX_MASK 1"
    Dory2Reference::G32::Sources::SIX.includes?(tag).should eq({{ flag?(:dory2_six_mask) }})
    Dory2Reference::G32::Sources::STRIPE.should_not contain(tag)
    Dory2Reference::G32::Sources::TRANSITION.should_not contain(tag)
    Dory2Reference::G32::Sources::SIX_FOLD.should_not contain(tag)
    Dory2Reference::G32::Sources::DIRECT.should_not contain(tag)
  end

  it "recovers Stripe for all counts and both extreme and shuffled orders" do
    counts = (0..96).to_a
    [:first, :last, :random].each do |selection|
      raw = mask_source(counts, selection)
      original = raw.dup
      packed = Bytes.new(counts.size * 1792, 0xa5_u8)
      Dory2Reference::G32::SixMask.pack!(raw, packed)
      raw.should eq(original)
      mask_check(raw, packed)
    end
  end

  it "preserves arbitrary native block tags and six bit scales" do
    random = Random.new(0x5a321_u64)
    raw = Bytes.new(64 * 1728)
    raw.size.times { |i| raw[i] = random.rand(256).to_u8 }
    packed = Bytes.new(64 * 1792, 0xa5_u8)
    Dory2Reference::G32::SixMask.pack!(raw, packed)
    mask_check(raw, packed)
  end

  it "checks buffer sizes, mutability and overlap before writing" do
    mask = Dory2Reference::G32::SixMask
    backing = Bytes.new(1728 + 1792 + 4, 0x5a_u8)
    snapshot = backing.dup
    expect_raises(ArgumentError) { mask.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { mask.pack!(Bytes.new(1727), Bytes.new(1792)) }
    expect_raises(ArgumentError) { mask.pack!(Bytes.new(1728), Bytes.new(1791)) }
    expect_raises(ArgumentError) { mask.pack!(backing[0, 1728], backing[1727, 1792]) }
    expect_raises(ArgumentError) { mask.pack!(backing[1791, 1728], backing[0, 1792]) }
    frozen = Bytes.new(backing.to_unsafe + 1729, 1792, read_only: true)
    expect_raises(ArgumentError) { mask.pack!(backing[0, 1728], frozen) }
    backing.should eq(snapshot)
    raw = mask_source([81], :last)
    source = backing[1, 1728]
    source.copy_from(raw)
    readonly = Bytes.new(source.to_unsafe, source.size, read_only: true)
    target = backing[1729, 1792]
    mask.pack!(readonly, target)
    mask_check(raw, target)
    backing[0].should eq(0x5a_u8)
    backing[-3, 3].should eq(Bytes.new(3, 0x5a_u8))
  end
end
