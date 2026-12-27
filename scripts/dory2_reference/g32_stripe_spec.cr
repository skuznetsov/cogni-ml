require "spec"
require "./g32_stripe"

# Construct native blocks independently of the Split and Stripe packers.
private def stripe_source(counts : Array(Int32), mixed : Bool = false) : Bytes
  raw = Bytes.new(counts.size * 1728)
  counts.each_with_index do |count, row|
    12.times do |block|
      base = row * 1728 + block * 144
      tagged = !mixed || (block + row) % 3 != 0
      raw[base] = ((row * 17 + block * 23 + 1) & 255).to_u8
      raw[base + 1] = tagged ? 0xa4_u8 : 0x24_u8
      raw[base + 2] = ((row * 29 + block * 11) & 255).to_u8
      raw[base + 3] = 0x28_u8
      scales = Array(Int32).new(8) do |group|
        id = block * 8 + group
        if mixed
          (id * 13 + row * 7) & 63
        elsif (id * 37 + 13) % 96 < count
          8 + ((id * 11 + row) % 56)
        else
          (id + row) & 7
        end
      end
      mins = Array(Int32).new(8) { |group| (row * 19 + block * 7 + group * 23) & 63 }
      4.times do |group|
        raw[base + 4 + group] = (scales[group] | ((scales[group + 4] >> 4) << 6)).to_u8
        raw[base + 8 + group] = (mins[group] | ((mins[group + 4] >> 4) << 6)).to_u8
        raw[base + 12 + group] = ((scales[group + 4] & 15) | ((mins[group + 4] & 15) << 4)).to_u8
      end
      128.times do |i|
        raw[base + 16 + i] = ((row * 31 + block * 43 + i * 37 + (i >> 2)) & 255).to_u8
      end
    end
  end
  raw
end

private def stripe_native_scale(raw : Bytes, base : Int32, group : Int32) : Tuple(Int32, Int32)
  if group < 4
    {raw[base + 4 + group].to_i & 63, raw[base + 8 + group].to_i & 63}
  else
    k = group - 4
    {((raw[base + 4 + k].to_i >> 6) << 4) | (raw[base + 12 + k].to_i & 15),
     ((raw[base + 8 + k].to_i >> 6) << 4) | (raw[base + 12 + k].to_i >> 4)}
  end
end

# Decode the wire format against the native blocks, without using Split.
private def stripe_check(raw : Bytes, packed : Bytes) : Nil
  (raw.size // 1728).times do |row|
    src = row * 1728
    dst = row * 1840
    12.times do |block|
      packed[dst + 4 * block, 4].should eq(raw[src + 144 * block, 4])
    end
    linear = [] of Int32
    gaussian = [] of Int32
    96.times do |id|
      base = src + (id // 8) * 144
      scale, _ = stripe_native_scale(raw, base, id % 8)
      tagged = (raw[base + 1] & 0x80_u8) != 0
      (tagged && scale < 8 ? gaussian : linear) << id
    end
    order = linear + gaussian
    16.times do |slot|
      record = dst + 48 + 16 * slot
      meta = 0_u32
      4.times { |byte| meta |= packed[record + 12 + byte].to_u32 << (8 * byte) }
      (meta >> 25).should eq(0_u32)
      ((meta >> 18) & 127_u32).should eq(linear.size.to_u32)
      6.times do |wave|
        stream = slot + 16 * wave
        word = packed[record + 2 * wave].to_i | (packed[record + 2 * wave + 1].to_i << 8)
        id = (word >> 12) | ((((meta >> (3 * wave)) & 7_u32).to_i) << 4)
        id.should eq(order[stream])
        block = id // 8
        group = id % 8
        base = src + 144 * block
        scale, minimum = stripe_native_scale(raw, base, group)
        (word & 4095).should eq(scale | (minimum << 6))
        shift = (group % 2) * 4
        native = base + 16 + (group // 2) * 32
        16.times do |j|
          lo = (raw[native + j].to_i >> shift) & 15
          hi = (raw[native + j + 16].to_i >> shift) & 15
          packed[dst + 304 + stream * 16 + j].to_i.should eq(lo | (hi << 4))
        end
      end
    end
  end
end

describe Dory2Reference::G32::Stripe do
  it "encodes every linear count and all six waves in stable stream order" do
    raw = stripe_source(Array(Int32).new(97) { |i| i })
    original = raw.dup
    packed = Bytes.new(97 * 1840, 0xa5_u8)
    Dory2Reference::G32::Stripe.pack!(raw, packed)
    raw.should eq(original)
    stripe_check(raw, packed)
    97.times do |count|
      # Read the complete count from each record, including 0 and 96.
      16.times do |slot|
        at = count * 1840 + 48 + slot * 16 + 12
        bits = 0_u32
        4.times { |byte| bits |= packed[at + byte].to_u32 << (8 * byte) }
        ((bits >> 18) & 127_u32).should eq(count.to_u32)
      end
    end
  end

  it "handles mixed tags and low codes in untagged blocks" do
    raw = stripe_source([0, 1, 7, 42, 95, 96], mixed: true)
    packed = Bytes.new(6 * 1840, 0x5a_u8)
    Dory2Reference::G32::Stripe.pack!(raw, packed)
    stripe_check(raw, packed)
  end

  it "supports unaligned disjoint slices and read-only source without touching guards" do
    raw = stripe_source([1, 95], mixed: true)
    backing = Bytes.new(1 + raw.size + 3 + 2 * 1840 + 2, 0xa5_u8)
    source = backing[1, raw.size]
    source.copy_from(raw)
    readonly = Bytes.new(source.to_unsafe, source.size, read_only: true)
    target = backing[1 + raw.size + 3, 2 * 1840]
    Dory2Reference::G32::Stripe.pack!(readonly, target)
    stripe_check(raw, target)
    source.should eq(raw)
    backing[0].should eq(0xa5_u8)
    backing[1 + raw.size, 3].should eq(Bytes[0xa5, 0xa5, 0xa5])
    backing[-2, 2].should eq(Bytes[0xa5, 0xa5])
  end

  it "rejects invalid sizes, read-only targets and overlap before writing" do
    stripe = Dory2Reference::G32::Stripe
    expect_raises(ArgumentError) { stripe.pack!(Bytes.empty, Bytes.empty) }
    expect_raises(ArgumentError) { stripe.pack!(Bytes.new(1727), Bytes.new(1840)) }
    expect_raises(ArgumentError) { stripe.pack!(Bytes.new(1728), Bytes.new(1839)) }
    expect_raises(ArgumentError) { stripe.pack!(Bytes.new(1728), Bytes.new(1841)) }
    expect_raises(ArgumentError) { stripe.pack!(Bytes.new(3456), Bytes.new(1840)) }
    backing = Bytes.new(2 * 1840 + 1728, 0x55_u8)
    snapshot = backing.dup
    frozen = Bytes.new(backing.to_unsafe, 1840, read_only: true)
    expect_raises(ArgumentError) { stripe.pack!(Bytes.new(1728), frozen) }
    expect_raises(ArgumentError) { stripe.pack!(backing[0, 1728], backing[0, 1840]) }
    expect_raises(ArgumentError) { stripe.pack!(backing[1840 - 1, 1728], backing[0, 1840]) }
    expect_raises(ArgumentError) { stripe.pack!(backing[0, 1728], backing[1728 - 1, 1840]) }
    backing.should eq(snapshot)
    stripe.pack!(backing[1840, 1728], backing[0, 1840])
    stripe_check(backing[1840, 1728], backing[0, 1840])
  end
end
