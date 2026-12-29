require "spec"
require "../src/ml/models/dory2/metal/q4_prefix"

private alias Q4Prefix = ML::Dory2::Metal::Q4Prefix
private Q4_BLOCK  = 144
private Q4_ROW    = 12 * Q4_BLOCK
private Q4_HEADER =      64
private Q4_PLANES =     384
private Q4_GUARD  = 0xa5_u8

private def q4_u32(b : Bytes, o : Int32) : UInt32
  b[o].to_u32 | (b[o + 1].to_u32 << 8) | (b[o + 2].to_u32 << 16) | (b[o + 3].to_u32 << 24)
end

private def q4_nibble(b : Bytes, o : Int32, i : Int32, q : UInt8) : Nil
  p = o + i // 2
  b[p] = i.even? ? ((b[p] & 0xf0_u8) | q) : ((b[p] & 0x0f_u8) | (q << 4))
end

private def q4_bit(b : Bytes, o : Int32, i : Int32) : Bool
  (b[o + i // 8] & (1_u8 << (i % 8))) != 0
end

# Independent inverse. A lane is eight bytes from each 64-byte half, in that order.
private def q4_inverse(packed : Bytes, rows : Int32) : Bytes
  native = Bytes.new(rows * Q4_ROW, 0_u8)
  rows.times do |r|
    base = r * Q4_ROW
    3.times do |w|
      e = q4_u32(packed, (r * 3 + w) * 4)
      raw = (e & 0x8000_0000_u32) != 0
      cur = (e & 0x7fff_ffff_u32).to_i
      4.times do |b|
        dst = base + (w * 4 + b) * Q4_BLOCK
        16.times { |i| native[dst + i] = packed[cur + b * 16 + i] }
      end
      if raw
        32.times do |lane|
          dst = base + (w * 4 + lane // 8) * Q4_BLOCK + 16
          seg = lane % 8 * 8
          src = cur + Q4_HEADER + lane * 16
          8.times do |i|
            native[dst + seg + i] = packed[src + i]
            native[dst + 64 + seg + i] = packed[src + 8 + i]
          end
        end
      else
        tail = cur + Q4_HEADER + Q4_PLANES
        bit = 0
        32.times do |lane|
          p0 = q4_u32(packed, cur + Q4_HEADER + lane * 4)
          p1 = q4_u32(packed, cur + Q4_HEADER + 128 + lane * 4)
          p2 = q4_u32(packed, cur + Q4_HEADER + 256 + lane * 4)
          lo = Array(UInt8).new(32, 0_u8)
          hi = Array(UInt8).new(32, 0_u8)
          32.times do |j|
            if (p1 & (1_u32 << j)) != 0
              lo[j] = q4_bit(packed, tail, bit) ? 1_u8 : 0_u8
              bit += 1
            end
          end
          32.times do |j|
            if (p1 & (1_u32 << j)) != 0 && (p2 & (1_u32 << j)) != 0
              hi[j] = q4_bit(packed, tail, bit) ? 1_u8 : 0_u8
              bit += 1
            end
          end
          dst = base + (w * 4 + lane // 8) * Q4_BLOCK + 16
          seg = lane % 8 * 8
          32.times do |j|
            sign = (p0 & (1_u32 << j)) != 0
            a = (p1 & (1_u32 << j)) != 0
            c = (p2 & (1_u32 << j)) != 0
            m = a ? (c ? 4 + lo[j].to_i + 2 * hi[j].to_i : 2 + lo[j].to_i) : (c ? 1 : 0)
            q = (sign ? m + 8 : 7 - m).to_u8
            q4_nibble(native, dst + seg + (j < 16 ? 0 : 64), j % 16, q)
          end
        end
      end
    end
  end
  native
end

private def q4_fixture(rows : Int32) : Bytes
  b = Bytes.new(rows * Q4_ROW)
  b.size.times { |i| b[i] = (i * 37 + 0x5b).to_u8! }
  b
end

private def q4_set_wave(b : Bytes, row : Int32, wave : Int32, mode : Symbol) : Nil
  q = case mode
      when :zero                         then 7_u8 # m=0
      when :max                          then 0_u8 # m=7
      when :m3, :suffix_992, :suffix_993 then 4_u8
      else                                    7_u8
      end
  4.times do |block|
    o = row * Q4_ROW + (wave * 4 + block) * Q4_BLOCK + 16
    256.times { |i| q4_nibble(b, o, i, q) }
  end
  o = row * Q4_ROW + wave * 4 * Q4_BLOCK + 16
  case mode
  when :suffix_992, :suffix_993
    zeros = mode == :suffix_992 ? 32 : 31
    zeros.times { |i| q4_nibble(b, o, i, 7_u8) }
  when :nibbles
    16.times { |q| q4_nibble(b, o, q, q.to_u8) }
  end
end

describe Q4Prefix do
  it "roundtrips every nibble in compressed waves, preserves source, and respects guards" do
    source = q4_fixture(1)
    3.times { |w| q4_set_wave(source, 0, w, :nibbles) }
    original = source.dup
    size = Q4Prefix.packed_bytes(source)
    guarded = Bytes.new(size + 32, Q4_GUARD)
    packed = guarded[16, size]
    Q4Prefix.pack!(source, packed).should be_nil
    source.should eq(original)
    guarded[0, 16].all? { |x| x == Q4_GUARD }.should be_true
    guarded[size + 16, 16].all? { |x| x == Q4_GUARD }.should be_true
    packed[size - 8, 8].all? { |x| x == 0_u8 }.should be_true
    3.times { |w| (q4_u32(packed, w * 4) & 0x8000_0000_u32).should eq(0_u32) }
    (size < source.size).should be_true
    q4_inverse(packed, 1).should eq(source)
  end

  it "mixes raw and compressed waves at zero, 992, and 993 suffix bits" do
    source = q4_fixture(2)
    {:zero, :suffix_992, :suffix_993, :max, :nibbles, :zero}.each_with_index do |mode, i|
      q4_set_wave(source, i // 3, i % 3, mode)
    end
    packed = Bytes.new(Q4Prefix.packed_bytes(source), 0x6d_u8)
    Q4Prefix.pack!(source, packed)
    tags = Array(Bool).new(6) { |i| (q4_u32(packed, i * 4) & 0x8000_0000_u32) != 0 }
    tags.should eq([false, false, true, true, false, false])
    offsets = Array(Int32).new(6) { |i| (q4_u32(packed, i * 4) & 0x7fff_ffff_u32).to_i }
    offsets.each { |o| (o >= 24 && o < packed.size - 8).should be_true }
    offsets.each_cons_pair { |a, c| (a < c).should be_true }
    packed[packed.size - 8, 8].all? { |x| x == 0_u8 }.should be_true
    q4_inverse(packed, 2).should eq(source)
  end

  it "rejects invalid extents without modifying destination" do
    source = q4_fixture(1)
    size = Q4Prefix.packed_bytes(source)
    target = Bytes.new(size, Q4_GUARD)
    before = target.dup
    expect_raises(ArgumentError) { Q4Prefix.packed_bytes(Bytes.empty) }
    expect_raises(ArgumentError) { Q4Prefix.packed_bytes(source[0, source.size - 1]) }
    expect_raises(ArgumentError) { Q4Prefix.pack!(source[0, source.size - 1], target) }
    expect_raises(ArgumentError) { Q4Prefix.pack!(source, Bytes.new(size - 1, Q4_GUARD)) }
    expect_raises(ArgumentError) { Q4Prefix.pack!(source, Bytes.new(size + 1, Q4_GUARD)) }
    target.should eq(before)
  end

  it "rejects read-only and overlapping destinations before writing" do
    source = q4_fixture(1)
    size = Q4Prefix.packed_bytes(source)
    backing = Bytes.new(size, Q4_GUARD)
    readonly = Bytes.new(backing.to_unsafe, size, read_only: true)
    expect_raises(ArgumentError, /read-only/i) { Q4Prefix.pack!(source, readonly) }
    backing.all? { |x| x == Q4_GUARD }.should be_true
    backing = Bytes.new(source.size + size + 32, Q4_GUARD)
    backing[16, source.size].copy_from(source)
    before = backing.dup
    expect_raises(ArgumentError, /overlap/i) { Q4Prefix.pack!(backing[16, source.size], backing[0, size]) }
    backing.should eq(before)
  end
end
