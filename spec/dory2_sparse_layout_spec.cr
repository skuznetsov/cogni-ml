require "spec"

private def sparse_group(layout : Symbol, sg : Int32, k : Int32, g : Int32) : Int32
  case layout
  when :stripe
    (((sg // 4) * 24 + k) * 4 + g) * 4 + sg % 4
  when :plane
    (k * 4 + g) * 32 + sg
  when :original
    (sg * 24 + k) * 4 + g
  else
    raise ArgumentError.new("Unknown sparse layout")
  end
end

# CPU reference for the physical layouts. The writer walks physical groups or
# frames in address order. The reader follows the SIMD load and shuffle plan,
# then checks each decoded value against the native Q6_K block.
private module SparseQ6Physical
  NATIVE_TILE_BYTES = 32 * 48 * 210
  TILE_BYTES        = 32 * 48 * 210
  CODE_BYTES        = 48 * 64 * 96
  SCALE_BYTES       = 48 * 16 * 32
  D_OFFSET          = CODE_BYTES + SCALE_BYTES
  MASK              = 0x00820820_u32

  def self.native(subtile : Int32 = 0) : Bytes
    data = Bytes.new(NATIVE_TILE_BYTES) do |i|
      block, byte = i // 210, i % 210
      ((block * 73) ^ (block >> 3) ^ (byte * 29) ^ (byte >> 2) ^ (subtile * 91)).to_u8!
    end
    32.times do |lane|
      48.times do |block|
        base = (lane * 48 + block) * 210
        16.times do |s|
          data[base + 192 + s] = ((lane * 11 + block * 7 + s * 19 + subtile * 43) & 0xff).to_u8!
        end
        d = (1 + (lane * 1549 + block * 977 + subtile * 313) % 0x7bff) | (((lane + block + subtile) & 1) << 15)
        d = 0x7c00 if lane == 0 && block == 0
        d = 0xfc00 if lane == 31 && block == 47
        d = 0x7e01 if lane == 5 && block == 16
        d = 0xfe55 if lane == 14 && block == 13
        data[base + 208] = d.to_u8!
        data[base + 209] = (d >> 8).to_u8!
      end
    end
    data
  end

  def self.native_four : Bytes
    data = Bytes.new(4 * NATIVE_TILE_BYTES)
    4.times do |subtile|
      tile = native(subtile)
      tile.copy_to(data + subtile * NATIVE_TILE_BYTES)
    end
    data
  end

  private def self.put(dst : Bytes, seen : Bytes, offset : Int32, value : UInt8) : Nil
    seen[offset] += 1
    dst[offset] = value
  end

  private def self.word(src : Bytes, lane : Int32, block : Int32, slot : Int32, part : Int32,
                        signed : Bool, subtile : Int32 = 0) : UInt32
    base = subtile * NATIVE_TILE_BYTES + (lane * 48 + block) * 210
    half = slot // 8
    offset = (slot % 8) * 4
    value = 0_u32
    4.times do |i|
      lo = src[base + half * 64 + offset + i + (part % 2) * 32]
      hi = src[base + 128 + half * 32 + offset + i]
      code = ((lo >> (4 * (part // 2))) & 15) | (((hi >> (2 * part)) & 3) << 4)
      value |= code.to_u32 << (6 * i)
    end
    signed ? value ^ MASK : value
  end

  private def self.put_word(dst : Bytes, seen : Bytes, base : Int32, lane : Int32, word : UInt32) : Nil
    put(dst, seen, base + 2 * lane, word.to_u8!)
    put(dst, seen, base + 2 * lane + 1, (word >> 8).to_u8!)
    put(dst, seen, base + 64 + lane, (word >> 16).to_u8!)
  end

  def self.pack(src : Bytes, layout : Symbol, signed : Bool) : Bytes
    tile_count = layout == :packet ? 4 : 1
    payload_bytes = tile_count * TILE_BYTES
    dst = Bytes.new(payload_bytes + tile_count * 8 + 32, 0xa5_u8)
    seen = Bytes.new(payload_bytes + tile_count * 8, 0_u8)
    case layout
    when :gather
      # Invert the four-lane stripe in physical address order.
      (48 * 64).times do |group|
        sg = (group // (24 * 4 * 4)) * 4 + group % 4
        block = 2 * ((group // 16) % 24) + sg % 2
        part = (group // 4) % 4
        32.times do |lane|
          put_word(dst, seen, group * 96, lane, word(src, lane, block, sg // 2, part, signed))
        end
      end
      48.times do |block|
        16.times do |scale|
          32.times do |lane|
            put(dst, seen, 48 * 64 * 96 + (block * 16 + scale) * 32 + lane,
              src[(lane * 48 + block) * 210 + 192 + scale])
          end
        end
      end
    when :packet
      # Four neighboring tiles share a frame address space. Each subtile
      # contributes one planar low16/high8 packet at each four-packet position.
      768.times do |frame|
        block = 2 * (frame // 32) + frame % 2
        scale = (frame % 32) // 2
        half, part, pair = scale // 8, (scale % 8) // 2, scale % 2
        4.times do |subtile|
          4.times do |u|
            slot = 8 * half + 4 * pair + u
            32.times do |lane|
              value = word(src, lane, block, slot, part, signed, subtile)
              base = (4 * frame + u) * 384 + subtile * 96
              put_word(dst, seen, base, lane, value)
            end
          end
          32.times do |lane|
            put(dst, seen, 4 * CODE_BYTES + frame * 128 + subtile * 32 + lane,
              src[subtile * NATIVE_TILE_BYTES + (lane * 48 + block) * 210 + 192 + scale])
          end
        end
      end
    when :bundle
      # Each physical frame contains four code packets and one scale plane.
      (48 * 16).times do |frame|
        block = 2 * (frame // 32) + frame % 2
        scale = (frame // 2) % 16
        half, part, pair = scale // 8, (scale % 8) // 2, scale % 2
        4.times do |u|
          slot = 8 * half + 4 * pair + u
          32.times do |lane|
            put_word(dst, seen, frame * 416 + u * 96, lane, word(src, lane, block, slot, part, signed))
          end
        end
        32.times do |lane|
          put(dst, seen, frame * 416 + 384 + lane, src[(lane * 48 + block) * 210 + 192 + scale])
        end
      end
    else
      raise ArgumentError.new("Unknown physical layout")
    end

    tile_count.times do |subtile|
      required = [0_u32, 0_u32]
      48.times do |block|
        32.times do |lane|
          source = subtile * NATIVE_TILE_BYTES + (lane * 48 + block) * 210 + 208
          lo, hi = src[source], src[source + 1]
          if layout == :packet
            target = 4 * D_OFFSET + subtile * (48 * 64) + block * 64 + lane * 2
          else
            target = D_OFFSET + (block * 32 + lane) * 2
          end
          put(dst, seen, target, lo)
          put(dst, seen, target + 1, hi)
          required[block % 2] |= 1_u32 << (block // 2) if (hi & 0x7c) == 0x7c
        end
      end
      mask_base = payload_bytes + subtile * 8
      required.each_with_index do |mask, parity|
        4.times { |i| put(dst, seen, mask_base + parity * 4 + i, (mask >> (8 * i)).to_u8!) }
      end
    end
    seen.all? { |n| n == 1 }.should be_true
    dst[payload_bytes + tile_count * 8, 32].all? { |n| n == 0xa5 }.should be_true
    dst
  end

  private def self.uint(dst : Bytes, offset : Int32) : UInt32
    dst[offset].to_u32 | (dst[offset + 1].to_u32 << 8) |
      (dst[offset + 2].to_u32 << 16) | (dst[offset + 3].to_u32 << 24)
  end

  private def self.verify_word(src : Bytes, value : UInt32, scale : Int8,
                               lane : Int32, block : Int32, slot : Int32,
                               part : Int32, signed : Bool, layout : Symbol,
                               subtile : Int32 = 0) : Nil
    base = subtile * NATIVE_TILE_BYTES + (lane * 48 + block) * 210
    4.times do |i|
      element = (slot // 8) * 128 + part * 32 + (slot % 8) * 4 + i
      half, section, col = element // 128, (element % 128) // 32, element % 32
      low = src[base + half * 64 + (section % 2) * 32 + col]
      high = src[base + 128 + half * 32 + col]
      expected = (((low >> (4 * (section // 2))) & 15) | (((high >> (2 * section)) & 3) << 4)).to_i - 32
      field = ((value >> (6 * i)) & 63).to_i
      actual = signed ? (field >= 32 ? field - 64 : field) : field - 32
      raise "#{layout} code mismatch at lane #{lane}, block #{block}, element #{element}" unless actual == expected
      expected_scale = src[base + 192 + element // 16].unsafe_as(Int8)
      raise "#{layout} scale mismatch at lane #{lane}, block #{block}, element #{element}" unless scale == expected_scale
    end
  end

  def self.check(src : Bytes, dst : Bytes, layout : Symbol, signed : Bool) : Nil
    tile_count = layout == :packet ? 4 : 1
    payload_bytes = tile_count * TILE_BYTES
    tile_count.times do |subtile|
      48.times do |block|
        16.times do |slot|
          4.times do |part|
            if layout == :packet
              scale_index = (slot // 8) * 8 + (slot % 8) // 4 + 2 * part
              frame = (block // 2) * 32 + scale_index * 2 + block % 2
              code = (4 * frame + (slot % 4)) * 384 + subtile * 96
              scale = 4 * CODE_BYTES + frame * 128 + subtile * 32
              # Packet4 reads this packet as low16, high8, and one scale
              # byte per lane without a SIMD shuffle.
              32.times do |lane|
                low = dst[code + lane * 2].to_u32 | (dst[code + lane * 2 + 1].to_u32 << 8)
                high = dst[code + 64 + lane].to_u32 << 16
                value = low | high
                sc = dst[scale + lane].unsafe_as(Int8)
                verify_word(src, value, sc, lane, block, slot, part, signed, layout, subtile)
              end
            else
              if layout == :bundle
                frame = (block // 2) * 32 + (8 * (slot // 8) + (slot % 8) // 4 + 2 * part) * 2 + block % 2
                code = frame * 416 + (slot % 4) * 96
                scale = frame * 416 + 384
              else
                sg = 2 * slot + block % 2
                group = (((sg // 4) * 24 + block // 2) * 4 + part) * 4 + sg % 4
                code = group * 96
                scale = CODE_BYTES + (block * 16 + (slot // 8) * 8 + (slot % 8) // 4 + 2 * part) * 32
              end
              # Exactly one uint per SIMD lane, followed by three shuffles.
              loaded = Array(UInt32).new(32) do |lane|
                if lane < 16
                  uint(dst, code + lane * 4)
                elsif lane < 24
                  uint(dst, code + 64 + (lane - 16) * 4)
                else
                  uint(dst, scale + (lane - 24) * 4)
                end
              end
              32.times do |lane|
                lo = (loaded[lane // 2] >> (16 * (lane % 2))) & 0xffff
                hi = (loaded[16 + lane // 4] >> (8 * (lane % 4))) & 255
                sc = ((loaded[24 + lane // 4] >> (8 * (lane % 4))).to_u8!).unsafe_as(Int8)
                verify_word(src, lo | (hi << 16), sc, lane, block, slot, part, signed, layout)
              end
            end
          end
        end
        32.times do |lane|
          source = subtile * NATIVE_TILE_BYTES + (lane * 48 + block) * 210 + 208
          if layout == :packet
            target = 4 * D_OFFSET + subtile * (48 * 64) + block * 64 + lane * 2
          else
            target = D_OFFSET + (block * 32 + lane) * 2
          end
          (dst[target] == src[source] && dst[target + 1] == src[source + 1]).should be_true
        end
      end
      mask_base = payload_bytes + subtile * 8
      uint(dst, mask_base).should eq((1_u32 << 0) | (1_u32 << 8))
      uint(dst, mask_base + 4).should eq((1_u32 << 23) | (1_u32 << 6))
    end
  end
end

describe "Dory2 sparse Q6 SIMD gather, bundled frames and packets" do
  it "reconstructs every physical tile value, scale, d and exceptional mask" do
    [:gather, :bundle, :packet].each do |layout|
      src = layout == :packet ? SparseQ6Physical.native_four : SparseQ6Physical.native
      [false, true].each do |signed|
        dst = SparseQ6Physical.pack(src, layout, signed)
        SparseQ6Physical.check(src, dst, layout, signed)
      end
    end
  end
end

describe "Dory2 sparse Q6 code layouts" do
  it "covers each code group once" do
    [:stripe, :plane, :original].each do |layout|
      seen = Array(Int32).new(32 * 24 * 4, 0)
      32.times do |sg|
        24.times do |k|
          4.times { |g| seen[sparse_group(layout, sg, k, g)] += 1 }
        end
      end
      seen.all? { |n| n == 1 }.should be_true
    end
  end

  it "maps every expanded stripe word to the same address with a shared window base" do
    32.times do |sg|
      32.times do |lane|
        stripe = (sg // 4) * (24 * 512) + (sg % 4) * 32 + lane
        24.times do |k|
          base = stripe + k * 512
          4.times do |g|
            (base + g * 128).should eq(sparse_group(:stripe, sg, k, g) * 32 + lane)
          end
        end
      end
    end
  end

  it "transposes 32 reduction columns without consuming padding in the residual tile" do
    [32, 33].each do |pitch|
      scratch = Array(Int32).new(32 * pitch, -1)
      32.times do |column|
        32.times do |lane|
          scratch[column * pitch + lane] = lane * 32 + column
        end
      end
      32.times do |output|
        actual = Array(Int32).new(32) { |lane| scratch[lane * pitch + output] }
        actual.should eq(Array(Int32).new(32) { |lane| output * 32 + lane })
        scratch[output * pitch + 32].should eq(-1) if pitch == 33
      end
    end
  end

  it "keeps four groups adjacent and bounds the code-group stride" do
    [:stripe, :plane, :original].each do |layout|
      stride = case layout
               when :stripe then 512
               when :plane  then 4096
               else              128
               end
      # Noncompact code groups contain 32 four-byte words.
      ((sparse_group(layout, 0, 0, 1) - sparse_group(layout, 0, 0, 0)) * 128).should eq(stride)
    end
    24.times do |k|
      4.times do |g|
        8.times do |stripe|
          first = sparse_group(:stripe, stripe * 4, k, g)
          4.times { |j| sparse_group(:stripe, stripe * 4 + j, k, g).should eq(first + j) }
        end
      end
    end
  end
end
