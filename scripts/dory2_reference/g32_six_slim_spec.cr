require "spec"
require "./g32_split"
require "./g32_compact"
require "./g32_sources"

private SIX_SLIM_ENABLED = {{ flag?(:dory2_six_slim) }}

private def six_slim_sources : Bytes
  rows = 97
  source = Bytes.new(rows * Dory2Reference::G32::Compact::SOURCE_ROW, 0_u8)
  rows.times do |row|
    linear_count = row
    12.times do |block|
      base = row * 1728 + block * 144
      gaussian_block = (block * 8...block * 8 + 8).any? { |id| id >= linear_count }
      source[base] = 0x00_u8
      source[base + 1] = (gaussian_block ? 0xb8_u8 : 0x38_u8)
      source[base + 2] = 0x00_u8
      source[base + 3] = 0x38_u8

      8.times do |group|
        id = block * 8 + group
        gaussian = id >= linear_count
        scale = gaussian ? 1 : 8
        minimum = gaussian ? 3 : 7
        if group < 4
          source[base + 4 + group] = scale.to_u8
          source[base + 8 + group] = minimum.to_u8
        else
          k = group - 4
          source[base + 4 + k] |= ((scale >> 4) << 6).to_u8
          source[base + 8 + k] |= ((minimum >> 4) << 6).to_u8
          source[base + 12 + k] = ((scale & 15) | ((minimum & 15) << 4)).to_u8
        end

        shift = (group & 1) * 4
        packed = base + 16 + (group // 2) * 32
        32.times do |lane|
          code = (id * 17 + lane * 5 + row * 3) & 15
          source[packed + lane] |= (code << shift).to_u8
        end
      end
    end
  end
  source
end

private def six_slim_expand(packed : Bytes) : Bytes
  raise ArgumentError.new("Incomplete Six Slim rows") unless packed.size > 0 && packed.size % Dory2Reference::G32::Compact::ROW_BYTES == 0
  rows = packed.size // Dory2Reference::G32::Compact::ROW_BYTES
  restored = Bytes.new(rows * Dory2Reference::G32::Split::ROW_BYTES)
  rows.times do |row|
    source = packed[row * Dory2Reference::G32::Compact::ROW_BYTES, Dory2Reference::G32::Compact::ROW_BYTES]
    target = restored[row * Dory2Reference::G32::Split::ROW_BYTES, Dory2Reference::G32::Split::ROW_BYTES]
    linear_count = source[60].to_i
    target[0, 48].copy_from(source[0, 48])

    linear = [] of Int32
    gaussian = [] of Int32
    96.times do |id|
      ((source[48 + id // 8] >> (id % 8)) & 1 == 0 ? linear : gaussian) << id
    end
    (linear + gaussian).each_with_index do |id, index|
      target[48 + index] = id.to_u8
      pair = 64 + (index // 2) * 3
      descriptor = if index.even?
                     source[pair].to_i | ((source[pair + 1].to_i & 15) << 8)
                   else
                     (source[pair + 1].to_i >> 4) | (source[pair + 2].to_i << 4)
                   end
      descriptor |= (linear_count & 15) << 12 if index == 0
      descriptor |= (linear_count >> 4) << 12 if index == 1
      target[144 + index * 2] = (descriptor & 255).to_u8
      target[145 + index * 2] = ((descriptor >> 8) & 255).to_u8
    end
    target[336, 1536].copy_from(source[208, 1536])
  end
  restored
end

describe "G32 Six slim packing" do
  it "preserves the exact split stream and code order at all linear counts" do
    raw = six_slim_sources
    original = raw.dup
    slim = Bytes.new(97 * Dory2Reference::G32::Compact::ROW_BYTES, 0xa5_u8)
    split = Bytes.new(97 * Dory2Reference::G32::Split::ROW_BYTES)

    Dory2Reference::G32::Compact.pack!(raw, slim)
    Dory2Reference::G32::Split.pack!(raw, split)

    raw.should eq(original)
    six_slim_expand(slim).should eq(split)
    slim.size.should eq(97 * Dory2Reference::G32::Compact::ROW_BYTES)
    97.times do |row|
      slim[row * Dory2Reference::G32::Compact::ROW_BYTES + 60].should eq(row.to_u8)
    end
    (12_288 * Dory2Reference::G32::Compact::ROW_BYTES).should eq(21_430_272)
  end

  it "shares the final wave only in opted-in Six Stripe builds" do
    tag = "#define DORY2_G32_FINAL_WAVE 1"
    enabled = {{ flag?(:dory2_g32_final_wave) && !flag?(:dory2_six_slim) }}
    Dory2Reference::G32::Sources::SIX.includes?(tag).should eq(enabled)
    Dory2Reference::G32::Sources::TRANSITION.should_not contain(tag)
    Dory2Reference::G32::Sources::STRIPE.should_not contain(tag)
  end

  it "selects a slim Six source without changing transition or default layout" do
    source = Dory2Reference::G32::Sources::SIX
    source.should contain("kernel void dory2_g32_six_up")
    source.should contain("#define DORY2_G32_SIX 1")
    transition = Dory2Reference::G32::Sources::TRANSITION
    transition.should contain("#define DORY2_G32_TRANSITION 1")
    transition.should contain("#define DORY2_G32_STRIPE 1")
    if {{ flag?(:dory2_six_fold) }}
      source.should contain("#define DORY2_G32_SIX_FOLD 1")
      source.should contain("#define DORY2_G32_TRANSITION 1")
    elsif SIX_SLIM_ENABLED
      source.should contain("#define DORY2_G32_STREAM 1")
      source.should_not contain("#define DORY2_G32_STRIPE 1")
      source.should_not contain("#define DORY2_G32_WIDE 1")
    else
      source.should contain("#define DORY2_G32_STRIPE 1")
      source.should contain("#define DORY2_G32_WIDE 1")
    end
  end
end
