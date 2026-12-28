require "spec"
require "./g32_sources"

# Emulate the SIMD producer and packed comparisons used by Six Fold.
private def fold_high(group : Int32, cuts : UInt32, fifth : Int32, count : Int32) : Int32
  linear = group < count
  rank = linear ? group : group - count
  thresholds = linear ? cuts : 0x40302010_u32 - cuts
  marked = (0x80808080_u32 | (rank.to_u32 * 0x01010101_u32)) - thresholds
  passed = 0
  4.times { |byte| passed += 1 if (marked & (0x80_u32 << (8 * byte))) != 0 }
  passed + (rank >= (linear ? fifth : 80 - fifth) ? 1 : 0)
end

describe "G32 Six Fold" do
  it "recovers every stream ID from SIMD producers for all linear counts" do
    random = Random.new(0x32f01d_u64)
    97.times do |count|
      4.times do
        ids = (0...96).to_a
        95.downto(1) do |i|
          j = random.rand(i + 1)
          ids[i], ids[j] = ids[j], ids[i]
        end
        linear = ids.first(count).sort
        gaussian = ids.skip(count).sort
        stream = linear + gaussian
        cuts = Array(Int32).new(5) { |i| linear.count { |id| id < 16 * (i + 1) } }
        packed_cuts = 0_u32
        4.times { |i| packed_cuts |= cuts[i].to_u32 << (8 * i) }
        producers = Array(UInt32).new(32) do |lane|
          h0 = fold_high(lane, packed_cuts, cuts[4], count)
          h1 = fold_high(lane + 32, packed_cuts, cuts[4], count)
          h2 = fold_high(lane + 64, packed_cuts, cuts[4], count)
          h0.to_u32 | (h1.to_u32 << 6) | (h2.to_u32 << 12)
        end
        16.times do |slot|
          packed = producers[slot] | (producers[slot + 16] << 3)
          6.times do |wave|
            group = slot + 16 * wave
            recovered = ((packed >> (3 * wave)) & 7).to_i
            recovered.should eq(stream[group] >> 4)
          end
        end
      end
    end
  end

  it "selects the fold shader only when requested" do
    source = Dory2Reference::G32::Sources::SIX
    source.includes?("#define DORY2_G32_SIX_FOLD 1").should eq({{ flag?(:dory2_six_fold) }})
    Dory2Reference::G32::Sources::TRANSITION.should_not contain("#define DORY2_G32_SIX_FOLD 1")
  end
end
