require "spec"
require "../src/ml/models/dory2/metal/ops"

private alias DoryOps = ML::Dory2::Metal::Ops
private alias DoryDecode = ML::Dory2::Metal::DecodeUnpack

# Mirror the shader's logical tile mapping, then check physical row ownership
# against the six independent projection dimensions.
private def q4_gdp_schedule(v_q6 : Bool) : Array(Int32)
  rows = DoryDecode::GDP_ROWS
  threads = v_q6 ? DoryOps::GDP_MIXED_THREADS : DoryOps::GDP_DECODE_THREADS
  tile = 2 * rows
  v_tiles = v_q6 ? 9216 // 6 : 0
  tiles = v_q6 ? v_tiles + (1536 + 512 + 3072 + 96 + 288) // tile : 14720 // tile
  groups = tiles * 64 // threads
  (tiles * 64 % threads).should eq(0)
  (tiles % 16).should eq(0) if {{ flag?(:dory2_gdp_tile) }}
  seen = Array(Int32).new(14720, 0)
  groups.times do |group|
    (threads // 32).times do |simd|
      logical, lane = if threads == 32
                        {group // 2, group % 2}
                      elsif threads == 128
                        {group * 2 + simd // 2, simd % 2}
                      else
                        {group, simd}
                      end
      logical = (logical % 16) * (tiles // 16) + logical // 16 if {{ flag?(:dory2_gdp_tile) }}
      if v_q6 && DoryDecode::GDP_WEAVE
        suffix = tiles - v_tiles
        logical = if logical >= 2 * suffix
                    logical - suffix
                  elsif logical.even?
                    logical // 2
                  else
                    v_tiles + logical // 2
                  end
      end
      if v_q6 && logical < v_tiles
        first = (logical * 2 + lane) * 3
        count = 3
      else
        first = (v_q6 ? 9216 : 0) + (logical - v_tiles) * tile + lane * rows
        count = rows
      end
      # Every SIMD stays inside a single projection, including the V/K
      # transition and the two narrow SSM outputs.
      boundaries = {0, 9216, 10752, 11264, 14336, 14432, 14720}
      projection = (0...6).find { |i| first < boundaries[i + 1] }
      projection.should_not be_nil
      index = projection.not_nil!
      (first >= boundaries[index]).should be_true
      (first + count <= boundaries[index + 1]).should be_true
      count.times { |r| seen[first + r] += 1 }
    end
  end
  seen
end

describe "Dory2 native Q4_K decode schedule" do
  it "selects independent row counts and preserves SIMD thread counts" do
    DoryDecode::UP_ROWS.should eq({{ flag?(:dory2_q4_up1) ? 1 : (flag?(:dory2_q4_up4) ? 4 : 2) }})
    DoryDecode::GDP_ROWS.should eq({{ flag?(:dory2_q4_gdp1) ? 1 : (flag?(:dory2_q4_gdp4) ? 4 : 2) }})
    DoryDecode::DOT_Q4.should eq({{ flag?(:dory2_dot_q4) }})
    DoryDecode::MODES[:short_up].should eq({{ flag?(:dory2_short_up) }})
    DoryDecode::MODES[:short_gdp].should eq({{ flag?(:dory2_short_gdp) }})
    DoryDecode::MODES[:direct_up].should eq({{ flag?(:dory2_direct_up) }})
    DoryDecode::MODES[:direct_gdp].should eq({{ flag?(:dory2_direct_gdp) }})
    DoryDecode::MODES[:fixed_q4].should eq({{ flag?(:dory2_fixed_q4) }})
    DoryDecode::MODES[:packed_q4].should eq({{ flag?(:dory2_packed_q4) }})
    DoryDecode::MODES[:packed_q6].should eq({{ flag?(:dory2_packed_q6) }})
    DoryDecode::MODES[:gdp_slim_simd].should eq({{ flag?(:dory2_gdp_slim_simd) }})
    DoryDecode::MODES[:packet6].should eq({{ flag?(:dory2_packet_sparse6) }})
    DoryDecode::MODES[:gdp_mixed_fast].should eq({{ flag?(:dory2_gdp_mixed_fast) }})
    DoryDecode::MODES[:residual_fast6].should eq({{ flag?(:dory2_residual_fast6) }})
    DoryDecode::MODES[:gdp_q4_uniform].should eq({{ flag?(:dory2_gdp_q4_uniform) }})
    DoryDecode::MODES[:gdp_q4_header_bcast].should eq({{ flag?(:dory2_gdp_q4_header_bcast) }})
    DoryDecode::MODES[:plane_base6].should eq({{ flag?(:dory2_plane_base_sparse6) }})
    DoryDecode::MODES[:gdp_weave].should eq({{ flag?(:dory2_gdp_weave) || flag?(:dory2_gdp_weave_pair) }})
    DoryDecode::MODES[:gdp_weave_pair].should eq({{ flag?(:dory2_gdp_weave_pair) }})
    DoryOps::UP_DECODE_THREADS.should eq({{ flag?(:dory2_up_trio) ? 96 : (flag?(:dory2_up_quad) ? 128 : (flag?(:dory2_solo_up) ? 32 : 64)) }})
    DoryOps::GDP_MIXED_THREADS.should eq({{ flag?(:dory2_gdp_weave_pair) }} ? 128 : DoryOps::GDP_DECODE_THREADS)
    DoryOps::GDP_DECODE_THREADS.should eq({{ flag?(:dory2_gdp_quad) ? 128 : (flag?(:dory2_solo_gdp) ? 32 : 64) }})
  end

  it "covers each FFN up row once with the configured SIMD schedule" do
    rows = DoryDecode::UP_ROWS
    threads = DoryOps::UP_DECODE_THREADS
    groups = 12288 // (rows * (threads // 32))
    seen = Array(Int32).new(12288, 0)
    groups.times do |group|
      (threads // 32).times do |simd|
        first = (group * (threads // 32) + simd) * rows
        rows.times { |r| seen[first + r] += 1 }
      end
    end
    seen.all? { |visits| visits == 1 }.should be_true
  end

  it "covers all GDP rows once with either Q4 V or a Q6 V prefix" do
    [false, true].each do |v_q6|
      q4_gdp_schedule(v_q6).all? { |visits| visits == 1 }.should be_true
    end
  end
end
