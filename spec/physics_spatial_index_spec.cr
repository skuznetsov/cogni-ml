require "spec"
require "../src/ml/physics/spatial_index"

private alias Spatial = ML::Physics::SpatialIndex

# Independent full enumeration: no cells, padding or GPU pair counts.
private def exhaustive_neighbors(x : Array(Float32), radius : Float64)
  pairs = [] of Tuple(Int32, Int32)
  n = x.size // 3
  n.times do |i|
    (i + 1...n).each do |j|
      d2 = 3.times.sum { |k| (x[i * 3 + k].to_f64 - x[j * 3 + k]) ** 2 }
      pairs << {i, j} if d2 <= radius ** 2
    end
  end
  pairs
end

private def check_neighbors(index, x, radius, skin, rebuild)
  result = index.update(x)
  result.rebuilt.should eq(rebuild)
  expected = exhaustive_neighbors(x, radius)
  result.pair_count.should eq(expected.size)
  result.candidate_count.should eq(exhaustive_neighbors(x, radius + skin).size) if rebuild
  index.pairs.sort.should eq(expected)
  counts = Array.new(x.size // 3, 0)
  expected.each { |i, _| counts[i] += 1 }
  index.active_counts.should eq(counts)
end

describe ML::Physics::SpatialIndex do
  it "validates dimensions and finite distances before allocating any device storage" do
    expect_raises(ArgumentError) { Spatial.new(0, cutoff: 1.0, skin: 0.1, capacity: 4) }
    expect_raises(ArgumentError) { Spatial.new(2, cutoff: Float64::NAN, skin: 0.1, capacity: 4) }
    expect_raises(ArgumentError) { Spatial.new(2, cutoff: 1.0, skin: -0.1, capacity: 4) }
    expect_raises(ArgumentError) { Spatial.new(2, cutoff: 1.0, skin: 0.1, capacity: 0) }
    expect_raises(ArgumentError) { Spatial.new(Int32::MAX, cutoff: 1.0, skin: 0.1, capacity: 4) }
  end

  {% if flag?(:cpu_only) %}
    it "never substitutes a CPU neighbor search" do
      expect_raises(Exception, /Metal disabled/) { Spatial.new(2, cutoff: 1.0, skin: 0.5, capacity: 1) }
    end
  {% else %}
    it "matches every pair across negative cells, coincident positions, hash aliases and dense rows" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      index = Spatial.new(401, cutoff: 1.0, skin: 0.25, capacity: 81000)
      begin
        rng = Random.new(7123)
        x = Array.new(393 * 3) { (rng.rand(-80..80) / 16).to_f32 }
        x.concat([-1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 256, 0, 0, 257, 0, 0, -256, 0, 0, -255, 0, 0].map(&.to_f32))
        check_neighbors(index, x, 1.0, 0.25, true)
        check_neighbors(index, x, 1.0, 0.25, false)
        check_neighbors(index, Array.new(x.size, 0_f32), 1.0, 0.25, true)
      ensure
        index.close
      end
    end

    it "filters the padding on reuse and tests cumulative, not per-frame, displacement" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      index = Spatial.new(4, cutoff: 1.0, skin: 0.5, capacity: 6)
      begin
        x = [0, 0, 0, 1.25, 0, 0, 2.25, 0, 0].map(&.to_f32)
        check_neighbors(index, x, 1.0, 0.5, true)
        index.pairs.should eq([{1, 2}])
        x[0], x[3] = 0.125_f32, 1.125_f32
        check_neighbors(index, x, 1.0, 0.5, false)
        index.pairs.should eq([{0, 1}])
        x[0] = 0.25_f32
        check_neighbors(index, x, 1.0, 0.5, true)
        index.update(x, force_rebuild: true).rebuilt.should be_true
        x.concat([0.5_f32, 0_f32, 0_f32])
        check_neighbors(index, x, 1.0, 0.5, true)
        check_neighbors(index, x.first(3), 1.0, 0.5, true)
      ensure
        index.close
      end
    end

    it "finds previously unlisted pairs after large jumps and handles repeated small motions" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      index = Spatial.new(179, cutoff: 1.0, skin: 0.5, capacity: 16000)
      begin
        rng = Random.new(2709)
        x = Array.new(179 * 3) { (rng.rand(-128..128) / 32).to_f32 }
        reference = x.dup
        24.times do |step|
          x.map! { |v| v + rng.rand(-1..1) / 32_f32 }
          x[3, 3] = x.first(3) if step == 12
          rebuild = step == 0 || 179.times.any? do |i|
            3.times.sum { |k| (x[3*i + k] - reference[3*i + k]) ** 2 } >= 0.25 ** 2
          end
          check_neighbors(index, x, 1.0, 0.5, rebuild)
          reference = x.dup if rebuild
        end
      ensure
        index.close
      end
    end

    it "accepts the exact closed radius and always rebuilds with zero padding" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      index = Spatial.new(5, cutoff: 1.0, skin: 0.0, capacity: 2)
      begin
        x = [-1, 0, 0, 0, 0, 0, 4.125, 0, 0, 5.125, 0, 0, 6.25, 0, 0].map(&.to_f32)
        2.times { check_neighbors(index, x, 1.0, 0.0, true) }
        expect_raises(ArgumentError) { index.update([10000_f32, 0_f32, 0_f32]) }
        expect_raises(ArgumentError) { index.update([Float32::INFINITY, 0_f32, 0_f32]) }
      ensure
        index.close
      end
    end

    it "lets a Metal consumer use active row lengths without copying the padded list" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      source = <<-METAL
      #include <metal_stdlib>
      using namespace metal;
      kernel void sum_neighbors(device const uint2 *rows [[buffer(0)]],
                                device const uint *counts [[buffer(1)]],
                                device const uint *ids [[buffer(2)]],
                                device uint *sums [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
          uint sum = 0;
          for (uint k = 0; k < counts[i]; ++k) sum += ids[rows[i].x + k];
          sums[i] = sum;
      }
      METAL
      consumer = ML::Metal::ComputePipeline.new("sum_neighbors", source)
      sums = ML::MetalBuffer.new(16_i64)
      index = Spatial.new(4, cutoff: 1.0, skin: 1.0, capacity: 6)
      begin
        x = [0, 0, 0, 1.25, 0, 0, 1.5, 0, 0, 0.5, 0, 0].map(&.to_f32)
        index.update(x)
        x[0] = 0.25_f32
        index.update(x).rebuilt.should be_false
        index.with_active_rows do |n, rows, counts, ids|
          graph = ML::Metal::ComputeGraph.new
          graph.add_op(consumer) do |op|
            op.buffer(rows, 0).buffer(counts, 1).buffer(ids, 2)
            op.buffer(sums, 3, ML::Metal::BufferAccess::Write)
            op.dispatch_1d(n)
          end
          graph.compile!
          cmd = ML::Metal::CommandBuffer.new
          graph.encode(cmd)
          cmd.commit_and_wait
        end
        sums.contents.as(UInt32*).to_slice(4).to_a.should eq([4, 5, 3, 0])
      ensure
        index.close
        sums.release
      end
    end

    it "refuses truncated results, recovers via rebuild and rejects invalid inputs and use after close" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      index = Spatial.new(4, cutoff: 1.0, skin: 0.5, capacity: 1)
      x = [0, 0, 0, 1, 0, 0, 3, 0, 0].map(&.to_f32)
      begin
        expect_raises(Exception, /no valid/) { index.pairs }
        check_neighbors(index, x, 1.0, 0.5, true)
        expect_raises(Spatial::CapacityExceeded) { index.update(Array.new(9, 0_f32)) }
        expect_raises(Exception, /no valid/) { index.active_counts }
        check_neighbors(index, x, 1.0, 0.5, true)
        expect_raises(ArgumentError) { index.update([Float32::NAN, 0_f32, 0_f32]) }
        expect_raises(ArgumentError) { index.update(x.first(5)) }
        expect_raises(ArgumentError) { index.update(Array.new(15, 0_f32)) }
      ensure
        index.close
      end
      expect_raises(Exception, /closed/) { index.update(x) }
    end
  {% end %}
end
