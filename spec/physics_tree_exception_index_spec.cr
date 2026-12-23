require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/tree_coulomb"

private alias IndexedTree = ML::Physics::TreeCoulomb
private alias IndexedPair = ML::Physics::HarmonicWindow::PairException

# Original IDs alternate between distant cells; a reorder changes their Morton
# ranks without changing the exception endpoint IDs.
private def index_fixture
  n = 96
  xyz = Array(Float32).new(3*n)
  n.times do |i|
    local = i // 4
    xyz << (8.0*(i % 4) + 0.09*(local % 4)).to_f32
    xyz << (0.09*((local // 4) % 3)).to_f32
    xyz << (0.09*(local // 12)).to_f32
  end
  charges = Array.new(n) { |i| i.even? ? 0.5_f32 : -0.375_f32 }
  {xyz, charges}
end

private def index_matches(actual, expected)
  actual.rebuilt.should eq(expected.rebuilt)
  actual.direct_interactions.should eq(expected.direct_interactions)
  actual.accepted_cells.should eq(expected.accepted_cells)
  actual.represented_interactions.should eq(expected.represented_interactions)
  actual.replayed_cells.should eq(expected.replayed_cells)
  actual.rewalked_cells.should eq(expected.rewalked_cells)
  actual.forces.size.should eq(expected.forces.size)
  # Equal keys can scatter in different orders even on two legacy builds.
  # Compare the whole vector, including directions, not a cancelled component.
  delta2 = expected.forces.each_with_index.sum { |v, i| (v.to_f64 - actual.forces[i])**2 }
  norm2 = expected.forces.sum { |v| v.to_f64**2 }
  Math.sqrt(delta2).should be <= Math.max(2e-5, 2e-6*Math.sqrt(norm2))
  actual.energy.should be_close(expected.energy, Math.max(1e-4, expected.energy.abs * 2e-6))
end

describe ML::Physics::TreeCoulomb do
  it "rejects an exception index without a positive mutual opening" do
    q = [0.5_f32, -0.5_f32]
    expect_raises(ArgumentError) { IndexedTree.new(q, index_exceptions: true) }
    expect_raises(ArgumentError) { IndexedTree.new(q, mutual: true, theta: 0.0, index_exceptions: true) }
  end

  {% unless flag?(:cpu_only) %}
    it "opens distant zero and nonzero exceptions rather than ignoring them" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      xyz, _ = index_fixture
      q = Array.new(96, 0_f32)
      q[0] = q[49] = 0.5_f32
      [{0.0, true}, {0.75, false}].each do |product, zero_exception|
        charges = zero_exception ? q : Array.new(96, 0_f32)
        pairs = [IndexedPair.new(49, 0, product, 0.0, 0.0)]
        plain = IndexedTree.new(charges, mutual: true, theta: 0.5)
        legacy = IndexedTree.new(charges, mutual: true, theta: 0.5, exceptions: pairs)
        indexed = IndexedTree.new(charges, mutual: true, theta: 0.5, exceptions: pairs, index_exceptions: true)
        begin
          absent = plain.evaluate(xyz)
          expected = legacy.evaluate(xyz)
          actual = indexed.evaluate(xyz)
          index_matches(actual, expected)
          delta = 3.times.sum { |axis| (absent.forces[axis].to_f64 - actual.forces[axis])**2 }
          delta.should be > 1e-8
          if zero_exception
            3.times { |axis| actual.forces[axis].abs.should be < 1e-5 }
          else
            actual.forces[0].abs.should be > 0.01
          end
        ensure
          plain.close
          legacy.close
          indexed.close
        end
      end
    end

    it "matches every mutual near mode across a skin hit and a reordered forced rebuild" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      xyz, q = index_fixture
      pairs = [IndexedPair.new(49, 0, 0.0, 0.0, 0.0),
               IndexedPair.new(0, 82, 0.25, 0.0, 0.0),
               IndexedPair.new(4, 0, -0.125, 0.0, 0.0),
               IndexedPair.new(95, 7, 0.0, 0.0, 0.0)]
      moved = xyz.dup
      moved[0] += 0.001_f32
      reordered = moved.dup
      3.times do |axis|
        reordered[axis], reordered[3 + axis] = reordered[3 + axis], reordered[axis]
      end
      [:baseline, :morton, :threadgroup, :morton_grouped, :morton_short, :morton_ranked, :morton_fused].each do |mode|
        width = mode.in?(:morton_grouped, :morton_short, :morton_ranked, :morton_fused) ? 2 : nil
        legacy = IndexedTree.new(q, mutual: true, theta: 0.5, near_mode: mode, group_targets: width,
          reuse_skin_nm: 0.005, exceptions: pairs)
        indexed = IndexedTree.new(q, mutual: true, theta: 0.5, near_mode: mode, group_targets: width,
          reuse_skin_nm: 0.005, exceptions: pairs, index_exceptions: true)
        begin
          [xyz, moved, reordered].each_with_index do |positions, step|
            force = step == 2
            expected = legacy.evaluate(positions, force_rebuild: force)
            actual = indexed.evaluate(positions, force_rebuild: force)
            expected.rebuilt.should eq(step != 1)
            index_matches(actual, expected)
          end
        ensure
          legacy.close
          indexed.close
        end
      end
    end

    it "matches empty and high-degree exception tables" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      xyz, q = index_fixture
      dense = (1...q.size).map do |j|
        IndexedPair.new(j, 0, j.even? ? 0.25 : 0.0, 0.0, 0.0)
      end
      [[] of IndexedPair, dense].each do |pairs|
        legacy = IndexedTree.new(q, mutual: true, theta: 0.5, exceptions: pairs, reuse_skin_nm: 0.005)
        indexed = IndexedTree.new(q, mutual: true, theta: 0.5, exceptions: pairs,
          reuse_skin_nm: 0.005, index_exceptions: true)
        begin
          2.times { index_matches(indexed.evaluate(xyz), legacy.evaluate(xyz)) }
        ensure
          legacy.close
          indexed.close
        end
      end
    end

    it "does not drop a fifth distinct partner merged across SIMD lanes" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      # Six sources share one leaf, each with one exception. No lane
      # overflows alone; only the union can spill. A repeated key must
      # not hide another destination. Only replacements exert forces.
      xyz = [] of Float32
      6.times { |i| xyz.concat([0.001_f32*i, 0_f32, 0_f32]) }
      5.times { |i| xyz.concat([20_f32, 4_f32*i, 20_f32]) }
      q = Array.new(11, 0_f32)
      [4, 5].each do |count|
        pairs = Array.new(6) { |i| IndexedPair.new(i, 6 + i % count, 0.25, 0.0, 0.0) }
        direct = IndexedTree.new(q, theta: 0.0, exceptions: pairs)
        legacy = IndexedTree.new(q, depth: 6, mutual: true, theta: 0.5, exceptions: pairs)
        indexed = IndexedTree.new(q, depth: 6, mutual: true, theta: 0.5, exceptions: pairs, index_exceptions: true)
        begin
          oracle = direct.evaluate(xyz)
          actual = indexed.evaluate(xyz)
          index_matches(actual, legacy.evaluate(xyz))
          actual.energy.should be_close(oracle.energy, 1e-5)
          oracle.forces.each_with_index { |v, i| actual.forces[i].should be_close(v, 1e-6) }
        ensure
          direct.close
          legacy.close
          indexed.close
        end
      end
    end

    it "preserves indexed exceptions when near ranges overflow" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      xyz = [0_f32, 0_f32, 0_f32]
      pairs = [] of IndexedPair
      512.times do |i|
        xyz.concat([i % 8, (i // 8) % 8, i // 64].map { |v| i == 511 ? 32_f32 : 24.5_f32 + v })
        pairs << IndexedPair.new(i + 1, 0, 0.25, 0.0, 0.0) if i.even?
      end
      q = Array.new(513, 0_f32)
      legacy = IndexedTree.new(q, mutual: true, exceptions: pairs, reuse_skin_nm: 0.005)
      indexed = IndexedTree.new(q, mutual: true, exceptions: pairs, reuse_skin_nm: 0.005,
        index_exceptions: true)
      begin
        2.times do
          expected = legacy.evaluate(xyz)
          expected.accepted_cells.should be > 0
          index_matches(indexed.evaluate(xyz), expected)
        end
      ensure
        legacy.close
        indexed.close
      end
    end

    it "keeps original exception IDs through a resident skin miss and spatial crossing" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      xyz = [0, 0, 0, 0.2, 0.12, 0, 0.3, 0, 8, 8, 8, 8, 8.3, 8, 8, 7.9, 7.8, 8].map(&.to_f32)
      q = [0.5, 0.5, -0.25, -0.5, 0.25, -0.5].map(&.to_f32)
      v = Array.new(xyz.size, 0_f32)
      v[0] = 100_f32
      pairs = [IndexedPair.new(0, 1, -0.125, 0.0, 0.0), IndexedPair.new(4, 0, 0.0, 0.0, 0.0)]
      legacy = IndexedTree.new(q, mutual: true, exceptions: pairs, reuse_skin_nm: 0.005)
      indexed = IndexedTree.new(q, mutual: true, exceptions: pairs, reuse_skin_nm: 0.005,
        index_exceptions: true)
      begin
        masses = Array.new(q.size, 12_f32)
        expected = legacy.run_resident(xyz, v, masses, 4, 0.001)
        actual = indexed.run_resident(xyz, v, masses, 4, 0.001)
        expected.frames.count(&.rebuilt).should be > 1
        expected.frames.last.positions[0].should be > expected.frames.last.positions[3]
        actual.frames.size.should eq(expected.frames.size)
        actual.frames.each_with_index do |frame, i|
          other = expected.frames[i]
          frame.rebuilt.should eq(other.rebuilt)
          frame.replayed_cells.should eq(other.replayed_cells)
          frame.rewalked_cells.should eq(other.rewalked_cells)
          frame.energy.should be_close(other.energy, Math.max(1e-4, other.energy.abs * 2e-6))
          [{frame.positions, other.positions}, {frame.velocities, other.velocities}, {frame.forces, other.forces}].each do |arrays|
            arrays[0].each_with_index do |value, k|
              value.should be_close(arrays[1][k], Math.max(2e-5, arrays[1][k].abs * 2e-6))
            end
          end
        end
      ensure
        legacy.close
        indexed.close
      end
    end
  {% end %}
end
