require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/tree_coulomb"

private alias HybridTree = ML::Physics::TreeCoulomb
private alias HybridPair = ML::Physics::HarmonicWindow::PairException

{% unless flag?(:cpu_only) %}
  # Test-only observation of the GPU's per-Morton-rank ownership counters.
  class ML::Physics::TreeCoulomb
    def hybrid_spec_tallies
      @buffers[:tallies].contents.as(UInt32*).to_slice(4*@n).to_a
    end
  end
{% end %}

private def hybrid_oracle(x, q, pairs)
  f = Array.new(x.size, 0.0)
  energy = 0.0
  q.size.times do |i|
    (i + 1...q.size).each do |j|
      ex = pairs.find { |p| {p.a, p.b}.minmax == {i, j} }
      product = ex ? ex.charge_product : q[i].to_f64 * q[j]
      next if product.zero?
      d = Array.new(3) { |k| x[3*i + k].to_f64 - x[3*j + k] }
      r2 = d.sum { |v| v*v }
      e = 138.93545764438198 * product / Math.sqrt(r2)
      energy += e
      3.times do |k|
        f[3*i + k] += e*d[k]/r2
        f[3*j + k] -= e*d[k]/r2
      end
    end
  end
  {f, energy}
end

private def hybrid_compare(result, forces, energy)
  norm = Math.sqrt(forces.sum { |v| v*v })
  delta = Math.sqrt(forces.each_with_index.sum { |v, i| (v - result.forces[i])**2 })
  delta.should be <= Math.max(2e-5, norm * 4e-6)
  result.energy.should be_close(energy, Math.max(2e-5, energy.abs * 4e-6))
end

describe "hybrid mutual Coulomb near pairs" do
  it "requires positive mutual opening and rejects target grouping" do
    q = [1_f32, -1_f32]
    expect_raises(ArgumentError) { HybridTree.new(q, near_mode: :hybrid) }
    expect_raises(ArgumentError) { HybridTree.new(q, mutual: true, theta: 0.0, near_mode: :hybrid) }
    expect_raises(ArgumentError) { HybridTree.new(q, mutual: true, near_mode: :hybrid, group_targets: 4) }
  end

  {% unless flag?(:cpu_only) %}
    it "dispatches a positive mutual hybrid evaluation" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      solver = HybridTree.new([1_f32, -1_f32], mutual: true, theta: 0.01, depth: 2, near_mode: :hybrid)
      begin
        result = solver.evaluate([0_f32, 0_f32, 0_f32, 1_f32, 0_f32, 0_f32])
        result.direct_interactions.should eq(2)
        result.energy.should be_close(-138.93545764438198, 1e-4)
        result.forces[0].should be_close(138.93545764438198, 1e-4)
        result.forces[3].should be_close(-138.93545764438198, 1e-4)
      ensure
        solver.close
      end
    end

    it "routes full leaf occupancies at both thresholds and preserves absolute exceptions" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      sizes = [15, 16, 32, 33]
      x = sizes.each_with_index.flat_map do |size, group|
        (0...size).flat_map { |i| [group.to_f32 + i*0.01_f32, 0_f32, 0_f32] }
      end.to_a
      q = Array.new(96) { |i| (i.even? ? 0.1_f32 : -0.15_f32) }
      pairs = [HybridPair.new(1, 0, 0.25, 0.0, 0.0),
               HybridPair.new(15, 16, 0.0, 0.0, 0.0),
               HybridPair.new(31, 15, -0.125, 0.0, 0.0),
               HybridPair.new(95, 0, 0.375, 0.0, 0.0)]
      # Small theta opens every pair, making the dense/sparse split exact.
      solver = HybridTree.new(q, mutual: true, theta: 0.01, depth: 2, near_mode: :hybrid,
        exceptions: pairs, index_exceptions: true, reuse_skin_nm: 0.001)
      begin
        f, e = hybrid_oracle(x, q, pairs)
        2.times do |step|
          result = solver.evaluate(x, force_rebuild: step == 1)
          result.rebuilt.should be_true
          result.accepted_cells.should eq(0)
          result.direct_interactions.should eq(96*95)
          hybrid_compare(result, f, e)
          tally = solver.hybrid_spec_tallies
          rank = 0
          sizes.each_with_index do |size, group|
            dense = group.in?(1, 2)
            size.times do |local|
              expected_out = dense ? (size - local - 1 + (group == 1 ? 32 : 0)) : 0
              expected_in = dense ? (local + (group == 2 ? 16 : 0)) : 0
              k = 4*rank
              tally[k].should eq(expected_out)
              tally[k + 1].should eq(expected_in)
              tally[k + 2].should eq(0)
              tally[k + 3].should eq(dense ? 96 - 48 : 95)
              rank += 1
            end
          end
        end
        hit = solver.evaluate(x)
        hit.rebuilt.should be_false
        hybrid_compare(hit, f, e)
      ensure
        solver.close
      end
    end

    it "recovers after a singular pair and skips a zero-product coincidence" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = [0, 0, 0, 0, 0, 0, 1, 0, 0].map(&.to_f32)
      q = [1_f32, -1_f32, 0.5_f32]
      pairs = [HybridPair.new(0, 1, 0.0, 0.0, 0.0)]
      excluded = HybridTree.new(q, mutual: true, theta: 0.01, depth: 2, near_mode: :hybrid, exceptions: pairs)
      singular = HybridTree.new(q, mutual: true, theta: 0.01, depth: 2, near_mode: :hybrid)
      begin
        f, e = hybrid_oracle(x, q, pairs)
        hybrid_compare(excluded.evaluate(x), f, e)
        expect_raises(ML::Physics::HarmonicWindow::SingularPair) { singular.evaluate(x) }
        x[3] = 0.25_f32
        f, e = hybrid_oracle(x, q, [] of HybridPair)
        hybrid_compare(singular.evaluate(x), f, e)
      ensure
        excluded.close
        singular.close
      end
    end

    it "rewalks overflowing near ranges without losing exceptions" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = [0_f32, 0_f32, 0_f32]
      pairs = [] of HybridPair
      512.times do |i|
        x.concat([i % 8, (i // 8) % 8, i // 64].map { |v| i == 511 ? 32_f32 : 24.5_f32 + v })
        pairs << HybridPair.new(i + 1, 0, 0.25, 0.0, 0.0) if i.even? || i < 32
      end
      q = Array.new(513, 0_f32)
      solver = HybridTree.new(q, mutual: true, near_mode: :hybrid, exceptions: pairs,
        index_exceptions: true, reuse_skin_nm: 0.005)
      direct = HybridTree.new(q, theta: 0.0, exceptions: pairs)
      begin
        expected = direct.evaluate(x)
        2.times do |i|
          result = solver.evaluate(x)
          result.rebuilt.should eq(i.zero?)
          result.accepted_cells.should be > 0
          hybrid_compare(result, expected.forces.map(&.to_f64), expected.energy)
        end
      ensure
        solver.close
        direct.close
      end
    end

    it "matches resident integration across skin hits and rebuilds" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = [0, 0, 0, 0.2, 0.12, 0, 0.3, 0, 8, 8, 8, 8, 8.3, 8, 8, 7.9, 7.8, 8].map(&.to_f32)
      q = [0.5, 0.5, -0.25, -0.5, 0.25, -0.5].map(&.to_f32)
      pairs = [HybridPair.new(0, 1, -0.125, 0.0, 0.0), HybridPair.new(4, 0, 0.0, 0.0, 0.0)]
      hybrid = HybridTree.new(q, mutual: true, near_mode: :hybrid, exceptions: pairs,
        index_exceptions: true, reuse_skin_nm: 0.005)
      symmetric = HybridTree.new(q, mutual: true, near_mode: :symmetric, exceptions: pairs,
        index_exceptions: true, reuse_skin_nm: 0.005)
      begin
        v = Array.new(x.size, 0_f32)
        v[0] = 100_f32
        masses = Array.new(q.size, 12_f32)
        actual = hybrid.run_resident(x, v, masses, 4, 0.001)
        expected = symmetric.run_resident(x, v, masses, 4, 0.001)
        actual.frames.count(&.rebuilt).should be > 1
        actual.frames.each_with_index do |frame, i|
          other = expected.frames[i]
          frame.rebuilt.should eq(other.rebuilt)
          hybrid_compare(frame, other.forces.map(&.to_f64), other.energy)
          frame.positions.each_with_index { |v, k| v.should be_close(other.positions[k], 2e-5) }
          frame.velocities.each_with_index { |v, k| v.should be_close(other.velocities[k], 2e-5) }
        end
      ensure
        hybrid.close
        symmetric.close
      end
    end

    it "retains dense reactions across a target batch seam" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      # The final 16-site leaf straddles rank 8192. The other leaf is
      # deliberately too large for dense routing and carries no charge.
      low = 8184
      high = 16
      x = (0...low).flat_map { |i| [i*0.00001_f32, 0_f32, 0_f32] }
      x.concat((0...high).flat_map { |i| [100_f32 + i*0.1_f32, 0_f32, 0_f32] })
      q = Array.new(low, 0_f32) + Array.new(high) { |i| i.even? ? 0.1_f32 : -0.1_f32 }
      solver = HybridTree.new(q, mutual: true, near_mode: :hybrid)
      begin
        f, e = hybrid_oracle(x[3*low..], q[low..], [] of HybridPair)
        expected = Array.new(3*low, 0.0) + f
        result = solver.evaluate(x)
        result.command_buffers.should eq(2)
        hybrid_compare(result, expected, e)
        tally = solver.hybrid_spec_tallies
        (0...q.size).sum { |i| tally[4*i].to_i64 }.should eq(120)
        (0...q.size).sum { |i| tally[4*i + 1].to_i64 }.should eq(120)
      ensure
        solver.close
      end
    end
  {% end %}
end
