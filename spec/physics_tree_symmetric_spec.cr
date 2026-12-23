require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/tree_coulomb"

private alias SymTree = ML::Physics::TreeCoulomb
private alias SymPair = ML::Physics::HarmonicWindow::PairException

# Independent unordered-pair oracle: replacements are absolute products.
private def sym_oracle(x, q, pairs)
  f = Array.new(x.size, 0.0)
  energy = 0.0
  q.size.times do |i|
    (i + 1...q.size).each do |j|
      pair = pairs.find { |p| {p.a, p.b}.minmax == {i, j} }
      product = pair ? pair.charge_product : q[i].to_f64 * q[j]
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

private def sym_compare(actual, forces, energy)
  delta = Math.sqrt(forces.each_with_index.sum { |v, i| (v - actual.forces[i])**2 })
  norm = Math.sqrt(forces.sum { |v| v*v })
  delta.should be <= Math.max(2e-5, norm * 3e-6)
  actual.energy.should be_close(energy, Math.max(2e-5, energy.abs * 3e-6))
  # Normalize net force by the magnitude of all site forces, not a cancelled axis.
  3.times do |k|
    net = (0...forces.size//3).sum { |i| actual.forces[3*i + k].to_f64 }
    net.abs.should be <= Math.max(2e-5, norm * 3e-6)
  end
end

describe "symmetric mutual Coulomb near pairs" do
  it "rejects modes without a positive mutual opening or with target grouping" do
    q = [1_f32, -1_f32]
    expect_raises(ArgumentError) { SymTree.new(q, near_mode: :symmetric) }
    expect_raises(ArgumentError) { SymTree.new(q, mutual: true, theta: 0.0, near_mode: :symmetric) }
    expect_raises(ArgumentError) { SymTree.new(q, mutual: true, near_mode: :symmetric, group_targets: 4) }
  end

  {% unless flag?(:cpu_only) %}
    it "matches unordered forces and energy for same-leaf and cross-leaf replacements" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      # A partial leaf near the origin, plus points in distinct leaves.
      x = [0, 0, 0, 0.02, 0.01, 0, 0.04, 0, 0.01, 0.3, 0.02, 0,
           0.7, 0, 0.02, 1, 0.01, 0].map(&.to_f32)
      q = [1, -0.5, 0.25, -0.75, 0.5, -1].map(&.to_f32)
      pairs = [SymPair.new(1, 0, 0.0, 0.0, 0.0), SymPair.new(4, 2, -0.125, 0.0, 0.0)]
      solver = SymTree.new(q, mutual: true, theta: 0.35, depth: 2, near_mode: :symmetric,
        index_exceptions: true, exceptions: pairs, reuse_skin_nm: 0.005)
      begin
        f, e = sym_oracle(x, q, pairs)
        result = solver.evaluate(x)
        result.direct_interactions.should eq((q.size * (q.size - 1)).to_i64)
        result.accepted_cells.should eq(0)
        result.represented_interactions.should eq(result.direct_interactions)
        sym_compare(result, f, e)
        hit = solver.evaluate(x)
        hit.rebuilt.should be_false
        sym_compare(hit, f, e)
        solver.evaluate(x, force_rebuild: true).rebuilt.should be_true
      ensure
        solver.close
      end
    end

    it "skips coincident exclusions but reports nonzero singular pairs and recovers" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = [0, 0, 0, 0, 0, 0, 1, 0, 0].map(&.to_f32)
      q = [1_f32, -1_f32, 0.5_f32]
      pairs = [SymPair.new(0, 1, 0.0, 0.0, 0.0)]
      # Compare with the exact oracle only when the entire tree opens.
      excluded = SymTree.new(q, mutual: true, theta: 0.01, near_mode: :symmetric, exceptions: pairs)
      singular = SymTree.new(q, mutual: true, theta: 0.01, near_mode: :symmetric)
      begin
        f, e = sym_oracle(x, q, pairs)
        result = excluded.evaluate(x)
        result.accepted_cells.should eq(0)
        sym_compare(result, f, e)
        expect_raises(ML::Physics::HarmonicWindow::SingularPair) { singular.evaluate(x) }
        x[3] = 0.25_f32
        f, e = sym_oracle(x, q, [] of SymPair)
        recovered = singular.evaluate(x)
        recovered.accepted_cells.should eq(0)
        sym_compare(recovered, f, e)
      ensure
        excluded.close
        singular.close
      end
    end

    it "carries reactions across a split leaf and a two-row final command" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      n = 8194
      x = (0...n).flat_map { |i| [i == n - 1 ? 100_f32 : i*0.0001_f32, 0_f32, 0_f32] }
      q = Array.new(n, 0_f32)
      # Only the exception contributes. Its source is the last Morton rank.
      pair = SymPair.new(n - 1, 0, -0.5, 0.0, 0.0)
      solver = SymTree.new(q, mutual: true, near_mode: :symmetric, exceptions: [pair], index_exceptions: true)
      begin
        result = solver.evaluate(x)
        result.command_buffers.should eq(2)
        result.represented_interactions.should eq(n.to_i64*(n - 1))
        result.energy.should be_close(-138.93545764438198/200, 1e-6)
        result.forces[0].should be_close(138.93545764438198/20000, 1e-8)
        result.forces[-3].should eq(-result.forces[0])
        result.forces[1...-3].all?(&.zero?).should be_true
      ensure
        solver.close
      end
    end

    it "rewalks every leaf when alternating overrides overflow the range cache" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = [0_f32, 0_f32, 0_f32]
      pairs = [] of SymPair
      512.times do |i|
        x.concat([i % 8, (i // 8) % 8, i // 64].map { |v| i == 511 ? 32_f32 : 24.5_f32 + v })
        # Force >160 disjoint spans including some adjacent leaves.
        pairs << SymPair.new(i + 1, 0, 0.25, 0.0, 0.0) if i.even? || i < 32
      end
      q = Array.new(513, 0_f32)
      solver = SymTree.new(q, mutual: true, exceptions: pairs, reuse_skin_nm: 0.005,
        index_exceptions: true, near_mode: :symmetric)
      direct = SymTree.new(q, theta: 0.0, exceptions: pairs)
      begin
        expected = direct.evaluate(x)
        2.times do |i|
          result = solver.evaluate(x)
          result.rebuilt.should eq(i.zero?)
          result.accepted_cells.should be > 0
          sym_compare(result, expected.forces.map(&.to_f64), expected.energy)
        end
      ensure
        solver.close
        direct.close
      end
    end

    it "matches indexed fused traversal through skin hits, rebuilds and resident crossings" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = [0, 0, 0, 0.2, 0.12, 0, 0.3, 0, 8, 8, 8, 8, 8.3, 8, 8, 7.9, 7.8, 8].map(&.to_f32)
      q = [0.5, 0.5, -0.25, -0.5, 0.25, -0.5].map(&.to_f32)
      pairs = [SymPair.new(0, 1, -0.125, 0.0, 0.0), SymPair.new(4, 0, 0.0, 0.0, 0.0)]
      sym = SymTree.new(q, mutual: true, theta: 0.35, near_mode: :symmetric,
        index_exceptions: true, exceptions: pairs, reuse_skin_nm: 0.005)
      fused = SymTree.new(q, mutual: true, theta: 0.35, near_mode: :morton_fused, group_targets: 4,
        index_exceptions: true, exceptions: pairs, reuse_skin_nm: 0.005)
      begin
        moved = x.dup
        moved[0] += 0.001_f32
        crossed = moved.dup
        crossed[0], crossed[3] = crossed[3], crossed[0]
        [x, moved, crossed].each_with_index do |positions, step|
          actual = sym.evaluate(positions, profile_gpu: true, force_rebuild: step == 2)
          expected = fused.evaluate(positions, force_rebuild: step == 2)
          actual.gpu_seconds.not_nil!.should be > 0
          actual.rebuilt.should eq(step != 1)
          actual.direct_interactions.should eq(expected.direct_interactions)
          actual.accepted_cells.should eq(expected.accepted_cells)
          actual.represented_interactions.should eq(expected.represented_interactions)
          sym_compare(actual, expected.forces.map(&.to_f64), expected.energy)
        end
        v = Array.new(x.size, 0_f32)
        v[0] = 100_f32
        masses = Array.new(q.size, 12_f32)
        actual = sym.run_resident(x, v, masses, 4, 0.001, profile_gpu: true)
        expected = fused.run_resident(x, v, masses, 4, 0.001, profile_gpu: true)
        actual.gpu_seconds.not_nil!.should be > 0
        actual.frames.count(&.rebuilt).should be > 1
        actual.frames.last.positions[0].should be > actual.frames.last.positions[3]
        actual.frames.each_with_index do |frame, i|
          other = expected.frames[i]
          frame.rebuilt.should eq(other.rebuilt)
          sym_compare(frame, other.forces.map(&.to_f64), other.energy)
          frame.positions.each_with_index { |v, k| v.should be_close(other.positions[k], 2e-5) }
          frame.velocities.each_with_index { |v, k| v.should be_close(other.velocities[k], 2e-5) }
        end
      ensure
        sym.close
        fused.close
      end
    end
  {% end %}
end
