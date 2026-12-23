require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/tree_coulomb"

private alias PackingTree = ML::Physics::TreeCoulomb
private alias PackingPair = ML::Physics::HarmonicWindow::PairException
private PACKED_TREE_MODES  = [:morton, :morton_grouped, :threadgroup]
private GROUPED_TREE_MODES = [:morton_grouped, :morton_short, :morton_ranked, :morton_fused]
private GROUP_TARGETS      = [2, 4, 8, 16]

private def each_packing_solver(q, *, reuse_skin_nm = 0.0, exceptions = [] of PackingPair, &)
  PACKED_TREE_MODES.each do |mode|
    solver = PackingTree.new(q, mutual: true, near_mode: mode, reuse_skin_nm: reuse_skin_nm, exceptions: exceptions)
    begin
      yield solver
    ensure
      solver.close
    end
  end
  GROUPED_TREE_MODES.each do |mode|
    GROUP_TARGETS.each do |width|
      solver = PackingTree.new(q, mutual: true, near_mode: mode, group_targets: width,
        reuse_skin_nm: reuse_skin_nm, exceptions: exceptions)
      begin
        yield solver
      ensure
        solver.close
      end
    end
  end
  solver = PackingTree.new(q, mutual: true, near_mode: :morton_short,
    reuse_skin_nm: reuse_skin_nm, exceptions: exceptions)
  begin
    yield solver
  ensure
    solver.close
  end
end

# Original IDs deliberately alternate between spatially coherent clusters.
# The odd total exercises a partial four-target group and a partial tile.
private def packing_fixture
  n = 303
  x = Array(Float32).new(3*n)
  q = Array(Float32).new(n)
  n.times do |i|
    p = (i*137) % n
    group, local = if p < 145
                     {0, p}
                   elsif p < 282
                     {1, p - 145}
                   else
                     {2, p - 282}
                   end
    x << (20*group + 0.35*(local % 6)).to_f32
    x << (20*group + 0.35*((local // 6) % 6)).to_f32
    x << (20*group + 0.35*(local // 36)).to_f32
    q << (i.even? ? 0.5_f32 : -0.375_f32)
  end
  pairs = [PackingPair.new(17, 0, 0.0, 0.0, 0.0),
           PackingPair.new(281, 4, -0.4, 0.0, 0.0),
           PackingPair.new(302, 11, 0.25, 0.0, 0.0)]
  {x, q, pairs}
end

private def packing_forces_close(actual, expected)
  actual.size.should eq(expected.size)
  error = expected.each_with_index.sum { |v, i| (v.to_f64 - actual[i])**2 }
  norm = expected.sum { |v| v.to_f64**2 }
  Math.sqrt(error / norm).should be < 5e-6
end

# One dense leaf and many sparse leaves, interleaved in original-ID order.
# Exceptions open alternating distant leaves for the dense target, creating
# short, noncontiguous cached ranges alongside the long dense range.
private def packing_mixed_spans_fixture
  n = 257
  ids = Array.new(n, 0)
  x = Array(Float32).new(3*n)
  q = Array(Float32).new(n)
  n.times do |i|
    p = (i*137) % n
    ids[p] = i
    if p < 80
      x << (0.08 + 0.012*(p % 5)).to_f32
      x << (0.08 + 0.012*((p // 5) % 4)).to_f32
      x << (0.08 + 0.012*(p // 20)).to_f32
    else
      cluster = (p - 80) // 3 + 1
      lane = (p - 80) % 3
      x << (0.08 + 0.75*(cluster % 4) + 0.009*lane).to_f32
      x << (0.08 + 0.75*((cluster // 4) % 4) + 0.006*lane).to_f32
      x << (0.08 + 0.75*(cluster // 16) + 0.003*lane).to_f32
    end
    q << (i.even? ? 0.5_f32 : -0.375_f32)
  end
  pairs = [PackingPair.new(ids[0], ids[79], 0.0, 0.0, 0.0),
           PackingPair.new(ids[82], ids[84], -0.25, 0.0, 0.0)]
  1.step(to: 59, by: 2) do |cluster|
    p = 80 + 3*(cluster - 1)
    pairs << PackingPair.new(ids[p], ids[0], cluster % 4 == 1 ? 0.0 : 0.25, 0.0, 0.0)
  end
  {x, q, pairs}
end

private def packing_results_close(actual, expected)
  actual.direct_interactions.should eq(expected.direct_interactions)
  actual.accepted_cells.should eq(expected.accepted_cells)
  actual.represented_interactions.should eq(expected.represented_interactions)
  actual.rebuilt.should eq(expected.rebuilt)
  actual.replayed_cells.should eq(expected.replayed_cells)
  actual.rewalked_cells.should eq(expected.rewalked_cells)
  packing_forces_close(actual.forces, expected.forces)
  actual.energy.should be_close(expected.energy, Math.max(1e-4, expected.energy.abs * 5e-6))
end

describe ML::Physics::TreeCoulomb do
  it "rejects packed near modes outside the mutual positive-opening contract" do
    q = [0.5_f32, -0.5_f32]
    (PACKED_TREE_MODES + [:morton_short, :morton_ranked, :morton_fused]).each do |mode|
      expect_raises(ArgumentError) { PackingTree.new(q, near_mode: mode) }
      expect_raises(ArgumentError) { PackingTree.new(q, mutual: true, theta: 0.0, near_mode: mode) }
    end
    expect_raises(ArgumentError) { PackingTree.new(q, mutual: true, near_mode: :invalid) }
  end

  it "rejects invalid or irrelevant explicit target widths before device setup" do
    q = [0.5_f32, -0.5_f32]
    GROUPED_TREE_MODES.each do |mode|
      [0, 1, 3, 32].each do |width|
        expect_raises(ArgumentError) do
          PackingTree.new(q, mutual: true, near_mode: mode, group_targets: width)
        end
      end
    end
    [:baseline, :morton, :threadgroup].each do |mode|
      expect_raises(ArgumentError) { PackingTree.new(q, mutual: true, near_mode: mode, group_targets: 4) }
    end
  end

  {% unless flag?(:cpu_only) %}
    it "accepts ranked and fused Morton groups at each supported width" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      [:morton_ranked, :morton_fused].each do |mode|
        GROUP_TARGETS.each do |width|
          solver = PackingTree.new([0.5_f32, -0.5_f32], mutual: true,
            near_mode: mode, group_targets: width)
          solver.close
        end
      end
    end

    it "matches short, ranked and fused loads across mixed cached span tails" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x, q, pairs = packing_mixed_spans_fixture
      [pairs, pairs.select { |pair| pair.charge_product.zero? }].each do |exceptions|
        baseline = PackingTree.new(q, mutual: true, reuse_skin_nm: 0.005, exceptions: exceptions)
        begin
          expected = [baseline.evaluate(x), baseline.evaluate(x)]
          expected[0].forces.any? { |v| !v.zero? }.should be_true
          expected[1].rebuilt.should be_false
          [:morton_short, :morton_ranked, :morton_fused].each do |mode|
            GROUP_TARGETS.each do |width|
              solver = PackingTree.new(q, mutual: true, near_mode: mode, group_targets: width,
                reuse_skin_nm: 0.005, exceptions: exceptions)
              begin
                expected.each { |result| packing_results_close(solver.evaluate(x), result) }
              ensure
                solver.close
              end
            end
          end
        ensure
          baseline.close
        end
      end
    end

    it "distinguishes an excluded coincidence from a singular pair in a dense leaf" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x, q, _ = packing_fixture
      x[3*17, 3] = x[0, 3]
      each_packing_solver(q) do |plain|
        expect_raises(ML::Physics::HarmonicWindow::SingularPair) { plain.evaluate(x) }
      end
      each_packing_solver(q, exceptions: [PackingPair.new(17, 0, 0.0, 0.0, 0.0)]) do |excluded|
        excluded.evaluate(x).energy.finite?.should be_true
      end
    end

    it "matches baseline across packed leaves, original-ID exceptions, skin hits and rebuilds" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x, q, pairs = packing_fixture
      baseline = PackingTree.new(q, mutual: true, reuse_skin_nm: 0.005, exceptions: pairs)
      begin
        moved = x.dup
        moved[0] += 0.001_f32
        moved[17*3 + 1] -= 0.002_f32
        rebuilt = moved.dup
        rebuilt[0] += 0.01_f32
        expected = [baseline.evaluate(x), baseline.evaluate(moved), baseline.evaluate(rebuilt)]
        expected.map(&.rebuilt).should eq([true, false, true])
        expected[0].accepted_cells.should be > 0
        expected[0].direct_interactions.should be > 0
        expected[1].replayed_cells.should be > 0
        each_packing_solver(q, reuse_skin_nm: 0.005, exceptions: pairs) do |solver|
          [x, moved, rebuilt].each_with_index do |positions, i|
            packing_results_close(solver.evaluate(positions), expected[i])
          end
          packing_results_close(solver.evaluate(rebuilt, force_rebuild: true), baseline.evaluate(rebuilt, force_rebuild: true))
        end
      ensure
        baseline.close
      end
    end

    it "keeps resident frames consistent with baseline evaluation" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x, q, pairs = packing_fixture
      v = Array.new(x.size) { |k| ((k % 7) - 3) * 0.01_f32 }
      baseline = PackingTree.new(q, mutual: true, reuse_skin_nm: 0.005, exceptions: pairs)
      begin
        each_packing_solver(q, reuse_skin_nm: 0.005, exceptions: pairs) do |solver|
          window = solver.run_resident(x, v, Array.new(q.size, 12_f32), 2, 0.0001)
          window.frames.each do |frame|
            result = baseline.evaluate(frame.positions, force_rebuild: true)
            packing_forces_close(frame.forces, result.forces)
            frame.energy.should be_close(result.energy, Math.max(1e-4, result.energy.abs * 5e-6))
          end
        end
      ensure
        baseline.close
      end
    end

    it "preserves literal exceptions when near ranges overflow the cache" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = [0_f32, 0_f32, 0_f32]
      pairs = [] of PackingPair
      512.times do |i|
        x.concat([i % 8, (i // 8) % 8, i // 64].map { |v| i == 511 ? 32_f32 : 24.5_f32 + v })
        pairs << PackingPair.new(i + 1, 0, 0.25, 0.0, 0.0) if i.even?
      end
      q = Array.new(513, 0_f32)
      baseline = PackingTree.new(q, mutual: true, exceptions: pairs, reuse_skin_nm: 0.005)
      begin
        first = baseline.evaluate(x)
        hit = baseline.evaluate(x)
        first.accepted_cells.should be > 0
        each_packing_solver(q, exceptions: pairs, reuse_skin_nm: 0.005) do |solver|
          packing_results_close(solver.evaluate(x), first)
          packing_results_close(solver.evaluate(x), hit)
        end
      ensure
        baseline.close
      end
    end
  {% end %}
end
