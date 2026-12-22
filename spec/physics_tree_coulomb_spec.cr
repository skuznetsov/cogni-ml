require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/tree_coulomb"

private alias CT = ML::Physics::TreeCoulomb
private alias CTPair = ML::Physics::HarmonicWindow::PairException

# One evaluation per unordered pair, applying equal and opposite forces.
private def ct_oracle(x, q, exceptions = [] of CTPair)
  f = Array.new(x.size, 0.0)
  energy = absolute = 0.0
  q.size.times do |i|
    (i + 1...q.size).each do |j|
      ex = exceptions.find { |p| {p.a, p.b} == {i, j} || {p.b, p.a} == {i, j} }
      product = ex ? ex.charge_product : q[i].to_f64 * q[j]
      next if product.zero?
      r = StaticArray(Float64, 3).new { |k| x[i*3 + k].to_f64 - x[j*3 + k] }
      r2 = r.sum { |v| v*v }
      e = 138.93545764438198 * product / Math.sqrt(r2)
      energy += e
      absolute += e.abs
      3.times do |k|
        f[i*3 + k] += e*r[k]/r2
        f[j*3 + k] -= e*r[k]/r2
      end
    end
  end
  {f, energy, absolute}
end

private def ct_error(actual, reference)
  Math.sqrt(reference.each_with_index.sum { |v, k| (v - actual[k])**2 } / reference.sum { |v| v*v })
end

private def ct_group_force(f, sites)
  Array.new(3) { |k| sites.sum { |i| f[3*i + k].to_f64 } }
end

private def ct_norm(v)
  Math.sqrt(v.sum { |a| a*a })
end

# Independent pair polynomial, no traversal, moments or field tensors.
# Evaluate each unordered pair once, including exceptions in other rows
# that force these same cells to split.
private def ct_polynomial(x, q, exceptions, theta, depth, anchor = x, skin = 0.0)
  lo = Array.new(3) { |k| q.size.times.min_of { |i| anchor[3*i + k] } }
  box = 3.times.max_of { |k| q.size.times.max_of { |i| anchor[3*i + k] } - lo[k] } * 1.00001_f32
  centers = (2..depth).map do |level|
    width = box.to_f64 / (1 << level)
    positions = Array.new(q.size) do |i|
      StaticArray(Float64, 3).new do |k|
        lo[k].to_f64 + (((anchor[3*i + k].to_f64 - lo[k])/width).floor + 0.5)*width
      end
    end
    {width, positions}
  end
  f = Array.new(x.size, 0.0)
  energy = 0.0
  q.size.times do |i|
    i.times do |j|
      pair = exceptions.find { |e| {e.a, e.b} == {i, j} || {e.b, e.a} == {i, j} }
      product = pair ? pair.charge_product : q[i].to_f64*q[j]
      d = StaticArray(Float64, 3).new { |k| x[3*i + k].to_f64 - x[3*j + k] }
      r = d
      centers.each do |width, c|
        delta = StaticArray(Float64, 3).new { |k| c[i][k] - c[j][k] }
        next unless 2*(width + 2*skin) < theta*ct_norm(delta)
        next if exceptions.any? do |e|
                  (c[e.a] == c[i] && c[e.b] == c[j]) || (c[e.a] == c[j] && c[e.b] == c[i])
                end
        r = delta
        break
      end
      u = StaticArray(Float64, 3).new { |k| d[k] - r[k] }
      r2 = r.sum { |v| v*v }
      s = 3.times.sum { |k| u[k]*r[k] }/r2
      t = u.sum { |v| v*v }/r2
      e = 138.93545764438198*product/Math.sqrt(r2)
      energy += e*(1 - s + (3*s*s - t + 3*s*t - 5*s*s*s)/2)
      3.times do |k|
        g = e/r2 * ((1 - 3*s + 7.5*s*s - 1.5*t)*r[k] + (1 - 3*s)*u[k])
        f[3*i + k] += g
        f[3*j + k] -= g
      end
    end
  end
  {f, energy}
end

describe ML::Physics::TreeCoulomb do
  it "rejects invalid topology, ambiguous replacements and unsafe opening parameters" do
    q = [0.5_f32, -0.5_f32]
    expect_raises(ArgumentError) { CT.new([] of Float32) }
    expect_raises(ArgumentError) { CT.new([Float32::NAN]) }
    expect_raises(ArgumentError) { CT.new(q, theta: -0.1) }
    expect_raises(ArgumentError) { CT.new(q, theta: 1.0) }
    expect_raises(ArgumentError) { CT.new(q, depth: 7) }
    expect_raises(ArgumentError) { CT.new(q, reuse_skin_nm: 0.005) }
    expect_raises(ArgumentError) { CT.new(q, mutual: true, theta: 0.0, reuse_skin_nm: 0.005) }
    [-0.1, Float64::NAN, Float64::INFINITY, 1e-40].each do |skin|
      expect_raises(ArgumentError) { CT.new(q, mutual: true, reuse_skin_nm: skin) }
    end
    [[CTPair.new(0, 0, 0.0, 0.0, 0.0)], [CTPair.new(0, 2, 0.0, 0.0, 0.0)],
     [CTPair.new(0, 1, 0.0, 0.0, 0.0), CTPair.new(1, 0, 0.1, 0.0, 0.0)],
     [CTPair.new(1, 0, Float64::NAN, 0.0, 0.0)]].each do |bad|
      expect_raises(ArgumentError) { CT.new(q, exceptions: bad) }
    end
  end

  {% unless flag?(:cpu_only) %}
    it "reuses the build partition across a face but refits the current charge distribution" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = [0, 0, 0, 1.96875, 0.35, 1.1, 0.5, 1.2, 0.8,
           16, 16, 16, 15, 14.75, 15.5, 14.2, 15, 15, 15, 15, 14.6].map(&.to_f32)
      q = [1, -0.25, 0.625, -1.5, 0.375, -1, 0.5].map(&.to_f32)
      pairs = [CTPair.new(0, 3, 0.0, 0.0, 0.0), CTPair.new(4, 2, -0.4, 0.0, 0.0)]
      skin = 0.125
      solver = CT.new(q, mutual: true, reuse_skin_nm: skin, exceptions: pairs)
      begin
        initial = solver.evaluate(x)
        initial.rebuilt.should be_true
        initial.replayed_cells.should eq(0)
        initial.accepted_cells.should be > 0
        # An interior atom crosses a cell face and the minimum moves.
        y = x.dup
        y[0] -= 0.03125_f32
        y[3] += 0.0625_f32
        y[13] += 0.09375_f32
        hit = solver.evaluate(y)
        hit.rebuilt.should be_false
        hit.replayed_cells.should be > 0
        hit.accepted_cells.should eq(initial.accepted_cells)
        hit.represented_interactions.should eq(42)
        ref, energy = ct_polynomial(y, q, pairs, 0.35, 5, x, skin)
        ct_error(hit.forces, ref).should be < 2e-6
        hit.energy.should be_close(energy, 0.0002)
        ct_norm(ct_group_force(hit.forces, 0...7)).should be < 0.0001
        # A second individually safe increment exhausts the build skin.
        y[3] += 0.0625_f32
        rebuilt = solver.evaluate(y)
        rebuilt.rebuilt.should be_true
        rebuilt.replayed_cells.should eq(0)
        current, _ = ct_polynomial(y, q, pairs, 0.35, 5, y, skin)
        ct_error(rebuilt.forces, current).should be < 2e-6
        solver.evaluate(y).rebuilt.should be_false
        solver.evaluate(y, force_rebuild: true).rebuilt.should be_true
        expect_raises(ArgumentError) { solver.evaluate([Float32::NAN]) }
        solver.evaluate(y).rebuilt.should be_true
      ensure
        solver.close
      end
    end

    it "keeps a borderline cell pair direct throughout the displacement allowance" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      # Leaf centers separated by sqrt(33) widths pass the unpadded
      # opening at theta=0.35 but not the two expanded widths.
      x = [0, 0, 0, 32, 32, 32, 8.25, 8.75, 8.25, 13.75, 10.1, 10.25].map(&.to_f32)
      q = [0_f32, 0_f32, 1_f32, -1_f32]
      plain = CT.new(q, mutual: true)
      cached = CT.new(q, mutual: true, reuse_skin_nm: 0.005)
      begin
        baseline = plain.evaluate(x)
        first = cached.evaluate(x)
        first.direct_interactions.should eq(baseline.direct_interactions + 2)
        x[6] += 0.004_f32
        x[9] -= 0.004_f32
        hit = cached.evaluate(x)
        hit.rebuilt.should be_false
        hit.direct_interactions.should eq(first.direct_interactions)
        f, e, _ = ct_oracle(x, q)
        ct_error(hit.forces, f).should be < 2e-6
        hit.energy.should be_close(e, 2e-5)
      ensure
        plain.close
        cached.close
      end
    end

    it "rewalks only overflowing far lists, including high Morton keys at depth six" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      # Around the central site, sample at most one leaf per 16-key
      # block. The shell opens the parents but accepts >512 leaf blocks.
      x = [0, 0, 0, 64, 64, 64, 48.5, 48.5, 48.5].map(&.to_f32)
      (-14).step(to: 14, by: 4) do |i|
        (-15).step(to: 15, by: 2) do |j|
          (-15).step(to: 15, by: 2) do |k|
            next unless 121 <= i*i + j*j + k*k < 324
            x.concat([i, j, k].map { |d| 48.5_f32 + d })
          end
        end
      end
      q = Array.new(x.size // 3) { |i| i.even? ? 0.5_f32 : -0.25_f32 }
      solver = CT.new(q, theta: 0.2, depth: 6, mutual: true, reuse_skin_nm: 0.005)
      begin
        first = solver.evaluate(x)
        hit = solver.evaluate(x)
        hit.rebuilt.should be_false
        hit.rewalked_cells.should be > 0
        hit.replayed_cells.should be > 0
        hit.accepted_cells.should eq(first.accepted_cells)
        hit.direct_interactions.should eq(first.direct_interactions)
        hit.represented_interactions.should eq(q.size.to_i64 * (q.size - 1))
        ct_error(hit.forces, first.forces).should be < 2e-6
        hit.energy.should be_close(first.energy, first.energy.abs*2e-6)
      ensure
        solver.close
      end
    end

    it "invalidates the whole cache after a singular hit, including later batches" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      n = 8193
      q = Array.new(n, 0_f32)
      q[-1] = q[-2] = 1_f32
      x = (0...n).flat_map { |i| [i % 32, (i // 32) % 32, i // 1024].map(&.to_f32) }
      x[-6, 6] = [32_f32, 32_f32, 32_f32, 32.0625_f32, 32_f32, 32_f32]
      solver = CT.new(q, mutual: true, reuse_skin_nm: 0.125)
      begin
        solver.evaluate(x).rebuilt.should be_true
        x[-3] = 32_f32
        expect_raises(ML::Physics::HarmonicWindow::SingularPair) { solver.evaluate(x) }
        x[-3] = 32.0625_f32
        solver.evaluate(x).rebuilt.should be_true
        solver.evaluate(x).rebuilt.should be_false
      ensure
        solver.close
      end
    end

    it "balances two unlike cells without internal forces and differentiates their shared energy" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      # The extrema fix the box. Every interaction within either group is
      # excluded, leaving a single reciprocal pair of level-three cells.
      x = [0, 0, 0, 0.2, 0.35, 1.1, 0.5, 1.2, 0.8,
           16, 16, 16, 15, 14.75, 15.5, 14.2, 15, 15, 15, 15, 14.6].map(&.to_f32)
      q = [1, -0.25, 0.625, -1.5, 0.375, -1, 0.5].map(&.to_f32)
      pairs = [] of CTPair
      q.size.times do |i|
        i.times do |j|
          pairs << CTPair.new(i, j, 0.0, 0.0, 0.0) if (i < 3) == (j < 3)
        end
      end
      [{false, 0.0}, {true, 0.0}, {true, 0.0625}].each do |mutual, skin|
        solver = CT.new(q, mutual: mutual, exceptions: pairs, reuse_skin_nm: skin)
        begin
          r = solver.evaluate(x)
          if skin > 0
            r = solver.evaluate(x)
            r.rebuilt.should be_false
          end
          a = ct_group_force(r.forces, 0...3)
          b = ct_group_force(r.forces, 3...7)
          balance = ct_norm(a.zip(b).map { |u, v| u + v })/(ct_norm(a) + ct_norm(b))
          if ENV["COGNI_TREE_METRICS"]? == "1"
            puts "mutual=#{mutual} skin=#{skin} isolated_cell_imbalance=#{balance}"
          end
          unless mutual
            balance.should be > 1e-5 # Negative control: the old walk is not symmetric.
            next
          end
          balance.should be < 1e-6
          ct_norm(a).should be > 0.1
          r.accepted_cells.should eq(7)
          r.direct_interactions.should eq(3*2 + 4*3)
          r.represented_interactions.should eq(7*6)
          # Displace off-center atoms in both cells without moving the box.
          [3, 7, 14, 15, 19].each do |k|
            h = 0.03125_f32
            plus, minus = x.dup, x.dup
            plus[k] += h
            minus[k] -= h
            fd = (solver.evaluate(minus).energy - solver.evaluate(plus).energy)/(2*h)
            r.forces[k].should be_close(fd, 0.0002)
          end
        ensure
          solver.close
        end
      end
    end

    it "covers every source and matches the Float64 sum across changing frames" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      rng = Random.new(209)
      q = Array.new(210) { (rng.rand - 0.5).to_f32 }
      x = (0...q.size).flat_map do |i|
        [i % 7, (i // 7) % 6, i // 42].map { |v| (v * 0.125 + 0.025 * rng.rand).to_f32 }
      end
      pairs = [CTPair.new(0, 1, 0.0, 0.0, 0.0), CTPair.new(209, 0, -0.2, 0.0, 0.0)]
      [{0.0, false}, {0.35, false}, {0.35, true}].each do |theta, mutual|
        solver = CT.new(q, theta: theta, mutual: mutual, exceptions: pairs)
        begin
          [x, x.reverse.map { |v| v*1.75_f32 - 2.0_f32 }].each do |xyz|
            f, energy, scale = ct_oracle(xyz, q, pairs)
            result = solver.evaluate(xyz, profile_gpu: true)
            limit = theta.zero? ? 2e-5 : 0.01
            result.represented_interactions.should eq(210_i64 * 209)
            if theta.zero?
              result.direct_interactions.should eq(result.represented_interactions)
              result.accepted_cells.should eq(0)
            else
              result.direct_interactions.should be < result.represented_interactions
              result.accepted_cells.should be > 0
            end
            force_error = ct_error(result.forces, f)
            energy_error = (result.energy - energy).abs / scale
            if ENV["COGNI_TREE_METRICS"]? == "1"
              puts "theta=#{theta} mutual=#{mutual} force_l2=#{force_error} energy_over_absolute_sum=#{energy_error}"
            end
            if mutual
              approx, potential = ct_polynomial(xyz, q, pairs, theta, 5)
              if ENV["COGNI_TREE_METRICS"]? == "1"
                puts "gpu_vs_polynomial=#{ct_error(result.forces, approx)} polynomial_vs_direct=#{ct_error(approx, f)}"
              end
              ct_error(result.forces, approx).should be < 2e-5
              ((result.energy - potential).abs/scale).should be < 2e-5
              net = ct_norm(ct_group_force(result.forces, 0...q.size))
              scale_f = q.size.times.sum { |i| ct_norm(ct_group_force(result.forces, i..i)) }
              (net/scale_f).should be < 1e-6
            end
            force_error.should be < limit
            energy_error.should be < limit
          end
        ensure
          solver.close
        end
        expect_raises(Exception, /closed/) { solver.evaluate(x) }
      end
    end

    it "matches the existing Coulomb-only window when every cell is opened" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      rng = Random.new(341)
      q = Array.new(97) { (rng.rand - 0.5).to_f32 }
      x = Array.new(3*q.size) { (rng.rand*2 - 1).to_f32 }
      pairs = [CTPair.new(2, 0, 0.0, 0.0, 0.0), CTPair.new(0, 96, 0.11, 0.0, 0.0)]
      particles = q.map { |v| ML::Physics::HarmonicWindow::Particle.new(v.to_f64, 0.0, 0.0) }
      window = ML::Physics::HarmonicWindow.new(Array.new(q.size, 12.0),
        [] of ML::Physics::HarmonicWindow::Bond, 1, 0.00025, 0.0, 0.0,
        nonbonded: particles, exceptions: pairs)
      begin
        reference = window.run(x.map(&.to_f64), Array.new(x.size, 0.0), [] of Float64)
        [{2, false}, {6, false}, {2, true}, {6, true}].each do |depth, mutual|
          solver = CT.new(q, theta: 1e-6, depth: depth, mutual: mutual, exceptions: pairs)
          begin
            result = solver.evaluate(x)
            result.accepted_cells.should eq(0)
            result.direct_interactions.should eq(97*96)
            ct_error(result.forces, reference.forces.map(&.to_f64)).should be < 2e-5
            result.energy.should be_close(reference.energy, 2e-5*reference.energy.abs)
          ensure
            solver.close
          end
        end
      ensure
        window.close
      end
    end

    it "replays every near range on overflow, including literal exceptions beyond the cache" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      # At depth 5, alternate far and forced-open leaves in Morton order.
      # Origin has 256 disjoint single-leaf exception spans plus itself.
      x = [0_f32, 0_f32, 0_f32]
      pairs = [] of CTPair
      expected = Array.new(3, 0.0)
      512.times do |i|
        p = [i % 8, (i // 8) % 8, i // 64].map { |v| i == 511 ? 32_f32 : 24.5_f32 + v }
        x.concat(p)
        next if i.odd?
        pairs << CTPair.new(i + 1, 0, 0.25, 0.0, 0.0)
        d = ct_norm(p.map(&.to_f64))
        3.times { |k| expected[k] -= 138.93545764438198 * 0.25 * p[k] / (d*d*d) }
      end
      solver = CT.new(Array.new(513, 0_f32), mutual: true, exceptions: pairs, reuse_skin_nm: 0.005)
      begin
        solver.evaluate(x).rebuilt.should be_true
        r = solver.evaluate(x)
        r.rebuilt.should be_false
        r.accepted_cells.should be > 0
        r.represented_interactions.should eq(513*512)
        ct_error(r.forces, expected).should be < 2e-5
        ct_norm(ct_group_force(r.forces, 0...513)).should be < 1e-5
      ensure
        solver.close
      end
    end

    it "publishes every row across command boundaries, including a one-row tail" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      n = 8193
      q = Array.new(n, 0_f32)
      q[0], q[-1] = 1_f32, -1_f32
      x = (0...n).flat_map { |i| [i % 32, (i // 32) % 32, i // 1024].map(&.to_f32) }
      exception = CTPair.new(n - 1, 0, -0.5, 0.0, 0.0)
      [{0.0, false}, {0.35, false}, {0.35, true}].each do |theta, mutual|
        solver = CT.new(q, theta: theta, mutual: mutual, exceptions: [exception])
        begin
          result = solver.evaluate(x, profile_gpu: true)
          result.command_buffers.should eq(2)
          result.gpu_seconds.not_nil!.should be > 0
          result.represented_interactions.should eq(n.to_i64*(n - 1))
          result.energy.should be_close(-138.93545764438198/16, 1e-5)
          result.forces[2].should be_close(138.93545764438198/128, 1e-6)
          result.forces[-1].should eq(-result.forces[2])
          result.forces[3...-3].all?(&.zero?).should be_true
        ensure
          solver.close
        end
      end
    end

    it "keeps the field of distant neutral dipoles and pure quadrupoles" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      # The far sites share a width-four cell around (10,10,10).
      # Include a non-axis-aligned quadrupole to exercise xy, xz and yz.
      axial = [0.125, 0.0, 0.0]
      dipole = [1, 1, -1, 0, 0]
      quadrupole = [1, 1, 1, -2, 0]
      [{dipole, axial}, {quadrupole, axial}, {quadrupole, [0.125, -0.125, 0.0625]}].each do |charges, d|
        x = ([0.0]*3 + d.map { |v| 10 - v } + d.map { |v| 10 + v } + [10.0]*3 + [16.0]*3).map(&.to_f32)
        q = charges.map(&.to_f32)
        solver = CT.new(q)
        begin
          result = solver.evaluate(x)
          # At the opposite corner 4 / sqrt(3*6²) > theta; the split
          # axial sites still share a child there, the diagonal ones do not.
          result.accepted_cells.should eq(d == axial ? 2 : 1)
          ct_error(result.forces, ct_oracle(x, q)[0].first(3)).should be < 0.005
        ensure
          solver.close
        end
      end
    end

    it "opens distant excluded cells and honors a literal replacement even at zero charge" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = [0, 0, 0, 9.875, 10, 10, 10.125, 10, 10, 16, 16, 16].map(&.to_f32)
      q = [1, 2, 0, 0].map(&.to_f32)
      pairs = [CTPair.new(1, 0, 0.0, 0.0, 0.0), CTPair.new(0, 2, -0.4, 0.0, 0.0)]
      [false, true].each do |mutual|
        solver = CT.new(q, exceptions: pairs, mutual: mutual)
        begin
          f, e, _ = ct_oracle(x, q, pairs)
          result = solver.evaluate(x)
          result.energy.should be_close(e, 2e-5)
          ct_error(result.forces, f).should be < 2e-5
        ensure
          solver.close
        end
      end
    end

    it "rejects active coincidences and bad input, but not exclusions or a single site" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      [{0.0, false}, {0.35, false}, {0.35, true}, {0.0, true}].each do |theta, mutual|
        q = [1_f32, -1_f32]
        x = Array.new(6, 0_f32)
        solver = CT.new(q, theta: theta, depth: 2, mutual: mutual)
        excluded = CT.new(q, theta: theta, mutual: mutual, exceptions: [CTPair.new(0, 1, 0.0, 0.0, 0.0)])
        single = CT.new(q.first(1), theta: theta, mutual: mutual)
        begin
          expect_raises(ArgumentError) { solver.evaluate(x.first(3)) }
          expect_raises(ArgumentError) { solver.evaluate(x.map { Float32::NAN }) }
          expect_raises(ML::Physics::HarmonicWindow::SingularPair) { solver.evaluate(x) }
          excluded.evaluate(x).energy.should eq(0.0)
          single.evaluate(x.first(3)).forces.should eq(x.first(3))
          x[3] = 1_f32
          solver.evaluate(x).energy.should be_close(-138.93545764438198, 2e-5)
        ensure
          solver.close
          excluded.close
          single.close
        end
      end
    end
  {% end %}
end
