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

describe ML::Physics::TreeCoulomb do
  it "rejects invalid topology, ambiguous replacements and unsafe opening parameters" do
    q = [0.5_f32, -0.5_f32]
    expect_raises(ArgumentError) { CT.new([] of Float32) }
    expect_raises(ArgumentError) { CT.new([Float32::NAN]) }
    expect_raises(ArgumentError) { CT.new(q, theta: -0.1) }
    expect_raises(ArgumentError) { CT.new(q, theta: 1.0) }
    expect_raises(ArgumentError) { CT.new(q, depth: 7) }
    [[CTPair.new(0, 0, 0.0, 0.0, 0.0)], [CTPair.new(0, 2, 0.0, 0.0, 0.0)],
     [CTPair.new(0, 1, 0.0, 0.0, 0.0), CTPair.new(1, 0, 0.1, 0.0, 0.0)],
     [CTPair.new(1, 0, Float64::NAN, 0.0, 0.0)]].each do |bad|
      expect_raises(ArgumentError) { CT.new(q, exceptions: bad) }
    end
  end

  {% unless flag?(:cpu_only) %}
    it "covers every source and matches the Float64 sum across changing frames" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      rng = Random.new(209)
      q = Array.new(210) { (rng.rand - 0.5).to_f32 }
      x = (0...q.size).flat_map do |i|
        [i % 7, (i // 7) % 6, i // 42].map { |v| (v * 0.125 + 0.025 * rng.rand).to_f32 }
      end
      pairs = [CTPair.new(0, 1, 0.0, 0.0, 0.0), CTPair.new(209, 0, -0.2, 0.0, 0.0)]
      [0.0, 0.35].each do |theta|
        solver = CT.new(q, theta: theta, exceptions: pairs)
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
              puts "theta=#{theta} force_l2=#{force_error} energy_over_absolute_sum=#{energy_error}"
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
        [2, 6].each do |depth|
          solver = CT.new(q, theta: 1e-6, depth: depth, exceptions: pairs)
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

    it "publishes every row across command boundaries, including a one-row tail" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      n = 8193
      q = Array.new(n, 0_f32)
      q[0], q[-1] = 1_f32, -1_f32
      x = (0...n).flat_map { |i| [i % 32, (i // 32) % 32, i // 1024].map(&.to_f32) }
      exception = CTPair.new(n - 1, 0, -0.5, 0.0, 0.0)
      [0.0, 0.35].each do |theta|
        solver = CT.new(q, theta: theta, exceptions: [exception])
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
      solver = CT.new(q, exceptions: pairs)
      begin
        f, e, _ = ct_oracle(x, q, pairs)
        result = solver.evaluate(x)
        result.energy.should be_close(e, 2e-5)
        ct_error(result.forces, f).should be < 2e-5
      ensure
        solver.close
      end
    end

    it "rejects active coincidences and bad input, but not exclusions or a single site" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      [0.0, 0.35].each do |theta|
        q = [1_f32, -1_f32]
        x = Array.new(6, 0_f32)
        solver = CT.new(q, theta: theta, depth: 2)
        excluded = CT.new(q, theta: theta, exceptions: [CTPair.new(0, 1, 0.0, 0.0, 0.0)])
        single = CT.new(q.first(1), theta: theta)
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
