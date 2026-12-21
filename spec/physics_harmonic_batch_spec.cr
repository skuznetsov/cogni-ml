require "spec"
require "../src/ml/physics/harmonic_window"

private alias W = ML::Physics::HarmonicWindow

describe W do
  it "rejects invalid replica counts and endpoints outside the original topology" do
    masses = [12.0, 16.0]
    bonds = [W::Bond.new(0, 1, 0.14, 1000.0)]
    [0, -1, Int32::MAX].each do |count|
      expect_raises(ArgumentError) { W.new(masses, bonds, 5, 0.001, 0.0, 0.0, replicas: count) }
    end
    expect_raises(ArgumentError) do
      W.new(masses, [W::Bond.new(0, 2, 0.14, 1000.0)], 5, 0.001, 0.0, 0.0, replicas: 2)
    end
    expect_raises(ArgumentError) do
      W.new(masses, bonds, 5, 0.001, 0.0, 0.0, replicas: 2,
        nonbonded: [W::Particle.new(0.0, 0.2, 0.1), W::Particle.new(0.0, 0.2, 0.1)],
        exceptions: [W::PairException.new(0, 2, 0.0, 0.0, 0.0)])
    end
  end

  it "batches independent trajectories with the same complete force model" do
    pending!("no Metal device") unless ML::Metal::Device.init!
    masses = [12.0, 16.0, 14.0, 1.0]
    bonds = [W::Bond.new(0, 1, 0.14, 1000.0), W::Bond.new(1, 2, 0.15, 900.0)]
    angles = [W::Angle.new(0, 1, 2, 1.9, 20.0)]
    torsions = [W::Torsion.new(0, 1, 2, 3, 2, 0.3, 1.0)]
    nb = Array.new(4) { |i| W::Particle.new(i.even? ? 0.1 : -0.1, 0.25, 0.1) }
    obc = nb.map { |p| W::OBC2Particle.new(p.charge, 0.14, 0.12) }
    exceptions = [W::PairException.new(0, 1, 0.0, 0.0, 0.0)]
    single = W.new(masses, bonds, 5, 0.00025, 10.0, 2.494, angles: angles, torsions: torsions,
      nonbonded: nb, exceptions: exceptions, obc2: obc)
    batch = W.new(masses, bonds, 5, 0.00025, 10.0, 2.494, angles: angles, torsions: torsions,
      nonbonded: nb, exceptions: exceptions, obc2: obc, replicas: 2)
    begin
      x = [0.0, 0.0, 0.0, 0.15, 0.0, 0.0, 0.2, 0.14, 0.0, 0.28, 0.18, 0.1]
      xs = [x, x.map { |v| v + 0.02 }]
      vs = Array.new(2) { Array.new(12, 0.01) }
      ns = Array.new(2) { |lane| Array.new(60) { |i| ((i + lane) % 7 - 3) * 0.1 } }
      load = W::Tether.new(2, {0.2, 0.13, 0.0}, 10.0)
      states = batch.run_batch(xs, vs, ns, load)
      states.size.should eq(2)
      states.each_with_index do |state, lane|
        ref = single.run(xs[lane], vs[lane], ns[lane], load)
        state.positions.should eq(ref.positions)
        state.velocities.should eq(ref.velocities)
        state.forces.should eq(ref.forces)
        state.energy.should eq(ref.energy)
        state.steps.should eq(5)
      end
      ns[0][0] += 2.0
      changed = batch.run_batch(xs, vs, ns, load)
      changed[0].positions.should_not eq(states[0].positions)
      changed[1].positions.should eq(states[1].positions)
      changed[1].forces.should eq(states[1].forces)
      expect_raises(ArgumentError) { batch.run(x, vs[0], ns[0]) }
      expect_raises(ArgumentError) { batch.run_batch(xs.first(1), vs, ns) }
      expect_raises(ArgumentError) { batch.run_batch(xs, vs, [ns[0], ns[1].first(12)]) }
      expect_raises(ArgumentError) { batch.run_batch(xs, [vs[0], [0.0]], ns) }
    ensure
      single.close
      batch.close
    end
  end

  it "resets the shared tape across different window lengths and coincident replicas" do
    pending!("no Metal device") unless ML::Metal::Device.init!
    masses = [12.0, 16.0, 14.0]
    bonds = [] of W::Bond
    nb = Array.new(3) { |i| W::Particle.new(0.01 * (i - 1), 0.2, 0.1) }
    obc = nb.map { |p| W::OBC2Particle.new(p.charge, 0.14, 0.12) }
    single = W.new(masses, bonds, 7, 0.00025, 10.0, 2.494, nonbonded: nb, obc2: obc)
    batch = W.new(masses, bonds, 7, 0.00025, 10.0, 2.494, nonbonded: nb, obc2: obc, replicas: 3)
    begin
      x = [0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.3, 0.0]
      v = Array.new(9, 0.0)
      [7, 1, 0, 5].each do |length|
        noise = Array.new(3) { |i| Array.new(9 * length) { |k| 0.01 * (k + i) } }
        rows = batch.run_batch([x] * 3, [v] * 3, noise)
        rows.each_with_index { |row, i| row.should eq(single.run(x, v, noise[i])) }
      end
    ensure
      single.close
      batch.close
    end
  end
end
