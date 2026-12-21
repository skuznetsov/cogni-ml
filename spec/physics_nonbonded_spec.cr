require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/harmonic_window"

private alias NW = ML::Physics::HarmonicWindow
private alias NParticle = NW::Particle
private alias NPair = NW::PairException

private NB_MASSES    = [12.0, 14.0, 12.0, 16.0, 1.0]
private NB_X         = [0.05, 0.15, 0.14, 0.0, 0.0, 0.0, 0.29, 0.02, 0.03, 0.28, -0.31, 0.18, 0.08, 0.15, 0.45]
private NB_PARTICLES = [
  NParticle.new(0.35, 0.25, 0.3), NParticle.new(-0.12, 0.31, 0.18),
  NParticle.new(-0.3, 0.24, 0.55), NParticle.new(0.2, 0.34, 0.8),
  NParticle.new(0.04, 0.2, 0.15),
]
private NB_EXCEPTIONS = [
  NPair.new(1, 0, 0.0, 1.0, 0.0),      # fully excluded, reversed
  NPair.new(3, 0, -0.017, 0.31, 0.44), # replaces both, including sign
  NPair.new(2, 4, 0.0, 0.26, 0.12),    # LJ only
  NPair.new(1, 4, 0.02, 0.42, 0.0),    # Coulomb only
]

private def nb_pair_window(particles, exceptions)
  NW.new([12.0, 12.0], [] of NW::Bond, 1, 0.00025, 0.0, 0.0,
    nonbonded: particles, exceptions: exceptions)
end

describe "Direct Coulomb and Lennard-Jones on CogniGraph" do
  it "rejects malformed particles and ambiguous exceptions before dispatch" do
    ok = NB_PARTICLES.first(2)
    [NParticle.new(Float64::NAN, 0.25, 1.0), NParticle.new(1.0, -0.2, 1.0),
     NParticle.new(1.0, 0.2, -0.5)].each do |bad|
      expect_raises(ArgumentError) { nb_pair_window([ok.first, bad], [] of NPair) }
    end
    expect_raises(ArgumentError) { nb_pair_window(NB_PARTICLES, [] of NPair) }
    expect_raises(ArgumentError) { nb_pair_window([] of NParticle, NB_EXCEPTIONS.first(1)) }
    [
      [NB_EXCEPTIONS.first, NPair.new(0, 1, 0.1, 0.3, 0.01)],
      [NPair.new(0, 0, 0.1, 0.2, 0.3)], [NPair.new(1, 2, 0.1, 0.2, 0.3)],
      [NPair.new(0, 1, Float64::INFINITY, 0.2, 0.3)], [NPair.new(0, 1, 0.1, 0.2, -0.3)],
    ].each do |bad|
      expect_raises(ArgumentError) { nb_pair_window(ok, bad) }
    end
  end

  {% unless flag?(:cpu_only) %}
    it "retains small energies between cancelling exceptions at one site" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      # At 1 nm all energies are binary fractions. Each small term is
      # below half an ulp of the first; a naive Float32 sum loses it.
      small = 1.0 / 32768
      terms = [1024.0] + Array.new(64, small) + [-1024.0]
      n = terms.size + 1
      pairs = terms.map_with_index { |u, i| NPair.new(0, i + 1, u / 138.93545764438198, 0.0, 0.0) }
      particles = Array.new(n, NParticle.new(0.0, 0.0, 0.0))
      w = NW.new(Array.new(n, 12.0), [] of NW::Bond, 1, 0.00025, 0.0, 0.0,
        nonbonded: particles, exceptions: pairs)
      begin
        x = Array.new(n * 3) { |i| i > 0 && i % 3 == 0 ? 1.0 : 0.0 }
        state = w.run(x, Array.new(n * 3, 0.0), [] of Float64)
        state.energy.should eq(64 * small)
        terms.each_with_index { |u, i| state.forces[3 * (i + 1)].should eq(u) }
      ensure
        w.close
      end
    end

    it "skips excluded coincidences but rejects active ones and resets the error per window" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      zero = Array.new(6, 0.0)
      p = NB_PARTICLES.first(2)
      w = nb_pair_window(p, NB_EXCEPTIONS.first(1))
      begin
        s = w.run(zero, zero, zero)
        s.energy.should eq(0.0)
        s.forces.all?(&.zero?).should be_true
      ensure
        w.close
      end
      w = nb_pair_window(p, [NPair.new(1, 0, 0.25, 1.0, 0.0)])
      begin
        expect_raises(NW::SingularPair) { w.run(zero, zero, zero) }
        x = zero.dup
        x[3] = 0.5
        s = w.run(x, zero, [] of Float64)
        s.energy.should be_close(69.46772882, 1e-5)
        s.forces[0].should be_close(-138.93545764, 2e-5)
        s.forces[3].should eq(-s.forces[0])
      ensure
        w.close
      end
    end

    # OpenMM 8.6.1 Reference (NoCutoff) on the five sites above. The mixed
    # oracle used two half-kicks and one drift per step with fresh Reference
    # forces, no friction or noise. The window may only read back at the end.
    it "matches Reference with literal exceptions, alone and in a mixed resident window" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      [false, true].each do |mixed|
        bonds = mixed ? [NW::Bond.new(0, 1, 0.18, 1000.0)] : [] of NW::Bond
        angles = mixed ? [NW::Angle.new(0, 1, 2, 1.82, 25.0)] : [] of NW::Angle
        terms = mixed ? [NW::Torsion.new(0, 1, 2, 3, 3, 0.55, 1.4)] : [] of NW::Torsion
        load = mixed ? NW::Tether.new(4, {0.0, 0.0, 0.0}, 50.0) : nil
        w = NW.new(NB_MASSES, bonds, 12, 0.00025, 0.0, 0.0, angles: angles,
          torsions: terms, nonbonded: NB_PARTICLES, exceptions: NB_EXCEPTIONS)
        begin
          w.force_stats.n_waves.should eq(2)
          w.force_stats.max_wave_width.should eq(mixed ? 5 : 2)
          steps = mixed ? 12 : 0
          s = w.run(NB_X, Array.new(15, 0.0), Array.new(15 * steps, 0.0), load)
          s.steps.should eq(steps)
          if mixed
            s.energy.should be_close(-41.78177544, 0.0001)
            expected = [65.17664846, -104.42949207, -79.98330612, 15.61407230, 34.12705452, 24.82319521,
                        -69.90232284, -20.94827429, 53.76863100, -13.56372095, 84.90471141, -29.57342686,
                        -1.32437955, -1.15373975, 8.46300093]
            x = [0.050024426, 0.149960834, 0.139969994, 0.000005021, 0.000010981, 0.000007989,
                 0.289973796, 0.019992142, 0.030020159, 0.279996187, -0.309976125, 0.179991684,
                 0.079994052, 0.149994804, 0.450038117]
            v = [0.016286057, -0.026110199, -0.020002425, 0.003346930, 0.007319178, 0.005324894,
                 -0.017470361, -0.005238317, 0.013440167, -0.002542380, 0.015917350, -0.005544379,
                 -0.003966986, -0.003463632, 0.025406731]
            s.positions.zip(x) { |a, b| a.should be_close(b, 2e-6) }
            s.velocities.zip(v) { |a, b| a.should be_close(b, 2e-5) }
          else
            s.energy.should be_close(-54.90620437, 0.0001)
            expected = [142.96474905, -84.73799029, -81.89293253, -55.91712980, -20.54632786, -10.81084200,
                        -77.30014605, 17.89298599, 99.67308872, -12.42617542, 81.04628078, -37.94119528,
                        2.67870222, 6.34505137, 30.97188109]
          end
          s.forces.zip(expected) { |a, b| a.should be_close(b, 0.003) }
        ensure
          w.close
        end
      end
    end
  {% end %}
end
