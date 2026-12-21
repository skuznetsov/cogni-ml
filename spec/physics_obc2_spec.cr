require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/harmonic_window"

private alias OW = ML::Physics::HarmonicWindow
private alias Site = OW::OBC2Particle

private OB_MASSES = [12.0, 14.0, 12.0, 16.0, 1.0]
private OB_X      = [0.05, 0.15, 0.14, 0.0, 0.0, 0.0, 0.29, 0.02, 0.03, 0.28, -0.31, 0.18, 0.08, 0.15, 0.45]
private OB_SITES  = [
  Site.new(0.35, 0.161, 0.11592), Site.new(-0.12, 0.111, 0.09435),
  Site.new(-0.3, 0.141, 0.1128), Site.new(0.2, 0.151, 0.12835), Site.new(0.04, 0.181, 0.14118),
]

private def ob_window(sites)
  OW.new(OB_MASSES, [] of OW::Bond, 1, 0.00025, 0.0, 0.0, obc2: sites)
end

describe "OBC2 with ACE on CogniGraph" do
  it "requires a complete finite roster with positive offset and scaled radii" do
    expect_raises(ArgumentError) { ob_window(OB_SITES.first(4)) }
    [Site.new(Float64::NAN, 0.16, 0.12), Site.new(0.2, 0.0, 0.12),
     Site.new(0.2, 0.1, -0.1), Site.new(0.2, 0.1, Float64::INFINITY)].each do |bad|
      expect_raises(ArgumentError) { ob_window(OB_SITES.first(4) << bad) }
    end
  end

  {% unless flag?(:cpu_only) %}
    # OpenMM 8.6.1 Reference GBSAOBC2Force(SA="ACE", solventDielectric=78.5).
    # Inputs are the actual charge, or, sr entries after finalization.
    it "propagates the ACE derivative through Born radii even with zero charges" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      w = ob_window(OB_SITES.map { |p| Site.new(0.0, p.offset_radius_nm, p.scaled_radius_nm) })
      begin
        s = w.run(OB_X, Array.new(15, 0.0), [] of Float64)
        s.energy.should be_close(15.23932226, 0.0001)
        expected = [3.61860548, -9.64154501, 0.10586295, 5.70874916, 6.72620916, 7.10470010,
                    -8.35297906, 0.38241641, 3.46924056, -0.51367885, 3.17205055, -1.00374473,
                    -0.46069673, -0.63913111, -9.67605888]
        s.forces.zip(expected) { |a, b| a.should be_close(b, 0.0002) }
      ensure
        w.close
      end
    end

    it "rejects coincidence and recomputes the charged gradient, including nested spheres" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      w = ob_window(OB_SITES)
      begin
        zero = Array.new(15, 0.0)
        expect_raises(OW::SingularOBC2) { w.run(zero, zero, zero) }
        s = w.run(OB_X, zero, [] of Float64)
        s.energy.should be_close(-41.83110892, 0.0001)
        expected = [-74.82395869, 82.75475460, 113.71683920, 20.42175302, -41.35263649, -54.19031155,
                    65.44871855, -12.33930075, -84.66967924, -8.80427543, -28.77972395, 28.75621904,
                    -2.24223744, -0.28309341, -3.61306744]
        s.forces.zip(expected) { |a, b| a.should be_close(b, 0.001) }
        x = OB_X.dup
        x[3, 3] = [0.09, 0.15, 0.45] # r < sr_j - or_i for sites 1 and 4
        nested = w.run(x, zero, [] of Float64)
        nested.energy.should be_close(-40.88619276, 0.0001)
        nested.forces[3].should be_close(55.86613095, 0.002)
      ensure
        w.close
      end
    end

    it "matches 12 Reference Verlet steps with bonded terms, direct exceptions and a tether" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      direct = [
        OW::Particle.new(0.35, 0.25, 0.3), OW::Particle.new(-0.12, 0.31, 0.18),
        OW::Particle.new(-0.3, 0.24, 0.55), OW::Particle.new(0.2, 0.34, 0.8),
        OW::Particle.new(0.04, 0.2, 0.15),
      ]
      exceptions = [
        OW::PairException.new(1, 0, 0.0, 1.0, 0.0), OW::PairException.new(3, 0, -0.017, 0.31, 0.44),
        OW::PairException.new(2, 4, 0.0, 0.26, 0.12), OW::PairException.new(1, 4, 0.02, 0.42, 0.0),
      ]
      w = OW.new(OB_MASSES, [OW::Bond.new(0, 1, 0.18, 1000.0)], 12, 0.00025, 0.0, 0.0,
        angles: [OW::Angle.new(0, 1, 2, 1.82, 25.0)], torsions: [OW::Torsion.new(0, 1, 2, 3, 3, 0.55, 1.4)],
        nonbonded: direct, exceptions: exceptions, obc2: OB_SITES)
      begin
        s = w.run(OB_X, Array.new(15, 0.0), Array.new(180, 0.0), OW::Tether.new(4, {0.0, 0.0, 0.0}, 50.0))
        s.steps.should eq(12)
        s.energy.should be_close(-83.60173735, 0.0002)
        forces = [-9.69182300, -21.71258328, 33.68957228, 36.02761717, -7.17009937, -29.32369946,
                  -4.40674146, -33.29217865, -30.91205722, -22.36430541, 56.11390209, -0.80998654,
                  -3.56394549, -1.43871720, 4.85507785]
        x = [0.049996364, 0.149991864, 0.140012635, 0.000011584, -0.000002308, -0.000009427,
             0.289998343, 0.019987515, 0.029988408, 0.279993711, -0.309984220, 0.179999772,
             0.079983964, 0.149993528, 0.450021862]
        v = [-0.002423654, -0.005424675, 0.008423109, 0.007722431, -0.001538125, -0.006284203,
             -0.001104262, -0.008323527, -0.007728174, -0.004192951, 0.010520456, -0.000152135,
             -0.010691017, -0.004314804, 0.014572692]
        s.forces.zip(forces) { |a, b| a.should be_close(b, 0.003) }
        s.positions.zip(x) { |a, b| a.should be_close(b, 2e-6) }
        s.velocities.zip(v) { |a, b| a.should be_close(b, 2e-5) }
      ensure
        w.close
      end
    end
  {% end %}
end
