require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/harmonic_window"

private alias TW = ML::Physics::HarmonicWindow
private alias Term = TW::Torsion

private T_MASS  = [12.0, 14.0, 12.0, 16.0, 1.0]
private T_X     = [0.01, 0.12, 0.04, 0.0, 0.0, 0.0, 0.14, 0.02, 0.03, 0.18, -0.08, 0.12, 0.09, 0.11, 0.08]
private T_TERMS = [
  Term.new(0, 1, 2, 3, 1, 0.37, 3.0),
  Term.new(0, 1, 2, 3, 3, Math::PI, 1.7),
  Term.new(1, 2, 4, 3, 2, 0.0, 0.9),
  Term.new(4, 0, 2, 1, 4, -0.71, 2.2),
]

private def t_diff(x, i, j)
  Array.new(3) { |k| x[3*i + k] - x[3*j + k] }
end

private def t_dot(u, v)
  u.zip(v).sum { |a, b| a * b }
end

# Independent Float64 energy: project the arms onto the plane normal to
# the central axis, then differentiate numerically, including mixed terms.
private def t_energy(x, mixed)
  energy = T_TERMS.sum(0.0) do |t|
    axis = t_diff(x, t.c, t.b)
    norm = Math.sqrt(t_dot(axis, axis))
    axis.map! { |v| v / norm }
    u, v = {t_diff(x, t.a, t.b), t_diff(x, t.d, t.c)}.map do |arm|
      projection = t_dot(axis, arm)
      Array.new(3) { |i| arm[i] - projection * axis[i] }
    end
    cross = Array.new(3) { |i| u[(i + 1) % 3] * v[(i + 2) % 3] - u[(i + 2) % 3] * v[(i + 1) % 3] }
    theta = Math.atan2(t_dot(axis, cross), t_dot(u, v))
    t.k * (1 + Math.cos(t.periodicity * theta - t.phase_rad))
  end
  if mixed
    u, v = t_diff(x, 0, 1), t_diff(x, 2, 1)
    angle = Math.acos(t_dot(u, v) / Math.sqrt(t_dot(u, u) * t_dot(v, v)))
    energy += 0.5 * 25 * (angle - 1.8)**2
    energy += 0.5 * 1000 * (Math.sqrt(t_dot(u, u)) - 0.135)**2
    energy += 0.5 * 50 * x.last(3).sum(&.abs2)
  end
  energy
end

private def t_force(x, mixed)
  h = 1e-6
  Array.new(x.size) do |i|
    plus, minus = x.dup, x.dup
    plus[i] += h
    minus[i] -= h
    (t_energy(minus, mixed) - t_energy(plus, mixed)) / (2*h)
  end
end

describe "Periodic torsions on CogniGraph" do
  it "rejects duplicate or foreign sites, bad periodicity and non-finite parameters before dispatch" do
    [
      Term.new(0, 1, 2, 0, 1, 0.0, 1.0),
      Term.new(0, 1, 2, 5, 1, 0.0, 1.0),
      Term.new(0, 1, 2, 3, 0, 0.0, 1.0),
      Term.new(0, 1, 2, 3, 1, Float64::NAN, 1.0),
      Term.new(0, 1, 2, 3, 1, 0.0, Float64::INFINITY),
    ].each do |bad|
      expect_raises(ArgumentError) { TW.new(T_MASS, [] of TW::Bond, 1, 0.001, 0.0, 0.0, torsions: [bad]) }
    end
  end

  {% unless flag?(:cpu_only) %}
    it "distinguishes reflected signed torsions and reuses the window after either plane collapses" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      w = TW.new(T_MASS.first(4), [] of TW::Bond, 1, 0.00025, 0.0, 0.0, torsions: [T_TERMS.first])
      begin
        x = [0.0, 0.125, 0.0, 0.0, 0.0, 0.0, 0.125, 0.0, 0.0, 0.125, 0.0, 0.125]
        v = Array.new(12, 0.0)
        [{0, 1}, {1, 2}, {3, 2}].each do |a, b|
          bad = x.dup
          3.times { |i| bad[3*a + i] = x[3*b + i] }
          expect_raises(TW::SingularTorsion) { w.run(bad, v, v) }
        end
        # OpenMM Reference, k=3, n=1, phase=0.37, theta=+/-pi/2.
        [1.0, -1.0].each do |sign|
          x[-1] = sign * 0.125
          state = w.run(x, v, [] of Float64)
          state.energy.should be_close(3.0 + sign * 1.084846295894886, 2e-6)
          q = 22.37585629
          state.forces.zip([0.0, 0.0, -sign*q, 0.0, 0.0, sign*q, 0.0, q, 0.0, 0.0, -q, 0.0]) do |a, b|
            a.should be_close(b, 2e-5)
          end
        end
        # Approach trans from both sides of the signed angle branch cut.
        x[-2] = -0.125
        [1.0, -1.0].each do |sign|
          x[-1] = sign * 1e-6
          state = w.run(x, v, [] of Float64)
          arg = Math.atan2(x[-1], x[-2]) - 0.37
          state.energy.should be_close(3.0 * (1.0 + Math.cos(arg)), 2e-6)
          state.forces[2].should be_close(-24.0 * Math.sin(arg), 2e-5)
        end
      ensure
        w.close
      end
    end

    it "retains repeated Fourier terms and matches a Float64 gradient in isolated and mixed resident runs" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      [false, true].each do |mixed|
        dt = 0.00025
        bonds = mixed ? [TW::Bond.new(0, 1, 0.135, 1000.0)] : [] of TW::Bond
        angles = mixed ? [TW::Angle.new(0, 1, 2, 1.8, 25.0)] : [] of TW::Angle
        tether = mixed ? TW::Tether.new(4, {0.0, 0.0, 0.0}, 50.0) : nil
        w = TW.new(T_MASS, bonds, 12, dt, 0.0, 0.0, angles: angles, torsions: T_TERMS)
        begin
          w.force_stats.n_waves.should eq(2)
          w.force_stats.max_wave_width.should eq(mixed ? 4 : 2)
          x, v = T_X.dup, Array.new(T_X.size, 0.0)
          f = t_force(x, mixed)
          [0, 12].each do |steps|
            steps.times do
              v.size.times do |i|
                v[i] += 0.5 * dt * f[i] / T_MASS[i // 3]
                x[i] += dt * v[i]
              end
              f = t_force(x, mixed)
              v.size.times { |i| v[i] += 0.5 * dt * f[i] / T_MASS[i // 3] }
            end
            state = w.run(T_X, Array.new(v.size, 0.0), Array.new(v.size * steps, 0.0), tether)
            state.steps.should eq(steps)
            state.positions.zip(x) { |a, b| a.should be_close(b, 2e-6) }
            state.velocities.zip(v) { |a, b| a.should be_close(b, 2e-5) }
            state.forces.zip(f) { |a, b| a.should be_close(b, 0.003) }
            state.energy.should be_close(t_energy(x, mixed), 5e-5)
          end
        ensure
          w.close
        end
      end
    end
  {% end %}
end
