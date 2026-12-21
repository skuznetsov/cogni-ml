require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/harmonic_window"

private alias Window = ML::Physics::HarmonicWindow

private MASSES = [12.0, 16.0, 1.0]
private START  = [0.0, 0.0, 0.0, 0.15, 0.0, 0.0, 0.15, 0.09, 0.0]
private SPEED  = [0.1, -0.2, 0.05, 0.01, 0.0, -0.12, 0.06, 0.0, 0.3]
private EDGES  = [Window::Bond.new(0, 1, 0.14, 2000.0), Window::Bond.new(1, 2, 0.1, 1000.0)]
private LOAD   = Window::Tether.new(2, {0.17, 0.09, -0.02}, 500.0)

private def with_window(&)
  window = Window.new(MASSES, EDGES, max_steps: 200, dt_ps: 0.00025, gamma_per_ps: 10.0, kt: 2.494)
  begin
    yield window
  ensure
    window.close
  end
end

# Float64 edge scatter, independent of the GPU incidence gather and scratch packing.
private def reference_angle_energy(x, angles)
  angles.sum(0.0) do |angle|
    u = Array.new(3) { |d| x[3 * angle.a + d] - x[3 * angle.b + d] }
    v = Array.new(3) { |d| x[3 * angle.c + d] - x[3 * angle.b + d] }
    cosine = u.zip(v).sum { |a, b| a * b } / Math.sqrt(u.sum(&.abs2) * v.sum(&.abs2))
    0.5 * angle.k * (Math.acos(cosine) - angle.rest_rad)**2
  end
end

private def reference_forces(x, load, angles = [] of Window::Angle)
  f = Array.new(x.size, 0.0)
  energy = 0.0
  EDGES.each do |bond|
    delta = Array.new(3) { |d| x[3 * bond.b + d] - x[3 * bond.a + d] }
    length = Math.sqrt(delta.sum { |u| u*u })
    energy += 0.5 * bond.k * (length - bond.rest_nm)**2
    delta.each_with_index do |v, d|
      force = bond.k * (length - bond.rest_nm) * v / length
      f[3 * bond.a + d] += force
      f[3 * bond.b + d] -= force
    end
  end
  if load
    3.times do |d|
      i = load.atom * 3 + d
      delta = x[i] - load.target_nm[d]
      f[i] -= load.k * delta
      energy += 0.5 * load.k * delta**2
    end
  end
  unless angles.empty?
    # Differentiate the scalar Float64 energy, not the Metal force formula.
    h = 1e-6
    f.size.times do |i|
      plus, minus = x.dup, x.dup
      plus[i] += h
      minus[i] -= h
      f[i] -= (reference_angle_energy(plus, angles) - reference_angle_energy(minus, angles)) / (2 * h)
    end
    energy += reference_angle_energy(x, angles)
  end
  {f, energy}
end

private def reference_window(noise, load, angles = [] of Window::Angle)
  x, v = START.dup, SPEED.dup
  f, e = reference_forces(x, load, angles)
  dt = 0.00025
  decay = Math.exp(-10.0 * dt)
  noise.each_slice(x.size) do |draw|
    v.size.times do |i|
      m = MASSES[i // 3]
      v[i] += 0.5 * dt * f[i] / m
      x[i] += 0.5 * dt * v[i]
      v[i] = decay * v[i] + Math.sqrt((1.0 - decay**2) * 2.494 / m) * draw[i]
      x[i] += 0.5 * dt * v[i]
    end
    f, e = reference_forces(x, load, angles)
    v.size.times { |i| v[i] += 0.5 * dt * f[i] / MASSES[i // 3] }
  end
  {x, v, f, e}
end

describe Window do
  it "rejects invalid angle triplets, units and stiffness before dispatch" do
    [
      Window::Angle.new(0, 1, 0, 1.2, 4.0),
      Window::Angle.new(0, 2, 3, 1.2, 4.0),
      Window::Angle.new(0, 1, 2, 90.0, 4.0),
      Window::Angle.new(0, 1, 2, 1.2, -1.0),
      Window::Angle.new(0, 1, 2, Float64::NAN, 1.0),
    ].each do |bad|
      expect_raises(ArgumentError) { Window.new(MASSES, EDGES, 1, 0.001, 0.0, 0.0, angles: [bad]) }
    end
  end

  it "rejects invalid endpoints and masses before dispatch" do
    expect_raises(ArgumentError) { Window.new([1.0], EDGES, 2, 0.1, 1.0, 1.0) }
    expect_raises(ArgumentError) { Window.new([1.0, 0.0, 1.0], EDGES, 2, 0.1, 1.0, 1.0) }
  end

  {% if flag?(:cpu_only) %}
    it "can load alongside ML but refuses to substitute a CPU simulation" do
      expect_raises(Exception, /Metal disabled/) do
        with_window { |w| w.run(START, SPEED, Array(Float64).new) }
      end
    end
  {% else %}
    it "isolates an angle in radians, counts its energy once and rejects a singular plane" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      [{0, 2}, {2, 0}].each do |a, c|
        angle = Window::Angle.new(a, 1, c, Math::PI / 2 - 0.3, 3.0)
        w = Window.new(MASSES, [] of Window::Bond, 1, 0.001, 0.0, 0.0, angles: [angle])
        begin
          line = [0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.2, 0.0, 0.0]
          expect_raises(Window::SingularAngle) { w.run(line, SPEED, Array.new(9, 0.0)) }
          expect_raises(Window::SingularAngle) { w.run(Array.new(9, 0.0), SPEED, [] of Float64) }
          s = w.run(START, SPEED, [] of Float64)
          s.energy.should be_close(0.135, 1e-6)
          s.forces.zip([0, 6, 0, 10, -6, 0, -10, 0, 0]) { |f, want| f.should be_close(want.to_f64, 2e-5) }
        ensure
          w.close
        end
      end
    end

    it "regathers overlapping angles, bonds and tether on every resident step" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      angles = [Window::Angle.new(0, 1, 2, 1.8, 25.0), Window::Angle.new(1, 2, 0, 0.9, 12.0)]
      w = Window.new(MASSES, EDGES, 100, 0.00025, 10.0, 2.494, angles: angles)
      begin
        w.force_stats.n_waves.should eq(2)
        w.force_stats.max_wave_width.should eq(3)
        rng = Random.new(734)
        tape = Array.new(100 * START.size) { rng.rand * 2.0 - 1.0 }
        [0, 1, 100].each do |n|
          noise = tape.first(n * START.size)
          x, v, f, e = reference_window(noise, LOAD, angles)
          state = w.run(START, SPEED, noise, LOAD)
          state.steps.should eq(n)
          state.positions.zip(x) { |a, b| a.should be_close(b, 2e-6) }
          state.velocities.zip(v) { |a, b| a.should be_close(b, 2e-5) }
          state.forces.zip(f) { |a, b| a.should be_close(b, 0.003) }
          state.energy.should be_close(e, 5e-5)
        end
      ensure
        w.close
      end
    end

    it "fans in separate scratch contributions, with the tether acting only on its atom" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      with_window do |w|
        w.force_stats.n_waves.should eq(2)
        w.force_stats.max_wave_width.should eq(2)
        free = w.run(START, SPEED, [] of Float64)
        loaded = w.run(START, SPEED, Array(Float64).new, LOAD)
        free.forces.zip([20.0, 0.0, 0.0, -20.0, -10.0, 0.0, 0.0, 10.0, 0.0]) do |actual, want|
          actual.should be_close(want, 0.0001)
        end
        free.energy.should be_close(0.15, 1e-6)
        loaded.energy.should be_close(0.35, 1e-6)
        loaded.forces.zip(free.forces).map { |a, b| a - b }.zip([0, 0, 0, 0, 0, 0, 10, 0, -10]) do |actual, want|
          actual.should be_close(want.to_f64, 0.0001)
        end
      end
    end

    it "matches independent BAOAB for both arms at 100 and 200 steps, reusing the same workspace" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      rng = Random.new(1234)
      tape = Array.new(200 * START.size) { Math.sqrt(-2.0 * Math.log(1.0 - rng.rand)) * Math.cos(2.0 * Math::PI * rng.rand) }
      with_window do |w|
        [100, 200].each do |n|
          noise = tape.first(n * START.size)
          [LOAD, nil].each do |load|
            x, v, f, e = reference_window(noise, load)
            result = w.run(START, SPEED, noise, load)
            result.steps.should eq(n)
            result.positions.zip(x) { |a, b| a.should be_close(b, 2e-6) }
            result.velocities.zip(v) { |a, b| a.should be_close(b, 2e-5) }
            result.forces.zip(f) { |a, b| a.should be_close(b, 0.003) }
            result.energy.should be_close(e, 5e-5)
          end
        end
        w.run(START, SPEED, tape, LOAD).should eq(w.run(START, SPEED, tape, LOAD))
      end
    end

    it "reads the final innovation across threadgroups after 2000 resident steps" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      # Exactly representable equilibrium, decay = 1/2, noise sigma = 1.
      # Only the final x innovation of the final atom stretches a bond.
      n = 67
      edges = Array.new(n - 1) { |i| Window::Bond.new(i, i + 1, 0.125, 1024.0) }
      x = Array.new(n * 3) { |i| i % 3 == 0 ? (i // 3) * 0.125 : 0.0 }
      noise = Array.new(n * 3 * 2000, 0.0)
      noise[-3] = 1.0
      w = Window.new(Array.new(n, 1.0), edges, 2000, 1.0 / 512, Math.log(2.0) * 512, 4.0 / 3)
      begin
        state = w.run(x, Array.new(n * 3, 0.0), noise)
        state.steps.should eq(2000)
        state.positions[-3].should eq(x[-3] + 1.0 / 1024)
        state.velocities[-3].should eq(1.0 - 1.0 / 1024)
        state.velocities[-6].should eq(1.0 / 1024)
        state.forces[-3].should eq(-1.0)
        state.forces[-6].should eq(1.0)
        state.energy.should eq(1.0 / 2048)
      ensure
        w.close
      end
    end

    it "does not publish singular or incomplete runs, or retain failure across reuse" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      with_window do |w|
        expect_raises(ArgumentError) { w.run(START, SPEED, [0.0]) }
        expect_raises(ArgumentError) { w.run(START, SPEED, Array.new(201 * START.size, 0.0)) }
        expect_raises(ArgumentError) { w.run(START, SPEED, Array(Float64).new, Window::Tether.new(3, {0.0, 0.0, 0.0}, 1.0)) }
        expect_raises(Window::SingularBond) { w.run(Array.new(9, 0.0), SPEED, Array.new(9, 0.0)) }
        w.run(START, SPEED, [] of Float64).energy.should be_close(0.15, 1e-6)
        w.close
        expect_raises(Exception, /closed/) { w.run(START, SPEED, [] of Float64) }
      end
    end
  {% end %}
end
