require "spec"
{% if flag?(:cpu_only) %}
  require "../src/ml"
{% end %}
require "../src/ml/physics/tree_coulomb"

{% unless flag?(:cpu_only) %}
  # Observe the real CogniGraph and buffer boundaries, not just the result
  # receipt. A stepwise run on the same object is a positive control.
  module DynamicsTrace
    class_property events : Array(Symbol)? = nil
  end

  class ML::Metal::ComputeGraph
    def encode(cmd : ML::Metal::CommandBuffer) : Nil
      DynamicsTrace.events.try(&.push(:encode))
      previous_def(cmd)
    end
  end

  class ML::Metal::CommandBuffer
    def commit_and_wait : Nil
      DynamicsTrace.events.try(&.push(:wait))
      previous_def
    end

    def commit_and_wait_gpu_elapsed_seconds : Float64
      DynamicsTrace.events.try(&.push(:wait))
      previous_def
    end
  end

  class ML::MetalBuffer
    def contents : Pointer(Void)
      DynamicsTrace.events.try(&.push(:contents))
      previous_def
    end

    def write(data : Array(Float32)) : Nil
      DynamicsTrace.events.try(&.push(:write))
      previous_def(data)
    end
  end

  private alias DynamicsTree = ML::Physics::TreeCoulomb

  describe "resident reciprocal tree dynamics" do
    it "performs all force batches and updates between one upload phase and one terminal wait" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      n = 8193
      x = Array.new(n*3) { |k| (k % 3 == 0 ? k//3 : 0).to_f32 }
      v = Array.new(n*3, 0.125_f32)
      solver = DynamicsTree.new(Array.new(n, 0_f32), mutual: true, reuse_skin_nm: 0.005)
      begin
        events = [] of Symbol
        DynamicsTrace.events = events
        solver.evaluate(x)
        events.count(:wait).should eq(2)
        events.clear
        window = solver.run_resident(x, v, Array.new(n, 12_f32), 3, 0.01, profile_gpu: true)
        DynamicsTrace.events = nil
        events.count(:wait).should eq(1)
        first = events.index(:encode).not_nil!
        last = events.index(:wait).not_nil!
        events[0...first].should eq([:write, :write, :write])
        events[first...last].size.should be >= 8
        events[first...last].all?(&.==(:encode)).should be_true
        events[(last + 1)..].should_not be_empty
        events[(last + 1)..].all?(&.==(:contents)).should be_true
        window.command_buffers.should eq(1)
        window.gpu_seconds.not_nil!.should be > 0
        window.frames.map(&.rebuilt).should eq([true, false, false, true])
        window.frames[1].replayed_cells.should be > 0
        window.frames.last.positions[1].should be_close(0.00375, 1e-8)
        window.frames.last.positions[-2].should be_close(0.00375, 1e-8)
        solver.evaluate(window.frames.last.positions).rebuilt.should be_true
      ensure
        DynamicsTrace.events = nil
        solver.close
      end
    end

    it "matches independent unordered Float64 pair forces and velocity Verlet including exceptions" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      q = [1.0, -0.5, 0.25, -0.75].map(&.to_f32)
      mass = [1, 12, 7, 4].map(&.to_f32)
      x = [0.0, 0, 0, 1, 0.5, 0, -1, 0, 1, 0.5, 1, -1].map(&.to_f64)
      v = Array.new(x.size) { |k| (k - 6)*0.125 }
      dt = 0.001
      ex = [ML::Physics::HarmonicWindow::PairException.new(1, 0, 0.0, 0.0, 0.0),
            ML::Physics::HarmonicWindow::PairException.new(1, 3, -0.125, 0.0, 0.0)]
      solver = DynamicsTree.new(q, mutual: true, depth: 2, reuse_skin_nm: 0.002, exceptions: ex)
      begin
        window = solver.run_resident(x.map(&.to_f32), v.map(&.to_f32), mass, 6, dt)
        window.frames.size.should eq(7)
        window.frames.map(&.rebuilt).uniq.should eq([true, false])
        window.frames.count(&.rebuilt).should be > 1
        window.frames.each_with_index do |frame, step|
          f = Array.new(x.size, 0.0)
          energy = 0.0
          q.size.times do |i|
            i.times do |j|
              pair = ex.find { |p| {p.a, p.b}.minmax == {j, i} }
              product = pair ? pair.charge_product : q[i].to_f64*q[j]
              d = Array.new(3) { |k| x[3*i + k] - x[3*j + k] }
              r2 = d.sum { |a| a*a }
              e = 138.93545764438198 * product / Math.sqrt(r2)
              energy += e
              3.times do |k|
                f[3*i + k] += d[k]*e/r2
                f[3*j + k] -= d[k]*e/r2
              end
            end
          end
          frame.energy.should be_close(energy, 5e-5)
          x.each_index do |k|
            kick = 0.5*dt*f[k]/mass[k//3]
            v[k] += kick unless step.zero?
            frame.positions[k].should be_close(x[k], 5e-7)
            frame.velocities[k].should be_close(v[k], 5e-7)
            frame.forces[k].should be_close(f[k], 5e-5)
            v[k] += kick
            x[k] += v[k]*dt
          end
        end
      ensure
        solver.close
      end
    end

    it "refits nonzero far fields and refreshes a moving box mid-window" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = [0, 0, 0, 0.2, 0, 0, 0, 0.3, 0, 8, 8, 8, 8, 8.3, 8, 7.9, 7.8, 8].map(&.to_f32)
      v = Array.new(x.size) { |k| (k.zero? ? -0.8 : 0.1).to_f32 }
      q = [0.5, 0.5, -0.25, -0.5, 0.25, -0.5].map(&.to_f32)
      solver = DynamicsTree.new(q, mutual: true, reuse_skin_nm: 0.0012)
      begin
        window = solver.run_resident(x, v, Array.new(q.size, 12_f32), 4, 0.001)
        window.frames.map(&.rebuilt).should eq([true, false, true, false, true])
        window.frames.each do |frame|
          step = solver.evaluate(frame.positions)
          step.accepted_cells.should be > 0
          frame.rebuilt.should eq(step.rebuilt)
          frame.replayed_cells.should eq(step.replayed_cells)
          frame.energy.should be_close(step.energy, 1e-4)
          frame.forces.each_with_index { |f, i| f.should be_close(step.forces[i], 0.0005) }
        end
        # Grow and reuse scratch without aliasing previously published states.
        old = window.frames.last.positions.dup
        solver.run_resident(x, v, Array.new(q.size, 12_f32), 8, 0.0001)
        window.frames.last.positions.should eq(old)
      ensure
        solver.close
      end
    end

    it "rejects a singular intermediate frame even when the sites move apart, then recovers" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      solver = DynamicsTree.new([1e-8_f32, 1e-8_f32], mutual: true, reuse_skin_nm: 0.005)
      x = [-0.5, 0, 0, 0.5, 0, 0].map(&.to_f32)
      begin
        expect_raises(ML::Physics::HarmonicWindow::SingularPair, /frame 1/) do
          solver.run_resident(x, x.map(&.-), [1_f32, 1_f32], 2, 1.0)
        end
        expect_raises(Exception, /state/) do
          solver.run_resident(x, Array.new(6, 1e7_f32), [1_f32, 1_f32], 2, 1.0)
        end
        solver.evaluate(x).rebuilt.should be_true
        solver.run_resident(x, x, [1_f32, 1_f32], 1, 0.01).frames.first.positions.should eq(x)
      ensure
        solver.close
      end
    end

    it "rejects invalid step, mass, shape, nonfinite state, disabled reuse and closed solvers" do
      pending!("no Metal device") unless ML::Metal::Device.init!
      x = Array.new(3, 0_f32)
      m = [1_f32]
      solver = DynamicsTree.new(m, mutual: true, reuse_skin_nm: 0.001)
      other = DynamicsTree.new(m)
      begin
        expect_raises(ArgumentError) { other.run_resident(x, x, m, 1, 0.01) }
        [0, -1, Int32::MAX].each do |steps|
          expect_raises(ArgumentError) { solver.run_resident(x, x, m, steps, 0.01) }
        end
        [0.0, -0.1, Float64::INFINITY, 1e-80].each do |dt|
          expect_raises(ArgumentError) { solver.run_resident(x, x, m, 1, dt) }
        end
        expect_raises(ArgumentError) { solver.run_resident(x, m, m, 1, 0.01) }
        expect_raises(ArgumentError) { solver.run_resident(x, x, [0_f32], 1, 0.01) }
        expect_raises(ArgumentError) { solver.run_resident(x, x, [Float32::NAN], 1, 0.01) }
        expect_raises(ArgumentError) { solver.run_resident(x, x.map { Float32::INFINITY }, m, 1, 0.01) }
      ensure
        solver.close
        other.close
      end
      expect_raises(Exception, /closed/) { solver.run_resident(x, x, m, 1, 0.01) }
    end
  end
{% end %}
