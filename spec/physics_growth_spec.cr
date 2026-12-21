require "spec"
require "../src/ml/physics/harmonic_growth"

private alias Growth = ML::Physics::HarmonicWindow

private def growth_fixture(gamma = 0.0, &)
  first = Growth.new(Array.new(4, 12.0), [Growth::Bond.new(0, 1, 0.15, 500.0)],
    3, 0.001, gamma, 2.494, replicas: 2)
  second = Growth.new(Array.new(5, 12.0), [Growth::Bond.new(1, 3, 0.10, 1000.0)],
    3, 0.001, gamma, 2.494, replicas: 2)
  begin
    x = [-0.15, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.12, 0.0, 4.0, 2.0, 3.0]
    v = [Array.new(12, 1.0), Array.new(12, -2.0)]
    a = Growth::GrowthStage.new(first, x, v, Array.new(2) { Array.new(36, 0.0) })
    b = Growth::GrowthStage.new(second, [0.12, 0.0, 0.0, 0.01, 0.02, 0.03],
      [Array.new(6, 0.35), Array.new(6, -0.45)], Array.new(2) { Array.new(45, 0.0) },
      join: Growth::Join.new(3, 0, 1, 2))
    yield a, b
  ensure
    first.close
    second.close
  end
end

describe "Metal growing windows" do
  it "preserves each lane, replaces the cap in its live frame and refreshes the forces" do
    pending!("no Metal device") unless ML::Metal::Device.init!
    growth_fixture do |a, b|
      chain = Growth.grow([a, b])
      chain[0].finish.should eq(a.window.run_batch([a.template, a.template], a.births, a.noise))
      start = chain[1].start
      start.each_with_index do |s, lane|
        old = chain[0].finish[lane]
        s.positions.first(9).should eq(old.positions.first(9))
        s.velocities.first(9).should eq(old.velocities.first(9))
        s.velocities.last(6).should eq(b.births[lane].map(&.to_f32))
        6.times { |i| s.positions[9 + i].should be_close(old.positions[3 + i % 3] + b.template[i], 1e-7) }
        s.forces[3].should be_close(20.0, 1e-4)
        s.steps.should eq(0)
      end
      chain[1].finish.should eq(b.window.run_batch(start.map(&.positions.map(&.to_f64)),
        start.map(&.velocities.map(&.to_f64)), b.noise))
      b.births[0][0] += 1.0
      changed = Growth.grow([a, b])
      changed[0].should eq(chain[0])
      changed[1].finish[1].should eq(chain[1].finish[1])
      changed[1].finish[0].should_not eq(chain[1].finish[0])
    end
  end

  it "rejects invalid mappings and degenerate live frames without publishing a partial chain" do
    pending!("no Metal device") unless ML::Metal::Device.init!
    growth_fixture do |a, b|
      expect_raises(ArgumentError) { Growth.grow([a, a]) }
      expect_raises(ArgumentError) { Growth.grow([b]) }
      expect_raises(ArgumentError) { Growth.grow([a, b.copy_with(join: Growth::Join.new(3, 0, 1, 3))]) }
      expect_raises(ArgumentError) { Growth.grow([a, b.copy_with(births: b.births.first(1))]) }
      expect_raises(ArgumentError) { Growth.grow([a, b.copy_with(noise: b.noise.map(&.first(30)))]) }
      flat = a.template.dup
      flat[6], flat[7] = 0.12, 0.0
      expect_raises(ArgumentError, /degenerate/) { Growth.grow([a.copy_with(template: flat), b]) }
      Growth.grow([a, b]).last.finish.size.should eq(2)
    end
  end

  it "rotates every birth with the terminal frame and isolates later noise" do
    pending!("no Metal device") unless ML::Metal::Device.init!
    growth_fixture(10.0) do |a, b|
      # Rotate +90 degrees about z. No future stage may influence the first.
      rotated = a.template.each_slice(3).flat_map { |p| [-p[1], p[0], p[2]] }.to_a
      a = a.copy_with(template: rotated)
      cold = Growth.grow([a]).first
      chain = Growth.grow([a, b])
      chain.first.should eq(cold)
      chain.last.start.each_with_index do |s, i|
        origin = cold.finish[i].positions[3, 3]
        3.times do |j|
          s.positions[12 + j].should be_close(origin[j] + {-0.02, 0.01, 0.03}[j], 1e-7)
        end
      end
      b.noise[0][0] += 2.0
      noisy = Growth.grow([a, b])
      noisy.first.should eq(cold)
      noisy.last.start.should eq(chain.last.start)
      noisy.last.finish[0].positions.should_not eq(chain.last.finish[0].positions)
      noisy.last.finish[1].should eq(chain.last.finish[1])
    end
  end
end
