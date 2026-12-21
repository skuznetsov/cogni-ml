require "spec"
require "../src/ml/physics/harmonic_window"

private alias CheckWindow = ML::Physics::HarmonicWindow

describe "Metal harmonic checkpoints" do
  it "matches independent batch prefixes in every lane and across repeated calls" do
    pending!("no Metal device") unless ML::Metal::Device.init!
    w = CheckWindow.new([12.0, 16.0], [CheckWindow::Bond.new(0, 1, 0.14, 2000.0)],
      12, 0.00025, 10.0, 2.494, replicas: 2)
    begin
      xs = [[0.0, 0.0, 0.0, 0.15, 0.0, 0.0], [0.1, 0.0, 0.0, 0.1, 0.16, 0.0]]
      vs = [Array.new(6, 0.1), Array.new(6, -0.2)]
      rng = Random.new(742)
      noise = Array.new(2) { Array.new(72) { rng.rand * 2.0 - 1.0 } }
      tether = CheckWindow::Tether.new(1, {0.1, 0.1, 0.0}, 10.0)
      checkpoints = w.run_batch_checkpoints(xs, vs, noise, 3, tether)
      checkpoints.size.should eq(4)
      checkpoints.each_with_index do |lanes, i|
        n = (i + 1) * 3
        lanes.should eq(w.run_batch(xs, vs, noise.map(&.first(n * 6)), tether))
        lanes.each { |state| state.steps.should eq(n) }
      end
      checkpoints[0][0].should_not eq(checkpoints[0][1])
      w.run_batch_checkpoints(xs, vs, noise, 3, tether).should eq(checkpoints)
      [0, -1, 5, 13].each do |cadence|
        expect_raises(ArgumentError) { w.run_batch_checkpoints(xs, vs, noise, cadence) }
      end
    ensure
      w.close
    end
  end
end
