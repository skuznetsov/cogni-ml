require "spec"
require "../src/ml/physics/philox_probe"

private alias PW = ML::Physics::HarmonicWindow
private alias RNGProbe = ML::Physics::PhiloxProbe

describe "Metal Philox4x32-10 thermal drive" do
  it "matches the three Random123 kat_vectors for ten rounds" do
    pending!("no Metal device") unless ML::Metal::Device.init!
    # https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors
    RNGProbe.words(0_u64, 0_u64, 0_u32, 0_u32).should eq(
      [0x6627e8d5_u32, 0xe169c58d_u32, 0xbc57ac4c_u32, 0x9b00dbd8_u32])
    RNGProbe.words(UInt64::MAX, UInt64::MAX, UInt32::MAX, UInt32::MAX).should eq(
      [0x408f276d_u32, 0x41c83b0e_u32, 0xa20bc7c6_u32, 0x6d5451fd_u32])
    RNGProbe.words(0x299f31d0a4093822_u64, 0x85a308d3243f6a88_u64, 0x13198a2e_u32, 0x03707344_u32).should eq(
      [0xd16cfe09_u32, 0x94fdcceb_u32, 0x5001e420_u32, 0x24126ea1_u32])
  end

  it "replays emitted normals exactly as a tape and across a step carry and restart" do
    pending!("no Metal device") unless ML::Metal::Device.init!
    key = 0xabcdef1234567890_u64
    origin = (1_u64 << 32) - 2
    bonds = [PW::Bond.new(0, 1, 0.14, 1000.0)]
    rng = PW.new([12.0, 16.0], bonds, 5, 0.00025, 10.0, 2.494, replicas: 2, philox_seed: key)
    tape = PW.new([12.0, 16.0], bonds, 5, 0.00025, 10.0, 2.494, replicas: 2)
    begin
      x = [[0.0, 0.0, 0.0, 0.15, 0.0, 0.0]] * 2
      v = [Array.new(6, 0.0)] * 2
      draws = RNGProbe.sample(key, origin, 5, 2, 2)
      draws[24, 36].should eq(RNGProbe.sample(key, origin + 2, 3, 2, 2))
      draws.should_not eq(RNGProbe.sample(key.to_u32!.to_u64, origin, 5, 2, 2))
      external = Array.new(2) { |lane| Array.new(30) { |i| draws[(i // 6 * 2 + lane) * 6 + i % 6].to_f64 } }
      all = PW::PhiloxBlock.new(5, origin)
      frames = rng.run_batch_checkpoints(x, v, all, 1)
      frames.should eq(tape.run_batch_checkpoints(x, v, external, 1))
      frames.last.should eq(rng.run_batch(x, v, all))
      frames.last[0].velocities.should_not eq(frames.last[1].velocities)
      split = rng.run_batch(x, v, PW::PhiloxBlock.new(2, origin))
      xx = split.map(&.positions.map(&.to_f64))
      vv = split.map(&.velocities.map(&.to_f64))
      resumed = rng.run_batch(xx, vv, PW::PhiloxBlock.new(3, origin + 2))
      resumed.map(&.positions).should eq(frames.last.map(&.positions))
      resumed.map(&.velocities).should eq(frames.last.map(&.velocities))
      resumed.should_not eq(rng.run_batch(xx, vv, PW::PhiloxBlock.new(3, 0_u64)))
      expect_raises(ArgumentError) { rng.run_batch(x, v, external) }
      expect_raises(ArgumentError) { tape.run_batch(x, v, all) }
      expect_raises(ArgumentError) { rng.run_batch(x, v, PW::PhiloxBlock.new(2, UInt64::MAX)) }
      expect_raises(ArgumentError) { rng.run_batch(x, v, PW::PhiloxBlock.new(6, 0_u64)) }
      expect_raises(ArgumentError) { rng.run_batch(x, v, PW::PhiloxBlock.new(0, 0_u64)) }
    ensure
      rng.close
      tape.close
    end
  end
end
