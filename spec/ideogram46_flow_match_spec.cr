require "./spec_helper"
require "json"
require "../src/ml/models/ideogram46/flow_match"

describe ML::Ideogram46::FlowMatch do
  it "matches the pinned resolution schedule and Euler witnesses on CPU" do
    reference = JSON.parse(File.read(
      File.join(__DIR__, "fixtures", "ideogram46_flow_match_upstream.json")
    )).as_h
    provenance = reference["provenance"].as_h
    provenance["upstream_revision"].as_s.should eq("8d4685de27e2ba222dee8c757842c923f4cbb67d")
    provenance["scheduler_source_sha256"].as_s.should eq(
      "834e695f0b2e5f6977edaa16708abe5ad2bff898bf3a3ac966e094e6d6b79e03"
    )
    provenance["sampler_config_source_sha256"].as_s.should eq(
      "e4ae4e9d934b45219088af5ef4421993f890cf5625fe96acdbef295c23b065a6"
    )
    provenance["pipeline_source_sha256"].as_s.should eq(
      "7c0bc6fef46185c2e7d9fe3ea92c4ad5d7d44faec8e60c87a7b0b9e4bc37c43b"
    )
    provenance["preset"].as_s.should eq("V4_6_TURBO_12")

    parameters = reference["parameters"].as_h
    parameters["num_steps"].as_i.should eq(12)
    parameters["mu"].as_f.should eq(1.25)
    parameters["std"].as_f.should eq(2.25)
    parameters["alpha"].as_f.should eq(0.25)

    reference["schedules"].as_a.each do |entry|
      values = entry.as_h
      schedule = ML::Ideogram46::FlowMatch.schedule(
        values["height"].as_i,
        values["width"].as_i,
        num_steps: values["num_steps"].as_i,
        mu: parameters["mu"].as_f,
        std: parameters["std"].as_f,
        alpha: parameters["alpha"].as_f,
      )

      schedule.mean.should be_close(values["mean"].as_f, 1e-12)
      schedule.step_count.should eq(values["num_steps"].as_i)
      expected_timesteps = values["timesteps"].as_a.map(&.as_f32)
      expected_deltas = values["step_deltas"].as_a.map(&.as_f32)
      schedule.timesteps.size.should eq(expected_timesteps.size)
      schedule.step_deltas.size.should eq(expected_deltas.size)

      schedule.timesteps.zip(expected_timesteps).each do |actual, expected|
        actual.should be_close(expected, 8e-8_f32)
      end
      schedule.step_deltas.zip(expected_deltas).each do |actual, expected|
        actual.should be_close(expected, 8e-8_f32)
        actual.should be > 0.0_f32
      end
      schedule.terminal_timestep.should be_close(0.999447226_f32, 2e-7_f32)

      expected_bfloat16 = values["bfloat16_timestep_bits"].as_a
      schedule.timesteps.each_index do |index|
        expected_bits = expected_bfloat16[index].as_i.to_u32 << 16
        schedule.model_timestep(
          index, ML::Ideogram46::TimestepPrecision::BFloat16
        ).unsafe_as(UInt32).should eq(expected_bits)
      end

      values["euler_witnesses"].as_a.each do |witness|
        fields = witness.as_h
        sample = fields["sample"].as_a.map(&.as_f32)
        velocity = fields["velocity"].as_a.map(&.as_f32)
        expected = fields["updated_sample"].as_a.map(&.as_f32)
        actual = schedule.step(sample, velocity, fields["step_index"].as_i)
        actual.zip(expected).each do |value, reference_value|
          value.should be_close(reference_value, 8e-8_f32)
        end
      end
    end
  end

  it "uses ties-to-even for BF16 model-facing timesteps" do
    schedule = ML::Ideogram46::FlowMatchSchedule.new(
      [1.00390625_f32, 1.01171875_f32],
      [0.25_f32, 0.25_f32],
      0.0_f32,
      1.0_f64,
    )

    schedule.model_timestep(
      0, ML::Ideogram46::TimestepPrecision::BFloat16
    ).unsafe_as(UInt32).should eq(0x3f800000_u32)
    schedule.model_timestep(
      1, ML::Ideogram46::TimestepPrecision::BFloat16
    ).unsafe_as(UInt32).should eq(0x3f820000_u32)
  end

  it "rejects invalid dimensions, steps, and Euler vectors" do
    expect_raises(ArgumentError, "image height and width must be positive") do
      ML::Ideogram46::FlowMatch.schedule(0, 1024)
    end
    expect_raises(ArgumentError, "num_steps must be positive") do
      ML::Ideogram46::FlowMatch.schedule(1024, 1024, num_steps: 0)
    end

    schedule = ML::Ideogram46::FlowMatch.schedule(1024, 1024)
    expect_raises(ArgumentError, "sample and velocity sizes differ") do
      schedule.step([0.0_f32], [] of Float32, 0)
    end
    expect_raises(IndexError, "flow step 12 is outside 0...12") do
      schedule.step([0.0_f32], [0.0_f32], 12)
    end
  end
end
