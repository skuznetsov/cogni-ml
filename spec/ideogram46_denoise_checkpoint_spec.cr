require "./spec_helper"
require "file_utils"
require "../src/ml/models/ideogram46/denoise_checkpoint"

private def with_ideogram_denoise_checkpoint(&block : String ->)
  directory = File.tempname("ideogram46-denoise-checkpoint")
  Dir.mkdir(directory, 0o700)
  yield directory
ensure
  FileUtils.rm_rf(directory) if directory && Dir.exists?(directory)
end

describe ML::Ideogram46::DenoiseCheckpoint do
  it "round-trips the exact step-six state in a private, schedule-bound bundle" do
    with_ideogram_denoise_checkpoint do |directory|
      width = 32
      height = 16
      conditioning_path = File.join(directory, "input.safetensors")
      File.write(conditioning_path, "prepared conditioning bytes")
      conditioning_sha256 = ML::Ideogram46::DenoiseCheckpoint.conditioning_sha256(conditioning_path)
      schedule_sha256 = ML::Ideogram46::DenoiseCheckpoint.schedule_sha256(width, height)
      values = Array(Float32).new(256) { |index| (index - 127).to_f32 / 16.0_f32 }

      ML::Ideogram46::DenoiseCheckpoint.write(
        directory, values, width, height, conditioning_sha256, schedule_sha256
      )

      File.info(directory).permissions.value.should eq(0o700)
      File.info(File.join(directory, "checkpoint.f32")).permissions.value.should eq(0o600)
      File.info(File.join(directory, "checkpoint.json")).permissions.value.should eq(0o600)
      File.exists?(File.join(directory, "checkpoint.f32")).should be_true
      File.exists?(File.join(directory, "checkpoint.json")).should be_true

      resumed = ML::Ideogram46::DenoiseCheckpoint.load(
        directory, width, height, conditioning_sha256, schedule_sha256
      )
      resumed.next_step.should eq(6)
      resumed.values.size.should eq(values.size)
      resumed.values.zip(values).each do |actual, expected|
        actual.unsafe_as(UInt32).should eq(expected.unsafe_as(UInt32))
      end
    end
  end

  it "rejects changed dimensions, conditioning, and scheduler state" do
    with_ideogram_denoise_checkpoint do |directory|
      width = 32
      height = 16
      conditioning = "original conditioning"
      conditioning_sha256 = Digest::SHA256.hexdigest(conditioning)
      schedule_sha256 = ML::Ideogram46::DenoiseCheckpoint.schedule_sha256(width, height)
      values = Array(Float32).new(256, 0.25_f32)
      ML::Ideogram46::DenoiseCheckpoint.write(
        directory, values, width, height, conditioning_sha256, schedule_sha256
      )

      expect_raises(ArgumentError, "width mismatch") do
        ML::Ideogram46::DenoiseCheckpoint.load(
          directory, width + 16, height, conditioning_sha256, schedule_sha256
        )
      end
      expect_raises(ArgumentError, "conditioning_sha256 mismatch") do
        ML::Ideogram46::DenoiseCheckpoint.load(
          directory, width, height, Digest::SHA256.hexdigest("different conditioning"), schedule_sha256
        )
      end
      expect_raises(ArgumentError, "schedule_sha256 mismatch") do
        ML::Ideogram46::DenoiseCheckpoint.load(
          directory, width, height, conditioning_sha256, Digest::SHA256.hexdigest("different schedule")
        )
      end

      metadata_path = File.join(directory, "checkpoint.json")
      manifest = File.read(metadata_path)
      File.write(metadata_path, manifest.sub("\"next_step\":6", "\"next_step\":5"))
      expect_raises(ArgumentError, "next_step mismatch") do
        ML::Ideogram46::DenoiseCheckpoint.load(
          directory, width, height, conditioning_sha256, schedule_sha256
        )
      end
    end
  end

  it "rejects truncated payloads, non-private paths, and non-finite preview states" do
    with_ideogram_denoise_checkpoint do |directory|
      width = 32
      height = 16
      conditioning_sha256 = Digest::SHA256.hexdigest("conditioning")
      schedule_sha256 = ML::Ideogram46::DenoiseCheckpoint.schedule_sha256(width, height)
      values = Array(Float32).new(256, 0.5_f32)
      ML::Ideogram46::DenoiseCheckpoint.write(
        directory, values, width, height, conditioning_sha256, schedule_sha256
      )

      payload_path = File.join(directory, "checkpoint.f32")
      File.open(payload_path, "r+") do |file|
        file.truncate(file.size - 4)
      end
      expect_raises(ArgumentError, "latent length") do
        ML::Ideogram46::DenoiseCheckpoint.load(
          directory, width, height, conditioning_sha256, schedule_sha256
        )
      end

      File.chmod(directory, 0o755)
      expect_raises(ArgumentError, "directory must be private") do
        ML::Ideogram46::DenoiseCheckpoint.load(
          directory, width, height, conditioning_sha256, schedule_sha256
        )
      end

      non_finite = values.dup
      non_finite[0] = Float32::INFINITY
      expect_raises(ArgumentError, "shape or values") do
        ML::Ideogram46::DenoiseCheckpoint.write(
          directory, non_finite, width, height, conditioning_sha256, schedule_sha256
        )
      end
    end
  end

  it "rejects a same-length checkpoint whose raw state checksum changed" do
    with_ideogram_denoise_checkpoint do |directory|
      width = 32
      height = 16
      conditioning_sha256 = Digest::SHA256.hexdigest("conditioning")
      schedule_sha256 = ML::Ideogram46::DenoiseCheckpoint.schedule_sha256(width, height)
      values = Array(Float32).new(256, 0.5_f32)
      ML::Ideogram46::DenoiseCheckpoint.write(
        directory, values, width, height, conditioning_sha256, schedule_sha256
      )

      payload_path = File.join(directory, "checkpoint.f32")
      File.open(payload_path, "r+") do |file|
        first_byte = file.read_byte.not_nil!
        file.rewind
        file.write_byte(first_byte ^ 1_u8)
      end

      expect_raises(ArgumentError, "checksum mismatch") do
        ML::Ideogram46::DenoiseCheckpoint.load(
          directory, width, height, conditioning_sha256, schedule_sha256
        )
      end
    end
  end
end
