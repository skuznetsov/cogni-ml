# Project post-residual Ideogram hidden rows through the frozen output head.
require "../src/ml/models/ideogram46/metal/denoiser_boundary"
require "../src/ml/metal/process_lease"
require "./scene_pivot_lens_io"

module ML::Ideogram46::Metal
  class DenoiserBoundary
    # Reuse the native timestep path and output head with image-only hidden rows.
    def scene_pivot_project(hidden : Array(Float32), timestep : Float32) : Array(Float32)
      rows = hidden.size // HIDDEN
      raise "invalid hidden rows" unless rows > 0 && hidden.size == rows * HIDDEN
      buffers = [] of ML::MetalBuffer
      workspace = Workspace.new(1, rows)
      begin
        adaln = ML::MetalBuffer.new(ADALN_DIM.to_i64 * sizeof(Float32)).tap { |b| buffers << b }
        # encode_output expects one preceding text row; no value from it is read.
        prefix_bytes = HIDDEN.to_i64 * sizeof(Float32)
        sequence = ML::MetalBuffer.new(prefix_bytes + hidden.size.to_i64 * sizeof(Float32)).tap { |b| buffers << b }
        (sequence.contents.as(UInt8*) + prefix_bytes).copy_from(hidden.to_unsafe.as(UInt8*), hidden.size * sizeof(Float32))
        velocity = ML::MetalBuffer.new(rows.to_i64 * LATENT_DIM * sizeof(Float32)).tap { |b| buffers << b }
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        encode_timestep_embedding(encoder, timestep, F32View.new(adaln), workspace)
        encode_output(encoder, F32View.new(sequence), F32View.new(adaln), F32View.new(velocity), workspace)
        encoder.end_encoding
        command.commit_and_wait
        velocity.read(rows * LATENT_DIM)
      ensure
        workspace.release
        buffers.each(&.release)
      end
    end
  end
end

abort "usage: ideo-lens INPUT OUTPUT [MODEL_TIME]" unless ARGV.size.in?(2, 3)
model_time = ARGV[2]?.try(&.to_f32) || 0.35_f32
abort "invalid model time" unless model_time.finite? && 0 < model_time < 1
lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal unavailable" unless ML::Metal::Device.init!
  boundary = ML::Ideogram46::Metal::DenoiserBoundary.load(ENV["IDEOGRAM46_MODEL_DIR"])
  begin
    ScenePivotLensIO.run(ARGV[0], ARGV[1], ML::Ideogram46::Metal::DenoiserBoundary::HIDDEN,
      ML::Ideogram46::Metal::DenoiserBoundary::LATENT_DIM) do |hidden|
      boundary.scene_pivot_project(hidden, model_time)
    end
  ensure
    boundary.release
  end
ensure
  lease.close
end
