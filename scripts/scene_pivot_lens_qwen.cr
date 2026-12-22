# Project post-residual Qwen hidden rows through the frozen output head.
require "../src/ml/gguf/qwen_image21_weights"
require "../src/ml/gguf/qwen_image21_metal"
require "../src/ml/metal/process_lease"
require "./scene_pivot_lens_io"

module ML::GGUF
  module QwenImage21MetalBlock
    # Use the identical normalization kernel as the native transformer head.
    def self.scene_pivot_normalize(hidden : Array(Float32), scale : Array(Float32), dim : Int32, eps : Float32) : Array(Float32)
      rows = hidden.size // dim
      raise "invalid head input" unless rows > 0 && hidden.size == rows * dim && scale.size == dim
      buffers = [] of ML::MetalBuffer
      begin
        input = ML::MetalBuffer.from_array(hidden).tap { |b| buffers << b }
        scales = ML::MetalBuffer.from_array(Array(Float32).new(hidden.size) { |i| scale[i % dim] }).tap { |b| buffers << b }
        result = ML::MetalBuffer.new(hidden.size.to_i64 * sizeof(Float32)).tap { |b| buffers << b }
        command = ML::Metal::CommandBuffer.new
        encoder = ML::Metal::ComputeEncoder.new(command)
        encode_final_layernorm_scale(encoder, input, scales, result, rows, dim, eps)
        encoder.end_encoding
        command.commit_and_wait
        result.read(hidden.size)
      ensure
        buffers.each(&.release)
      end
    end
  end
end

abort "usage: qwen-lens INPUT OUTPUT" unless ARGV.size == 2
lease = ML::Metal::ProcessLease.acquire
begin
  raise "Metal unavailable" unless ML::Metal::Device.init!
  model = ML::GGUF::QwenImage21Weights.from_gguf(ENV["QWEN_IMAGE21_GGUF"])
  begin
    config = model.transformer_config
    backend = ML::GGUF::QwenImage21MetalProjectionBackend.new(strict: true)
    time_input = ML::GGUF::QwenImage21TransformerCPU.time_embedding_for_resident(0.35_f32, config)
    fused = backend.project_timestep_layers(time_input, 2, model.timestep_linear_1, model.timestep_linear_2,
      model.modulation, model.norm_out_linear)
    scales = if result = fused
               result[1]
             else
               first = backend.matmul(time_input, 2, model.timestep_linear_1, Array(Float32).new(config.hidden_dim, 0_f32))
               first.map! { |v| v / (1_f32 + Math.exp(-v)) }
               second = backend.matmul(first, 2, model.timestep_linear_2, Array(Float32).new(config.hidden_dim, 0_f32))
               second.map! { |v| v / (1_f32 + Math.exp(-v)) }
               backend.matmul(second, 2, model.norm_out_linear, Array(Float32).new(config.hidden_dim, 0_f32))
             end
    # Causal target rows select timestep row zero.
    scale = scales[0, config.hidden_dim]
    ScenePivotLensIO.run(ARGV[0], ARGV[1], config.hidden_dim, config.output_dim) do |hidden|
      normalized = ML::GGUF::QwenImage21MetalBlock.scene_pivot_normalize(hidden, scale, config.hidden_dim, config.block.eps)
      backend.matmul(normalized, hidden.size // config.hidden_dim, model.proj_out, Array(Float32).new(config.output_dim, 0_f32))
    end
  ensure
    model.close
  end
ensure
  lease.close
end
