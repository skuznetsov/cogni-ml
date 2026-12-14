require "../flow_match"
require "./transformer"

module ML::GGUF
  class QwenImage21MetalDenoisingResult
    getter buffer : ML::MetalBuffer
    getter elements : Int32
    getter transformer_evaluations : Int32
    getter final_readbacks : Int32
    getter diagnostic_readbacks : Int32

    def initialize(@buffer, @elements, @transformer_evaluations,
                   @final_readbacks, @diagnostic_readbacks = 0)
      @released = false
    end

    # Borrowed GPU output. Its lifetime is bounded by this result's `release`.
    def read_latents : Array(Float32)
      raise ArgumentError.new("resident Qwen-Image latents have been released") if @released
      @diagnostic_readbacks += 1
      QwenImage21MetalFlowMatch.read_latents(@buffer, @elements)
    end

    def release : Nil
      return if @released
      @released = true
      @buffer.release
    end

    def finalize
      release
    rescue
      nil
    end
  end

  module QwenImage21MetalFlowMatch
    {% if flag?(:cpu_only) %}
      def self.euler_step(
        sample : ML::MetalBuffer, model_output : ML::MetalBuffer,
        model_offset : Int32, count : Int32, delta : Float32,
      ) : ML::MetalBuffer
        raise "Metal disabled (cpu_only)"
      end

      def self.read_latents(buffer : ML::MetalBuffer, count : Int32) : Array(Float32)
        raise "Metal disabled (cpu_only)"
      end
    {% else %}
      private EULER_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen_image21/euler.metal") }}

      def self.euler_step(
        sample : ML::MetalBuffer, model_output : ML::MetalBuffer,
        model_offset : Int32, count : Int32, delta : Float32,
      ) : ML::MetalBuffer
        raise ArgumentError.new("Euler latent count must be positive") unless count > 0
        raise ArgumentError.new("Euler sample buffer is too small") unless sample.valid? && sample.element_count == count
        raise ArgumentError.new("Euler model output offset is negative") if model_offset < 0
        unless model_output.valid? && model_offset.to_i64 + count <= model_output.element_count
          raise ArgumentError.new("Euler model output slice is too small")
        end
        raise ArgumentError.new("Euler sigma delta must be finite") unless delta.finite?

        output = ML::MetalBuffer.new(count.to_i64 * sizeof(Float32), ML::StorageMode::Private)
        error_flag = ML::MetalBuffer.new(sizeof(Float32).to_i64, ML::StorageMode::Shared)
        begin
          error_flag.write([0.0_f32])
          ML::Metal::Dispatch.execute(euler_pipeline) do |encoder|
            encoder.set_buffer(sample, 0)
            encoder.set_buffer(model_output, 1)
            encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write)
            encoder.set_value(count.to_u32, 3)
            encoder.set_value(model_offset.to_u32, 4)
            encoder.set_value(delta, 5)
            encoder.set_buffer(error_flag, 6, ML::Metal::BufferAccess::ReadWrite)
            encoder.dispatch_1d(count, 256)
          end
          if error_flag.read(1)[0].unsafe_as(UInt32) != 0
            raise ArgumentError.new("non-finite model output or latents during Euler update")
          end
          output
        rescue ex
          output.release
          raise ex
        ensure
          error_flag.release
        end
      end

      def self.read_latents(buffer : ML::MetalBuffer, count : Int32) : Array(Float32)
        raise ArgumentError.new("latent read count must be positive") unless count > 0
        bytes = count.to_i64 * sizeof(Float32)
        unless buffer.valid? && buffer.size >= bytes
          raise ArgumentError.new("latent buffer is too small")
        end
        raise ArgumentError.new("diagnostic latent staging copy exceeds Metal blit bounds") if bytes > Int32::MAX

        staging = ML::MetalBuffer.new(bytes, ML::StorageMode::Shared)
        begin
          ML::Metal::Dispatch.execute_blit do |blit|
            blit.copy_buffer(buffer, 0, staging, 0, bytes.to_i32)
          end
          staging.read(count)
        ensure
          staging.release
        end
      end

      private def self.euler_pipeline : ML::Metal::ComputePipeline
        ML::Metal::PipelineCache.get("qwen_image21_euler_step") do
          ML::Metal::ComputePipeline.new("qwen_image21_euler_step", EULER_SOURCE)
        end
      end
    {% end %}
  end

  module QwenImage21LatentDenoiser
    # Full-schedule Float32 Euler path. The initial projection runs over all
    # rows and captures its certified prefix; later target states stay on Metal
    # through both the transformer input projection and scheduler update.
    # Preview/resume, AB2, BF16 state, or unsupported layouts use `run`.
    def self.run_metal_resident(
      initial_target_latents : Array(Float32),
      condition_latents : Array(Float32),
      encoder_hidden_states : Array(Float32),
      img_shapes : Array(StaticArray(Int32, 3)),
      encoder_img_mask : Array(Bool),
      weights : QwenImage21TransformerWeights,
      config : QwenImage21TransformerConfig,
      num_inference_steps = 40,
      encoder_hidden_states_mask : Array(Bool)? = nil,
      scheduler_config : QwenImage21FlowMatchConfig = QwenImage21FlowMatchConfig.new,
      backend : QwenImage21MetalProjectionBackend = QwenImage21MetalProjectionBackend.new(strict: true),
      layer_stack_backend : QwenImage21MetalLayerStackBackend = QwenImage21MetalLayerStackBackend.new,
      step_observer : Proc(Int32, Float32, Float32, Time::Span, Nil)? = nil,
      step_latent_hash_observer : Proc(Int32, Float32, String, Nil)? = nil,
      step_latent_snapshot_observer : Proc(Int32, Float32, Array(Float32), Nil)? = nil,
      timestep_precision : QwenImage21ModelTimestepPrecision = QwenImage21ModelTimestepPrecision::Float32,
    ) : QwenImage21MetalDenoisingResult
      raise ArgumentError.new("img_shapes must contain a target image") if img_shapes.empty?
      QwenImage21TransformerCPU.validate_weights_for_resident(weights, config)
      raise ArgumentError.new("resident denoising requires equal input and output dimensions") unless config.input_dim == config.output_dim
      raise ArgumentError.new("resident denoising requires causal target conditioning") unless config.causal_condition
      raise ArgumentError.new("resident denoising requires strict Metal text projection") unless backend.strict? && backend.resident_input?
      raise ArgumentError.new("Qwen-Image Metal layer stack is unavailable") unless QwenImage21MetalLayerStackBackend.available?

      target_tokens = qwen_shape_tokens(img_shapes.last)
      condition_tokens = img_shapes.first(img_shapes.size - 1).sum { |shape| qwen_shape_tokens(shape) }
      raise ArgumentError.new("target latent size mismatch") unless initial_target_latents.size == target_tokens * config.input_dim
      raise ArgumentError.new("condition latent size mismatch") unless condition_latents.size == condition_tokens * config.input_dim
      unless encoder_hidden_states.size.divisible_by?(config.context_dim)
        raise ArgumentError.new("encoder hidden state size mismatch")
      end
      encoder_tokens = encoder_hidden_states.size // config.context_dim
      raise ArgumentError.new("encoder image mask size mismatch") unless encoder_img_mask.size == encoder_tokens
      unless target_tokens.divisible_by?(QwenImage21TransformerCPU::IMG_TOKENS_PER_SLOT)
        raise ArgumentError.new("target image token count must be divisible by four")
      end

      transformer_mask = encoder_img_mask.dup
      (target_tokens // QwenImage21TransformerCPU::IMG_TOKENS_PER_SLOT).times { transformer_mask << true }
      layout = QwenImage21TransformerCPU.build_layout(
        transformer_mask, img_shapes, encoder_tokens, encoder_hidden_states_mask,
      )
      prefix_tokens = layout.target_token_mask.index(true) ||
                      raise ArgumentError.new("resident denoising target mask is empty")
      unless layout.target_token_mask.first(prefix_tokens).none? &&
             layout.target_token_mask[prefix_tokens..].all? &&
             QwenImage21MetalRawPrefixCertificate.prefix_closed?(layout, prefix_tokens)
        raise ArgumentError.new("resident denoising requires a closed image-only target suffix")
      end

      schedule = QwenImage21FlowMatch.schedule(
        num_inference_steps, target_tokens, scheduler_config,
      )
      projected_text = QwenImage21TransformerCPU.project_text_for_resident(
        encoder_hidden_states, encoder_tokens, weights, config, backend,
      )
      unless projected_text.size == encoder_tokens * config.hidden_dim
        raise ArgumentError.new("resident text projection size mismatch")
      end

      target_elements = target_tokens * config.output_dim
      target_bytes = target_elements.to_i64 * sizeof(Float32)
      raise ArgumentError.new("resident target extent exceeds Metal kernel bounds") if target_elements <= 0 || target_elements.to_u64 > UInt32::MAX
      raise ArgumentError.new("resident target extent exceeds diagnostic blit bounds") if target_bytes > Int32::MAX
      current_sample = ML::MetalBuffer.from_array(initial_target_latents, ML::StorageMode::Shared)
      transformer_evaluations = 0
      final_readbacks = 0
      diagnostic_readbacks = 0
      first_image_input = condition_latents + initial_target_latents

      begin
        schedule.step_count.times do |index|
          step_started_at = Time.instant if step_observer
          timestep = schedule.model_timestep(index, timestep_precision)
          time_input = QwenImage21TransformerCPU.time_embedding_for_resident(timestep, config)
          model_output = if index == 0
                           layer_stack_backend.forward_resident_cached_input_buffer(
                             first_image_input, encoder_hidden_states, projected_text,
                             time_input, transformer_mask, layout, weights, config,
                             prefix_tokens,
                           )
                         else
                           layer_stack_backend.forward_resident_cached_target_buffer(
                             condition_latents, current_sample, target_tokens,
                             encoder_hidden_states, projected_text, time_input,
                             transformer_mask, layout, weights, config, prefix_tokens,
                           )
                         end
          transformer_evaluations += 1
          final_readbacks += layer_stack_backend.last_stats.not_nil!.final_readbacks
          delta = schedule.sigmas[index + 1] - schedule.sigmas[index]
          next_sample = begin
            QwenImage21MetalFlowMatch.euler_step(
              current_sample, model_output, prefix_tokens * config.output_dim,
              target_elements, delta,
            )
          ensure
            model_output.release
          end
          current_sample.release
          current_sample = next_sample

          if observer = step_observer
            observer.call(
              index, schedule.sigmas[index], schedule.timesteps[index],
              Time.instant - step_started_at.not_nil!,
            )
          end
          if step_latent_hash_observer || step_latent_snapshot_observer
            observed_latents = QwenImage21MetalFlowMatch.read_latents(current_sample, target_elements)
            diagnostic_readbacks += 1
            unless observed_latents.all?(&.finite?)
              raise ArgumentError.new("non-finite latents after denoising step #{index}")
            end
            if observer = step_latent_hash_observer
              observer.call(index, schedule.timesteps[index], qwen_latent_sha256(observed_latents))
            end
            if observer = step_latent_snapshot_observer
              observer.call(index, schedule.timesteps[index], observed_latents.dup)
            end
          end
        end

        QwenImage21MetalDenoisingResult.new(
          current_sample, target_elements, transformer_evaluations,
          final_readbacks, diagnostic_readbacks,
        )
      rescue ex
        current_sample.release
        raise ex
      end
    end

    private def self.qwen_shape_tokens(shape : StaticArray(Int32, 3)) : Int32
      raise ArgumentError.new("only single-frame image shapes are supported") unless shape[0] == 1
      raise ArgumentError.new("image height and width must be positive") unless shape[1] > 0 && shape[2] > 0
      shape[0] * shape[1] * shape[2]
    end

    private def self.qwen_latent_sha256(latents : Array(Float32)) : String
      bytes = IO::Memory.new(latents.size * sizeof(Float32))
      latents.each { |value| bytes.write_bytes(value, IO::ByteFormat::LittleEndian) }
      Digest::SHA256.hexdigest(bytes.to_slice)
    end
  end
end
