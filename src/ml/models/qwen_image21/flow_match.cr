# Qwen-Image 2.1's deterministic FlowMatch Euler schedule.
#
# This is the exact configured path used by the official pipeline: linear input
# sigmas, exponential resolution-dependent shifting, terminal stretching, and
# first-order Euler updates. Optional stochastic, Karras, beta, and per-token
# variants from the generic Diffusers scheduler are intentionally out of scope.

require "./transformer"
require "digest/sha256"

module ML::GGUF
  enum QwenImage21FlowMatchSolver
    Euler
    AdamsBashforth2

    def self.parse(name : String) : QwenImage21FlowMatchSolver
      case name.downcase
      when "euler"
        Euler
      when "ab2"
        AdamsBashforth2
      else
        raise ArgumentError.new("solver must be euler or ab2")
      end
    end

    def label : String
      self == Euler ? "euler" : "ab2"
    end
  end

  enum QwenImage21ModelTimestepPrecision
    Float32
    BFloat16

    def self.parse(name : String) : QwenImage21ModelTimestepPrecision
      case name.strip.downcase
      when "float32"
        Float32
      when "bfloat16"
        BFloat16
      else
        raise ArgumentError.new("timestep precision must be float32 or bfloat16")
      end
    end

    def label : String
      self == Float32 ? "float32" : "bfloat16"
    end
  end

  enum QwenImage21LatentStatePrecision
    Float32
    BFloat16

    def self.parse(name : String) : QwenImage21LatentStatePrecision
      case name.strip.downcase
      when "float32"
        Float32
      when "bfloat16"
        BFloat16
      else
        raise ArgumentError.new("latent state precision must be float32 or bfloat16")
      end
    end

    def label : String
      self == Float32 ? "float32" : "bfloat16"
    end
  end

  module QwenImage21BFloat16
    def self.round(value : Float32, kind : String) : Float32
      raise ArgumentError.new("BF16 #{kind} conversion requires a finite value") unless value.finite?

      bits = value.unsafe_as(UInt32)
      least_significant_bit = (bits >> 16) & 1_u32
      rounding_bias = 0x7fff_u32 &+ least_significant_bit
      rounded = ((bits &+ rounding_bias) & 0xffff0000_u32).unsafe_as(Float32)
      raise ArgumentError.new("BF16 #{kind} conversion produced a non-finite value") unless rounded.finite?
      rounded
    end
  end

  struct QwenImage21FlowMatchConfig
    getter num_train_timesteps : Int32
    getter base_image_seq_len : Int32
    getter max_image_seq_len : Int32
    getter base_shift : Float32
    getter max_shift : Float32
    getter shift_terminal : Float32

    def initialize(
      @num_train_timesteps = 1000,
      @base_image_seq_len = 256,
      @max_image_seq_len = 8192,
      @base_shift = 0.5_f32,
      @max_shift = 0.9_f32,
      @shift_terminal = 0.02_f32,
    )
      raise ArgumentError.new("num_train_timesteps must be positive") unless @num_train_timesteps > 0
      unless @base_image_seq_len > 0 && @max_image_seq_len > @base_image_seq_len
        raise ArgumentError.new("image sequence bounds are invalid")
      end
      unless @shift_terminal >= 0.0_f32 && @shift_terminal < 1.0_f32
        raise ArgumentError.new("shift_terminal must be in [0, 1)")
      end
    end
  end

  class QwenImage21FlowMatchSchedule
    getter sigmas : Array(Float32)
    getter timesteps : Array(Float32)
    getter mu : Float32

    def initialize(@sigmas, @timesteps, @mu)
      unless @sigmas.size == @timesteps.size + 1
        raise ArgumentError.new("sigma schedule must include one terminal value")
      end
    end

    def step_count : Int32
      @timesteps.size
    end

    # Native F32 latents use Float32 time by default. To match the pinned BF16
    # pipeline, select BFloat16: it rounds raw t to BF16, divides by 1000, then
    # rounds the quotient to BF16 before widening it for the native backend.
    def model_timestep(
      index : Int32,
      precision : QwenImage21ModelTimestepPrecision = QwenImage21ModelTimestepPrecision::Float32,
    ) : Float32
      check_index(index)
      timestep = @timesteps[index]
      case precision
      when .float32?
        timestep / 1000.0_f32
      when .b_float16?
        rounded_timestep = round_to_bfloat16(timestep)
        round_to_bfloat16(rounded_timestep / 1000.0_f32)
      else
        raise ArgumentError.new("unsupported model timestep precision")
      end
    end

    def step(sample : Array(Float32), model_output : Array(Float32), index : Int32) : Array(Float32)
      check_index(index)
      unless sample.size == model_output.size
        raise ArgumentError.new("sample and model output sizes differ")
      end
      dt = @sigmas[index + 1] - @sigmas[index]
      Array(Float32).new(sample.size) do |value_index|
        sample[value_index] + dt * model_output[value_index]
      end
    end

    # Official MPS semantics for BF16 model values and state: preserve the
    # Float32 scheduler interval through multiplication by BF16 model output,
    # round that product to BF16, add to the widened sample in Float32, then
    # round the updated state to BF16. CPU scalar promotion can pre-round dt
    # and is not equivalent for all coordinates.
    def step_bfloat16(sample : Array(Float32), model_output : Array(Float32), index : Int32) : Array(Float32)
      check_index(index)
      unless sample.size == model_output.size
        raise ArgumentError.new("sample and model output sizes differ")
      end
      dt = @sigmas[index + 1] - @sigmas[index]
      Array(Float32).new(sample.size) do |value_index|
        bf16_model_output = QwenImage21BFloat16.round(model_output[value_index], "latent")
        bf16_product = QwenImage21BFloat16.round(dt * bf16_model_output, "latent")
        QwenImage21BFloat16.round(sample[value_index] + bf16_product, "latent")
      end
    end

    # Variable-step Adams-Bashforth 2 using h_i / h_(i-1), where h is the
    # signed sigma interval. The first denoising step must use Euler because
    # there is no previous model output.
    def step_ab2(
      sample : Array(Float32),
      model_output : Array(Float32),
      previous_model_output : Array(Float32),
      index : Int32,
    ) : Array(Float32)
      check_index(index)
      raise ArgumentError.new("AB2 requires a previous denoising step") if index == 0
      unless sample.size == model_output.size && sample.size == previous_model_output.size
        raise ArgumentError.new("sample and model output sizes differ")
      end

      dt = @sigmas[index + 1] - @sigmas[index]
      previous_dt = @sigmas[index] - @sigmas[index - 1]
      unless dt.finite? && previous_dt.finite? && dt != 0.0_f32 && previous_dt != 0.0_f32
        raise ArgumentError.new("AB2 requires finite nonzero sigma intervals")
      end
      ratio = dt / previous_dt
      raise ArgumentError.new("AB2 step ratio must be finite") unless ratio.finite?

      previous_weight = ratio / 2.0_f32
      current_weight = 1.0_f32 + previous_weight
      Array(Float32).new(sample.size) do |value_index|
        derivative = current_weight * model_output[value_index] -
                     previous_weight * previous_model_output[value_index]
        sample[value_index] + dt * derivative
      end
    end

    private def check_index(index : Int32) : Nil
      unless index >= 0 && index < step_count
        raise IndexError.new("flow step #{index} is outside 0...#{step_count}")
      end
    end

    private def round_to_bfloat16(value : Float32) : Float32
      QwenImage21BFloat16.round(value, "timestep")
    end
  end

  module QwenImage21FlowMatch
    def self.calculate_mu(
      image_seq_len : Int32,
      config : QwenImage21FlowMatchConfig = QwenImage21FlowMatchConfig.new,
    ) : Float32
      raise ArgumentError.new("image_seq_len must be positive") unless image_seq_len > 0
      slope = (config.max_shift - config.base_shift).to_f64 /
              (config.max_image_seq_len - config.base_image_seq_len)
      intercept = config.base_shift - slope * config.base_image_seq_len
      (image_seq_len * slope + intercept).to_f32
    end

    def self.schedule(
      num_inference_steps : Int32,
      image_seq_len : Int32,
      config : QwenImage21FlowMatchConfig = QwenImage21FlowMatchConfig.new,
    ) : QwenImage21FlowMatchSchedule
      unless num_inference_steps >= 2
        raise ArgumentError.new("num_inference_steps must be at least two")
      end
      mu = calculate_mu(image_seq_len, config)

      sigmas = Array(Float32).new(num_inference_steps) do |index|
        fraction = index.to_f64 / (num_inference_steps - 1)
        (1.0_f64 + fraction * (1.0_f64 / num_inference_steps - 1.0_f64)).to_f32
      end

      # Diffusers passes float32 sigmas into NumPy's scheduler path. Keep the
      # elementwise shift operations in float32 as NumPy does with those arrays.
      exponential = Math.exp(mu.to_f64).to_f32
      sigmas.map! do |sigma|
        reciprocal = 1.0_f32 / sigma
        exponential / (exponential + (reciprocal - 1.0_f32))
      end

      one_minus_last = 1.0_f64 - sigmas.last
      terminal_scale = one_minus_last / (1.0_f64 - config.shift_terminal)
      terminal_scale_f32 = terminal_scale.to_f32
      sigmas.map! do |sigma|
        remaining = (1.0_f32 - sigma) / terminal_scale_f32
        1.0_f32 - remaining
      end

      timesteps = sigmas.map { |sigma| sigma * config.num_train_timesteps }
      sigmas << 0.0_f32
      QwenImage21FlowMatchSchedule.new(sigmas, timesteps, mu)
    end

    def self.denoise(
      initial_latents : Array(Float32),
      schedule : QwenImage21FlowMatchSchedule,
      step_observer : Proc(Int32, Float32, Float32, Time::Span, Nil)? = nil,
      step_latent_hash_observer : Proc(Int32, Float32, String, Nil)? = nil,
      step_latent_snapshot_observer : Proc(Int32, Float32, Array(Float32), Nil)? = nil,
      solver : QwenImage21FlowMatchSolver = QwenImage21FlowMatchSolver::Euler,
      timestep_precision : QwenImage21ModelTimestepPrecision = QwenImage21ModelTimestepPrecision::Float32,
      latent_state_precision : QwenImage21LatentStatePrecision = QwenImage21LatentStatePrecision::Float32,
      &predictor : Array(Float32), Float32, Int32 -> Array(Float32)
    ) : Array(Float32)
      denoise_until(
        initial_latents, schedule,
        0, schedule.step_count,
        step_observer: step_observer,
        step_latent_hash_observer: step_latent_hash_observer,
        step_latent_snapshot_observer: step_latent_snapshot_observer,
        solver: solver,
        timestep_precision: timestep_precision,
        latent_state_precision: latent_state_precision,
      ) { |latents, timestep, index| yield latents, timestep, index }.latents
    end

    # Continue the same schedule from an already completed state. `stop_after_step`
    # is the exclusive scheduler index, so a value of 6 means evaluations 0..5
    # have completed and a resumed call starts with evaluation 6.
    def self.denoise_until(
      initial_latents : Array(Float32),
      schedule : QwenImage21FlowMatchSchedule,
      start_step_index : Int32,
      stop_after_step : Int32,
      step_observer : Proc(Int32, Float32, Float32, Time::Span, Nil)? = nil,
      step_latent_hash_observer : Proc(Int32, Float32, String, Nil)? = nil,
      step_latent_snapshot_observer : Proc(Int32, Float32, Array(Float32), Nil)? = nil,
      solver : QwenImage21FlowMatchSolver = QwenImage21FlowMatchSolver::Euler,
      timestep_precision : QwenImage21ModelTimestepPrecision = QwenImage21ModelTimestepPrecision::Float32,
      latent_state_precision : QwenImage21LatentStatePrecision = QwenImage21LatentStatePrecision::Float32,
      &predictor : Array(Float32), Float32, Int32 -> Array(Float32)
    ) : QwenImage21FlowMatchTrajectory
      unless start_step_index.in?(0..schedule.step_count)
        raise ArgumentError.new("start step index is outside the flow schedule")
      end
      unless stop_after_step.in?(start_step_index..schedule.step_count)
        raise ArgumentError.new("stop step index is outside the remaining flow schedule")
      end
      if start_step_index > 0 && solver == QwenImage21FlowMatchSolver::AdamsBashforth2
        raise ArgumentError.new("resumed Adams-Bashforth 2 requires saved solver history")
      end
      if solver == QwenImage21FlowMatchSolver::AdamsBashforth2 &&
         latent_state_precision == QwenImage21LatentStatePrecision::BFloat16
        raise ArgumentError.new("bfloat16 latent state precision requires the euler solver")
      end

      latents = if latent_state_precision == QwenImage21LatentStatePrecision::BFloat16
                  initial_latents.map { |value| QwenImage21BFloat16.round(value, "latent") }
                else
                  initial_latents.dup
                end
      previous_model_output : Array(Float32)? = nil
      last_model_output : Array(Float32)? = nil
      next_step_index = start_step_index
      (start_step_index...stop_after_step).each do |index|
        step_started_at = Time.instant if step_observer
        model_timestep = schedule.model_timestep(index, timestep_precision)
        model_output = yield latents, model_timestep, index
        unless model_output.all?(&.finite?)
          raise ArgumentError.new("transformer produced non-finite output at denoising step #{index}")
        end
        if solver == QwenImage21FlowMatchSolver::AdamsBashforth2
          if index > 0
            latents = schedule.step_ab2(
              latents, model_output, previous_model_output.not_nil!, index,
            )
          else
            # AB2 has no history on the first step, so start with Euler.
            latents = schedule.step(latents, model_output, index)
          end
          previous_model_output = model_output.dup
        else
          # Keep the default Euler path and its operation ordering unchanged.
          latents = if latent_state_precision == QwenImage21LatentStatePrecision::BFloat16
                      schedule.step_bfloat16(latents, model_output, index)
                    else
                      schedule.step(latents, model_output, index)
                    end
        end
        unless latents.all?(&.finite?)
          raise ArgumentError.new("non-finite latents after denoising step #{index}")
        end
        if stop_after_step < schedule.step_count && index + 1 == stop_after_step
          last_model_output = model_output.dup
        end
        next_step_index = index + 1
        if observer = step_observer
          observer.call(
            index, schedule.sigmas[index], schedule.timesteps[index],
            Time.instant - step_started_at.not_nil!,
          )
        end
        if observer = step_latent_hash_observer
          observer.call(
            index, schedule.timesteps[index], float32_latents_sha256(latents),
          )
        end
        if observer = step_latent_snapshot_observer
          observer.call(index, schedule.timesteps[index], latents.dup)
        end
      end
      QwenImage21FlowMatchTrajectory.new(latents, next_step_index, last_model_output)
    end

    private def self.float32_latents_sha256(latents : Array(Float32)) : String
      # Hash the portable latent payload representation, not host-native memory.
      bytes = IO::Memory.new(latents.size * sizeof(Float32))
      latents.each { |value| bytes.write_bytes(value, IO::ByteFormat::LittleEndian) }
      Digest::SHA256.hexdigest(bytes.to_slice)
    end
  end

  class QwenImage21FlowMatchTrajectory
    getter latents : Array(Float32)
    getter next_step_index : Int32
    getter last_model_output : Array(Float32)?

    def initialize(@latents, @next_step_index, @last_model_output)
    end
  end

  class QwenImage21DenoisingResult
    getter latents : Array(Float32)
    getter schedule : QwenImage21FlowMatchSchedule
    getter transformer_evaluations : Int32
    getter next_step_index : Int32
    getter last_model_output : Array(Float32)?
    getter resume_cache_prime_ms : Float64?

    def initialize(@latents, @schedule, @transformer_evaluations, @next_step_index,
                   @last_model_output, @resume_cache_prime_ms = nil)
    end
  end

  # Batch-one latent denoising driver for the admitted transformer reference.
  # The caller supplies VLM embeddings and optional condition-image latents;
  # target placeholder slots are appended exactly as in the official pipeline.
  module QwenImage21LatentDenoiser
    def self.run(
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
      backend : ComputeBackend = F32Backend.new,
      layer_stack_backend : QwenImage21LayerStackBackend? = nil,
      step_observer : Proc(Int32, Float32, Float32, Time::Span, Nil)? = nil,
      step_latent_hash_observer : Proc(Int32, Float32, String, Nil)? = nil,
      step_latent_snapshot_observer : Proc(Int32, Float32, Array(Float32), Nil)? = nil,
      solver : QwenImage21FlowMatchSolver = QwenImage21FlowMatchSolver::Euler,
      timestep_precision : QwenImage21ModelTimestepPrecision = QwenImage21ModelTimestepPrecision::Float32,
      latent_state_precision : QwenImage21LatentStatePrecision = QwenImage21LatentStatePrecision::Float32,
      start_step_index : Int32 = 0,
      stop_after_step : Int32? = nil,
      prime_prefix_cache_on_resume : Bool = false,
    ) : QwenImage21DenoisingResult
      raise ArgumentError.new("img_shapes must contain a target image") if img_shapes.empty?
      unless config.input_dim == config.output_dim
        raise ArgumentError.new("denoising requires equal transformer input and output dimensions")
      end
      target_tokens = shape_tokens(img_shapes.last)
      condition_tokens = img_shapes.first(img_shapes.size - 1).sum { |shape| shape_tokens(shape) }
      unless initial_target_latents.size == target_tokens * config.input_dim
        raise ArgumentError.new("target latent size mismatch")
      end
      unless condition_latents.size == condition_tokens * config.input_dim
        raise ArgumentError.new("condition latent size mismatch")
      end
      unless encoder_hidden_states.size.divisible_by?(config.context_dim)
        raise ArgumentError.new("encoder hidden state size mismatch")
      end
      encoder_tokens = encoder_hidden_states.size // config.context_dim
      unless encoder_img_mask.size == encoder_tokens
        raise ArgumentError.new("encoder image mask size mismatch")
      end
      unless target_tokens.divisible_by?(QwenImage21TransformerCPU::IMG_TOKENS_PER_SLOT)
        raise ArgumentError.new("target image token count must be divisible by four")
      end

      transformer_mask = encoder_img_mask.dup
      (target_tokens // QwenImage21TransformerCPU::IMG_TOKENS_PER_SLOT).times do
        transformer_mask << true
      end
      schedule = QwenImage21FlowMatch.schedule(
        num_inference_steps, target_tokens, scheduler_config
      )
      stop_step = stop_after_step || schedule.step_count
      evaluations = 0
      resume_cache_prime_ms : Float64? = nil
      if prime_prefix_cache_on_resume
        raise ArgumentError.new("prefix cache priming requires a resumed scheduler index") if start_step_index == 0
        raise ArgumentError.new("prefix cache priming requires a remaining scheduler step") if start_step_index >= schedule.step_count
        raise ArgumentError.new("prefix cache priming requires Euler") unless solver == QwenImage21FlowMatchSolver::Euler
        resident_projection = backend.as?(QwenImage21ResidentInputProjectionBackend)
        unless resident_projection && resident_projection.resident_input?
          raise ArgumentError.new("prefix cache priming requires resident input projection")
        end
        resident_stack = layer_stack_backend.as?(QwenImage21ResidentInputStackBackend)
        metrics = layer_stack_backend.as?(QwenImage21PrefixCacheMetrics)
        unless resident_stack && metrics
          raise ArgumentError.new("prefix cache priming requires a measurable resident cache backend")
        end

        builds_before = metrics.prefix_cache_builds
        hits_before = metrics.prefix_cache_hits
        prime_latents = if latent_state_precision == QwenImage21LatentStatePrecision::BFloat16
                          initial_target_latents.map { |value| QwenImage21BFloat16.round(value, "latent") }
                        else
                          initial_target_latents
                        end
        prime_started_at = Time.instant
        QwenImage21TransformerCPU.forward(
          condition_latents + prime_latents,
          encoder_hidden_states,
          schedule.model_timestep(start_step_index, timestep_precision),
          img_shapes,
          transformer_mask,
          weights,
          config,
          encoder_hidden_states_mask: encoder_hidden_states_mask,
          backend: backend,
          layer_stack_backend: layer_stack_backend,
        )
        resume_cache_prime_ms = (Time.instant - prime_started_at).total_milliseconds
        unless metrics.prefix_cache_builds == builds_before + 1 &&
               metrics.prefix_cache_hits == hits_before
          raise ArgumentError.new("resume prefix cache priming did not build exactly one native prefix cache")
        end
      end
      trajectory = QwenImage21FlowMatch.denoise_until(
        initial_target_latents, schedule, start_step_index, stop_step,
        step_observer: step_observer,
        step_latent_hash_observer: step_latent_hash_observer,
        step_latent_snapshot_observer: step_latent_snapshot_observer,
        solver: solver,
        timestep_precision: timestep_precision,
        latent_state_precision: latent_state_precision,
      ) do |target_latents, timestep, _index|
        result = QwenImage21TransformerCPU.forward(
          condition_latents + target_latents,
          encoder_hidden_states,
          timestep,
          img_shapes,
          transformer_mask,
          weights,
          config,
          encoder_hidden_states_mask: encoder_hidden_states_mask,
          backend: backend,
          layer_stack_backend: layer_stack_backend,
        )
        evaluations += 1
        result.output.last(target_tokens * config.output_dim)
      end
      QwenImage21DenoisingResult.new(
        trajectory.latents, schedule, evaluations,
        trajectory.next_step_index, trajectory.last_model_output,
        resume_cache_prime_ms,
      )
    end

    private def self.shape_tokens(shape : StaticArray(Int32, 3)) : Int32
      shape[0] * shape[1] * shape[2]
    end
  end
end
