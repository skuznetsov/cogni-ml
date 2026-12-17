#!/usr/bin/env crystal

# Run the native GGUF Metal DiT on a Qwen3-VL prompt-conditioning bundle.
# Both the native and reference text encoders can produce the input bundle.
require "digest/sha256"
require "json"
require "../src/ml/gguf/qwen_image21_conditioning_bundle"
require "../src/ml/gguf/qwen_image21_metal"
require "../src/ml/gguf/qwen_image21_weights"
require "../src/ml/gguf/qwen_image21_flow_match"
require "../src/ml/models/qwen_image21/context_capacity"
require "../src/ml/models/qwen_image21/metal/flow_match"
require "../src/ml/models/qwen_image21/metal/vae_decode"
require "../src/ml/models/qwen_image21/generation_worker_protocol"
require "../src/ml/core/png"
require "../src/ml/metal/autorelease_pool"
require "../src/ml/metal/process_lease"

private def write_latent_bundle(
  output_dir : String,
  conditioning : ML::GGUF::QwenImage21ConditioningBundle,
  latents : Array(Float32),
  steps : Int32,
  solver : ML::GGUF::QwenImage21FlowMatchSolver,
  timestep_precision : ML::GGUF::QwenImage21ModelTimestepPrecision,
  latent_state_precision : ML::GGUF::QwenImage21LatentStatePrecision,
  gguf_path : String,
  preview_completed_steps : Int32? = nil,
  resumed_from_step_index : Int32? = nil,
) : Nil
  expected = conditioning.latent_height * conditioning.latent_width * 64
  raise ArgumentError.new("denoiser output size mismatch") unless latents.size == expected
  raise ArgumentError.new("denoiser produced non-finite latents") unless latents.all?(&.finite?)

  Dir.mkdir_p(output_dir)
  payload_path = File.join(output_dir, "qwen_image21_latents.bin")
  manifest_path = File.join(output_dir, "qwen_image21_latents.json")
  if File.exists?(payload_path) || File.exists?(manifest_path)
    raise ArgumentError.new("output bundle already exists in #{output_dir}")
  end

  File.open(payload_path, "w") do |io|
    latents.each { |value| io.write_bytes(value, IO::ByteFormat::LittleEndian) }
  end
  manifest = JSON.build do |json|
    json.object do
      json.field "format", "qwen-image21-latents-v1"
      json.field "model_id", "Qwen/Qwen-Image-2.1"
      json.field "layout", "tokens_hwc"
      json.field "channels", 64
      json.field "latent_height", conditioning.latent_height
      json.field "latent_width", conditioning.latent_width
      json.field "image_height", conditioning.image_height
      json.field "image_width", conditioning.image_width
      json.field "dtype", "float32-le"
      json.field "scaling", "diffusers_normalized"
      json.field "payload", "qwen_image21_latents.bin"
      json.field "payload_bytes", latents.size * sizeof(Float32)
      json.field "model_revision", conditioning.model_revision
      json.field "conditioning_payload_sha256", conditioning.conditioning_payload_sha256
      json.field "seed", conditioning.seed
      json.field "prompt", conditioning.prompt
      json.field "denoising_steps", steps
      json.field "flow_match_solver", solver.label
      json.field "model_timestep_precision", timestep_precision.label
      json.field "latent_state_precision", latent_state_precision.label
      json.field "dit_gguf", File.expand_path(gguf_path)
      if completed_steps = preview_completed_steps
        json.field "denoising_complete", false
        json.field "denoising_completed_steps", completed_steps
        json.field "denoising_next_step_index", completed_steps
        json.field "preview_latent_kind", "euler_velocity_clean_estimate"
      elsif start_index = resumed_from_step_index
        json.field "denoising_resumed_from_step_index", start_index
      end
    end
  end
  File.write(manifest_path, manifest)
  puts "latent_bundle=#{manifest_path} tokens=#{conditioning.latent_height * conditioning.latent_width} steps=#{steps}"
end

private def resolve_new_step_latent_directory(path : String?, output_dir : String) : String?
  return nil unless path
  abort "QWEN_IMAGE21_STEP_LATENT_DIR must not be empty" if path.empty?

  expanded = File.expand_path(path)
  output_path = File.expand_path(output_dir)
  abort "step latent directory must differ from output directory" if expanded == output_path
  if File.exists?(expanded) || Dir.exists?(expanded) || File.symlink?(expanded)
    abort "step latent directory already exists: #{expanded}"
  end

  parent = File.dirname(expanded)
  abort "step latent directory parent does not exist: #{parent}" unless Dir.exists?(parent)
  expanded
end

private DENOISE_CHECKPOINT_FORMAT = "qwen-image21-denoise-checkpoint-v1"
private DENOISER_ENV_FLAGS        = [
  "QWEN_IMAGE21_FAST_MMA",
  "QWEN_IMAGE21_FAST_MMA_DENSE_ATTENTION",
  "QWEN_IMAGE21_MM128_Q5_INPUT_FIRST",
  "QWEN_IMAGE21_FAST_MMA_SHARED_K",
]

private def assert_checkpoint(condition : Bool, message : String) : Nil
  raise ArgumentError.new(message) unless condition
end

private def float32_payload(latents : Array(Float32)) : Bytes
  bytes = IO::Memory.new(latents.size * sizeof(Float32))
  latents.each { |value| bytes.write_bytes(value, IO::ByteFormat::LittleEndian) }
  bytes.to_slice
end

private def float32_bits(value : Float32) : String
  value.unsafe_as(UInt32).to_s(16).rjust(8, '0')
end

private def denoiser_environment_flags : Hash(String, String?)
  DENOISER_ENV_FLAGS.to_h { |name| {name, ENV[name]?} }
end

private def write_checkpoint(
  directory : String,
  conditioning : ML::GGUF::QwenImage21ConditioningBundle,
  latents : Array(Float32),
  completed_steps : Int32,
  steps : Int32,
  schedule : ML::GGUF::QwenImage21FlowMatchSchedule,
  solver : ML::GGUF::QwenImage21FlowMatchSolver,
  timestep_precision : ML::GGUF::QwenImage21ModelTimestepPrecision,
  latent_state_precision : ML::GGUF::QwenImage21LatentStatePrecision,
  gguf_path : String,
) : Nil
  expected = conditioning.latent_height * conditioning.latent_width * 64
  assert_checkpoint(latents.size == expected, "checkpoint state size mismatch")
  assert_checkpoint(latents.all?(&.finite?), "checkpoint state contains non-finite latents")
  assert_checkpoint(steps == 12 && completed_steps == 6,
    "Qwen Image 2.1 preview checkpoints require step 6 of 12")
  gguf_info = File.info(gguf_path)

  Dir.mkdir_p(directory)
  payload_path = File.join(directory, "checkpoint.f32")
  manifest_path = File.join(directory, "checkpoint.json")
  assert_checkpoint(!File.exists?(payload_path) && !File.symlink?(payload_path),
    "checkpoint payload already exists: #{payload_path}")
  assert_checkpoint(!File.exists?(manifest_path) && !File.symlink?(manifest_path),
    "checkpoint manifest already exists: #{manifest_path}")
  payload = float32_payload(latents)
  payload_sha256 = Digest::SHA256.hexdigest(payload)
  manifest = JSON.build do |json|
    json.object do
      json.field "format", DENOISE_CHECKPOINT_FORMAT
      json.field "payload", "checkpoint.f32"
      json.field "payload_dtype", "float32-le"
      json.field "payload_layout", "tokens_hwc"
      json.field "payload_bytes", payload.size
      json.field "payload_sha256", payload_sha256
      json.field "channels", 64
      json.field "latent_height", conditioning.latent_height
      json.field "latent_width", conditioning.latent_width
      json.field "completed_steps", completed_steps
      json.field "next_step_index", completed_steps
      json.field "denoising_steps", steps
      json.field "flow_match_solver", solver.label
      json.field "model_timestep_precision", timestep_precision.label
      json.field "latent_state_precision", latent_state_precision.label
      json.field "conditioning_payload_sha256", conditioning.conditioning_payload_sha256
      json.field "model_revision", conditioning.model_revision
      json.field "image_width", conditioning.image_width
      json.field "image_height", conditioning.image_height
      json.field "seed", conditioning.seed
      json.field "schedule_sigmas_f32_bits", schedule.sigmas.map { |value| float32_bits(value) }
      json.field "dit_gguf_real_path", File.realpath(gguf_path)
      json.field "dit_gguf_size_bytes", gguf_info.size
      json.field "dit_gguf_mtime_unix_ns", gguf_info.modification_time.to_unix_ns
      json.field "denoiser_environment_flags" do
        json.object do
          denoiser_environment_flags.each do |name, value|
            json.field name, value
          end
        end
      end
    end
  end

  File.open(payload_path, "w") { |file| file.write(payload) }
  File.write(manifest_path, manifest)
  puts "denoise_checkpoint completed_steps=#{completed_steps} next_step_index=#{completed_steps} " \
       "payload=#{payload_path} manifest=#{manifest_path} sha256=#{payload_sha256}"
end

private def load_checkpoint(
  directory : String,
  conditioning : ML::GGUF::QwenImage21ConditioningBundle,
  steps : Int32,
  schedule : ML::GGUF::QwenImage21FlowMatchSchedule,
  solver : ML::GGUF::QwenImage21FlowMatchSolver,
  timestep_precision : ML::GGUF::QwenImage21ModelTimestepPrecision,
  latent_state_precision : ML::GGUF::QwenImage21LatentStatePrecision,
  gguf_path : String,
) : Tuple(Array(Float32), Int32)
  assert_checkpoint(directory.starts_with?('/'), "resume directory must be absolute")
  expanded = File.expand_path(directory)
  assert_checkpoint(Dir.exists?(expanded), "resume directory not found: #{expanded}")
  payload_path = File.join(expanded, "checkpoint.f32")
  manifest_path = File.join(expanded, "checkpoint.json")
  assert_checkpoint(File.file?(payload_path) && !File.symlink?(payload_path),
    "checkpoint payload not found or is a symlink: #{payload_path}")
  assert_checkpoint(File.file?(manifest_path) && !File.symlink?(manifest_path),
    "checkpoint manifest not found or is a symlink: #{manifest_path}")

  manifest = JSON.parse(File.read(manifest_path)).as_h
  assert_checkpoint(manifest["format"].as_s == DENOISE_CHECKPOINT_FORMAT,
    "unsupported denoising checkpoint format")
  assert_checkpoint(manifest["payload"].as_s == "checkpoint.f32", "checkpoint payload name mismatch")
  assert_checkpoint(manifest["payload_dtype"].as_s == "float32-le", "checkpoint payload dtype mismatch")
  assert_checkpoint(manifest["payload_layout"].as_s == "tokens_hwc", "checkpoint layout mismatch")
  assert_checkpoint(manifest["channels"].as_i == 64, "checkpoint channel count mismatch")
  assert_checkpoint(manifest["latent_height"].as_i == conditioning.latent_height &&
                    manifest["latent_width"].as_i == conditioning.latent_width,
    "checkpoint latent shape mismatch")
  assert_checkpoint(steps == 12 && manifest["denoising_steps"].as_i == steps,
    "checkpoint denoising step count mismatch")
  completed_steps = manifest["completed_steps"].as_i
  next_step_index = manifest["next_step_index"].as_i
  assert_checkpoint(completed_steps == 6 && next_step_index == 6 && next_step_index < steps,
    "checkpoint completed step range is invalid")
  assert_checkpoint(manifest["flow_match_solver"].as_s == solver.label,
    "checkpoint solver flag mismatch")
  assert_checkpoint(manifest["model_timestep_precision"].as_s == timestep_precision.label,
    "checkpoint timestep precision flag mismatch")
  assert_checkpoint(manifest["latent_state_precision"].as_s == latent_state_precision.label,
    "checkpoint latent precision flag mismatch")
  assert_checkpoint(solver == ML::GGUF::QwenImage21FlowMatchSolver::Euler,
    "native checkpoint resume currently requires the Euler solver")
  assert_checkpoint(manifest["conditioning_payload_sha256"].as_s == conditioning.conditioning_payload_sha256,
    "checkpoint conditioning payload mismatch")
  assert_checkpoint(manifest["model_revision"].as_s == conditioning.model_revision,
    "checkpoint conditioning model revision mismatch")
  assert_checkpoint(manifest["image_width"].as_i == conditioning.image_width &&
                    manifest["image_height"].as_i == conditioning.image_height,
    "checkpoint image dimensions mismatch")
  assert_checkpoint(manifest["seed"].as_i64 == conditioning.seed, "checkpoint seed mismatch")
  saved_sigmas = manifest["schedule_sigmas_f32_bits"].as_a.map(&.as_s)
  assert_checkpoint(saved_sigmas == schedule.sigmas.map { |value| float32_bits(value) },
    "checkpoint sigma schedule mismatch")
  gguf_info = File.info(gguf_path)
  assert_checkpoint(manifest["dit_gguf_real_path"].as_s == File.realpath(gguf_path) &&
                    manifest["dit_gguf_size_bytes"].as_i64 == gguf_info.size &&
                    manifest["dit_gguf_mtime_unix_ns"].as_i64 == gguf_info.modification_time.to_unix_ns,
    "checkpoint DiT GGUF file identity mismatch")

  saved_flags = manifest["denoiser_environment_flags"].as_h
  current_flags = denoiser_environment_flags
  assert_checkpoint(saved_flags.size == current_flags.size,
    "checkpoint denoiser flag set mismatch")
  current_flags.each do |name, value|
    assert_checkpoint(saved_flags.has_key?(name), "checkpoint denoiser flag set mismatch")
    saved = saved_flags[name]
    assert_checkpoint(saved.raw == value, "checkpoint denoiser environment flag mismatch: #{name}")
  end

  expected_values = conditioning.latent_height * conditioning.latent_width * 64
  expected_bytes = expected_values * sizeof(Float32)
  assert_checkpoint(manifest["payload_bytes"].as_i == expected_bytes,
    "checkpoint payload length metadata mismatch")
  assert_checkpoint(File.size(payload_path) == expected_bytes, "checkpoint payload length mismatch")
  payload = File.read(payload_path).to_slice
  payload_sha256 = Digest::SHA256.hexdigest(payload)
  assert_checkpoint(manifest["payload_sha256"].as_s == payload_sha256,
    "checkpoint payload checksum mismatch")
  latents = Array(Float32).new(expected_values) do |index|
    IO::ByteFormat::LittleEndian.decode(Float32, payload[index * 4, 4])
  end
  assert_checkpoint(latents.all?(&.finite?), "checkpoint payload contains non-finite latents")
  if latent_state_precision == ML::GGUF::QwenImage21LatentStatePrecision::BFloat16
    assert_checkpoint(latents.all? { |value| (value.unsafe_as(UInt32) & 0x0000ffff_u32) == 0 },
      "checkpoint payload is not BF16-exact")
  end
  {latents, next_step_index}
rescue error : Exception
  raise ArgumentError.new(error.message || "invalid denoising checkpoint")
end

private def write_unused_output_checkpoint_guard(output_dir : String) : Nil
  latent_dir = output_dir
  ["checkpoint.f32", "checkpoint.json", "qwen_image21_latents.bin", "qwen_image21_latents.json"].each do |name|
    path = File.join(latent_dir, name)
    assert_checkpoint(!File.exists?(path) && !File.symlink?(path),
      "denoising output already contains #{name}: #{path}")
  end
end

private def create_step_latent_directory(path : String?) : Nil
  return unless path

  begin
    Dir.mkdir(path)
  rescue error : File::Error
    abort "could not create new step latent directory #{path}: #{error.message}"
  end
end

private def write_step_latent_snapshot(
  directory : String,
  index : Int32,
  timestep : Float32,
  latents : Array(Float32),
) : Nil
  filename = "step-#{index.to_s.rjust(3, '0')}.bin"
  path = File.join(directory, filename)
  if File.exists?(path) || Dir.exists?(path) || File.symlink?(path)
    raise ArgumentError.new("step latent snapshot already exists: #{path}")
  end

  bytes = IO::Memory.new(latents.size * sizeof(Float32))
  latents.each { |value| bytes.write_bytes(value, IO::ByteFormat::LittleEndian) }
  payload = bytes.to_slice
  File.open(path, "w") { |file| file.write(payload) }
  sha256 = Digest::SHA256.hexdigest(payload)
  puts "denoising_step_latent index=#{index} timestep=#{timestep} " \
       "sha256=#{sha256} bytes=#{payload.size} file=#{path}"
end

private def decode_resident_rgba(model_dir : String, output_path : String,
                                 latents : ML::MetalBuffer, height : Int32, width : Int32,
                                 decoder : ML::QwenImage21::Metal::VaeDecode::Decoder?,
                                 preload : ML::QwenImage21::Metal::VaeDecode::DecoderPreload? = nil,
                                 denoised_at : Time::Instant = Time.instant,
                                 *, reclaim_cached_scratch : Bool = false) : ML::QwenImage21::Metal::VaeDecode::Decoder
  {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
    result = decoder
    ML::Metal::AutoreleasePool.with_pool do
      puts "studio_stage=decoding"
      load_started = Time.instant
      preload.try { |task| task.finish(denoised_at, ENV["QWEN_IMAGE21_STEP_TIMING"]? == "1") }
      active_decoder = (result || ML::QwenImage21::Metal::VaeDecode::Decoder.new(model_dir)).not_nil!
      decode_started = Time.instant
      pixels = active_decoder.decode_rgba_f32(latents, height, width, reclaim_scratch: !preload.nil? || reclaim_cached_scratch)
      png_started = Time.instant
      puts "vae_reclaim_scratch=1" if reclaim_cached_scratch && ENV["QWEN_IMAGE21_STEP_TIMING"]? == "1"
      image_height = height * ML::QwenImage21::Metal::VaeDecode::SPATIAL_SCALE
      image_width = width * ML::QwenImage21::Metal::VaeDecode::SPATIAL_SCALE
      rgba = ML::QwenImage21::Metal::VaeDecode::Pixels.rgba8(pixels, image_height, image_width)
      ML::PNG.write(output_path, rgba, image_width, image_height, alpha: true)
      puts "timing vae_load_ms=#{(decode_started - load_started).total_milliseconds.round(3)} " \
           "vae_decode_ms=#{(png_started - decode_started).total_milliseconds.round(3)} " \
           "png_write_ms=#{(Time.instant - png_started).total_milliseconds.round(3)}"
      result = active_decoder
    end
    puts "resident_path=1"
    result.not_nil!
  {% else %}
    raise "Apple Silicon Metal is unavailable"
  {% end %}
end

private def prepare_generation_step_timing : Bool
  step_timing = ENV["QWEN_IMAGE21_STEP_TIMING"]? == "1"
  if step_timing && ENV["QWEN_IMAGE21_PROFILE"]?.nil?
    # Preserve the single-command route's device timing without phase splits.
    ENV["QWEN_IMAGE21_PROFILE"] = "1"
  end
  step_timing
end

private def build_generation_observers(
  stack : ML::GGUF::QwenImage21MetalLayerStackBackend,
  step_latent_dir : String?,
  loaded_at : Time::Instant? = nil,
)
  step_timing = ENV["QWEN_IMAGE21_STEP_TIMING"]? == "1"
  step_hashes = ENV["QWEN_IMAGE21_STEP_HASHES"]? == "1"
  profile_mode = ENV["QWEN_IMAGE21_PROFILE"]?
  previous_cache_builds = 0
  previous_cache_hits = 0
  step_latent_hash_observer = if step_hashes
                                ->(index : Int32, timestep : Float32, sha256 : String) {
                                  puts "denoising_step_hash index=#{index} timestep=#{timestep} sha256=#{sha256}"
                                  nil
                                }
                              else
                                nil
                              end
  step_latent_snapshot_observer = if directory = step_latent_dir
                                    ->(index : Int32, timestep : Float32, latents : Array(Float32)) {
                                      write_step_latent_snapshot(directory, index, timestep, latents)
                                    }
                                  else
                                    nil
                                  end
  step_observer = if step_timing
                    ->(index : Int32, sigma : Float32, timestep : Float32, elapsed : Time::Span) {
                      if index == 0 && (start = loaded_at)
                        # The observer runs immediately after Euler, before diagnostics.
                        puts "timing denoise_prestep_ms=#{(Time.instant - start - elapsed).total_milliseconds.round(3)}"
                      end
                      cache_builds = stack.prefix_cache_builds
                      cache_hits = stack.prefix_cache_hits
                      cache_mode = if cache_hits > previous_cache_hits
                                     "hit"
                                   elsif cache_builds > previous_cache_builds
                                     "build"
                                   else
                                     "none"
                                   end
                      previous_cache_builds = cache_builds
                      previous_cache_hits = cache_hits
                      stats = stack.last_stats
                      layer_fields = if stats
                                       " layer_stack_invocations=#{stack.invocations}" \
                                       " active_tokens=#{stats.active_tokens}" \
                                       " image_projection_rows=#{stats.image_projection_rows}" \
                                       " command_buffers=#{stats.command_buffers}" \
                                       " projection_dispatches=#{stats.projection_dispatches}" \
                                       " intermediate_readbacks=#{stats.intermediate_readbacks}" \
                                       " final_readbacks=#{stats.final_readbacks}" \
                                       " buffer_prepare_ms=#{stats.buffer_prepare_ms.try(&.round(3)) || "unavailable"}" \
                                       " readback_ms=#{stats.readback_ms.try(&.round(3)) || "unavailable"}"
                                     else
                                       " layer_stats=unavailable"
                                     end
                      gpu_ms = stats.try(&.gpu_command_ms)
                      gpu_field = if profile_mode == "phases"
                                    " gpu_phase_split_sum_ms=#{gpu_ms.try(&.round(3)) || "unavailable"}"
                                  else
                                    " gpu_command_ms=#{gpu_ms.try(&.round(3)) || "unavailable"}"
                                  end
                      puts "denoising_step index=#{index} sigma=#{sigma} timestep=#{timestep}" \
                           " elapsed_ms=#{elapsed.total_milliseconds.round(3)}" \
                           " cache=#{cache_mode} cache_builds=#{cache_builds} cache_hits=#{cache_hits}" \
                           "#{layer_fields}#{gpu_field}"
                      nil
                    }
                  else
                    nil
                  end

  {
    step_timing: step_timing,
    step:        step_observer,
    hash:        step_latent_hash_observer,
    snapshot:    step_latent_snapshot_observer,
  }
end

private def run_direct_generation(
  gguf_path : String,
  model_dir : String,
  conditioning : ML::GGUF::QwenImage21ConditioningBundle,
  output_dir : String,
  image_path : String,
  steps : Int32,
  solver : ML::GGUF::QwenImage21FlowMatchSolver,
  timestep_precision : ML::GGUF::QwenImage21ModelTimestepPrecision,
  latent_state_precision : ML::GGUF::QwenImage21LatentStatePrecision,
  step_latent_dir : String?,
  decoder : ML::QwenImage21::Metal::VaeDecode::Decoder?,
) : {ML::QwenImage21::Metal::VaeDecode::Decoder, ML::QwenImage21::GenerationWorkerProtocol::Reply}
  cache_hit = !decoder.nil?
  unless !ENV["COGNI_IMAGE_DENOISE_STOP_AFTER"]? && !ENV["COGNI_IMAGE_DENOISE_RESUME_FROM"]?
    raise ArgumentError.new("resident Metal latents require uninterrupted denoising without checkpoints")
  end
  unless solver == ML::GGUF::QwenImage21FlowMatchSolver::Euler &&
         latent_state_precision == ML::GGUF::QwenImage21LatentStatePrecision::Float32 &&
         conditioning.reference_latents.empty? && ENV["QWEN_IMAGE21_PROFILE"]? != "phases"
    raise ArgumentError.new("resident Metal latents require float32 Euler generation without reference latents or phase profiling")
  end

  lease = ML::Metal::ProcessLease.acquire
  begin
    prepare_generation_step_timing
    load_started = Time.instant
    prestep = ENV["QWEN_IMAGE21_PRESTEP_FAST"]?
    windowed = ML::GGUF::Qwen35Metal.available? && ML::GGUF::QwenImage21MetalPrestepPolicy.windowed?(
      ML::Metal::Device.instance.name, conditioning.img_shapes, conditioning.encoder_img_mask, prestep,
    )
    model = ML::GGUF::QwenImage21Weights.from_gguf(gguf_path, windowed: windowed)
    config = model.transformer_config
    begin
      ML::QwenImage21::ContextCapacity.check_denoiser!(
        conditioning.encoder_hidden_states_mask.size,
        conditioning.encoder_img_mask.count(true),
        conditioning.latent_width * conditioning.latent_height,
        config.hidden_dim, config.block.intermediate_dim, model.layers.size, File.size(gguf_path),
      )
    rescue error : ML::QwenImage21::ContextCapacity::Error
      raise ArgumentError.new("#{ML::QwenImage21::ContextCapacity::ERROR_PREFIX}#{error.message}")
    end
    stack = ML::GGUF::QwenImage21MetalLayerStackBackend.new
    loaded_at = Time.instant
    puts "denoising prompt=#{conditioning.prompt.inspect} image=#{conditioning.image_width}x#{conditioning.image_height} seed=#{conditioning.seed} steps=#{steps} solver=#{solver.label} model_timestep_precision=#{timestep_precision.label} latent_state_precision=#{latent_state_precision.label}"

    observers = build_generation_observers(stack, step_latent_dir, loaded_at)
    preload = if steps > 1 && ML::QwenImage21::Metal::VaeDecode::DecoderPreload.enabled?(
                   cache_hit, ML::Metal::Device.instance.name, conditioning.latent_height, conditioning.latent_width,
                 )
                ML::QwenImage21::Metal::VaeDecode::DecoderPreload.new(model_dir)
              end
    start_preload = preload.try do |task|
      -> {
        puts "vae_overlap_start step=#{steps}" if observers[:step]
        task.start
      }
    end
    rebind = if windowed && prestep == "hybrid"
               -> {
                 started = Time.instant
                 model.bind_whole_mmap!
                 if observers[:step]
                   puts "timing denoise_rebind_ms=#{(Time.instant - started).total_milliseconds.round(3)}"
                   puts "denoise_binding windows_to_whole=true"
                 end
                 nil
               }
             end

    begin
      gpu_result = nil.as(ML::GGUF::QwenImage21MetalDenoisingResult?)
      ML::Metal::AutoreleasePool.with_pool do
        gpu_result = ML::GGUF::QwenImage21LatentDenoiser.run_metal_resident(
          conditioning.initial_target_latents,
          conditioning.reference_latents,
          conditioning.encoder_hidden_states,
          conditioning.img_shapes,
          conditioning.encoder_img_mask,
          model.transformer_weights,
          config,
          steps,
          encoder_hidden_states_mask: conditioning.encoder_hidden_states_mask,
          backend: ML::GGUF::QwenImage21MetalProjectionBackend.new(strict: true),
          layer_stack_backend: stack,
          step_observer: observers[:step],
          step_latent_hash_observer: observers[:hash],
          step_latent_snapshot_observer: observers[:snapshot],
          timestep_precision: timestep_precision,
          before_first_cache_hit: rebind,
          before_last_target_submit: start_preload,
        )
      end
      result = gpu_result.not_nil!
      denoised_at = Time.instant
      begin
        raise "wrong number of transformer evaluations" unless result.transformer_evaluations == steps
        raise "resident denoise read back a transformer output" unless result.final_readbacks == 0
        stack.close
        model.close
        GC.collect
        released_at = Time.instant
        puts "timing model_load_ms=#{(loaded_at - load_started).total_milliseconds.round(3)} " \
             "denoise_ms=#{(denoised_at - loaded_at).total_milliseconds.round(3)} " \
             "dit_release_ms=#{(released_at - denoised_at).total_milliseconds.round(3)}"

        reclaim = ML::QwenImage21::Metal::VaeDecode.reclaim_cached_scratch?(
          cache_hit, ML::Metal::Device.instance.name, conditioning.latent_height, conditioning.latent_width,
        )
        decoder = decode_resident_rgba(model_dir, image_path, result.buffer,
          conditioning.latent_height, conditioning.latent_width, decoder, preload, denoised_at,
          reclaim_cached_scratch: reclaim)
        if ENV["COGNI_IMAGE_DUMP_GPU_LATENTS"]? == "1"
          dump_started = Time.instant
          write_latent_bundle(output_dir, conditioning, result.read_latents, steps,
            solver, timestep_precision, latent_state_precision, gguf_path)
          puts "timing latent_dump_ms=#{(Time.instant - dump_started).total_milliseconds.round(3)}"
        end
      ensure
        result.release
      end

      GC.collect
      metal_bytes = ML::Metal::Device.instance.current_allocated_size
      buffer_peak_bytes = ML::MetalBuffer.stats[:peak_bytes]
      raise "negative Metal allocation telemetry" if metal_bytes < 0 || buffer_peak_bytes < 0
      retained_decoder = decoder.not_nil!
      reply = ML::QwenImage21::GenerationWorkerProtocol::Reply.new(
        cache_hit, metal_bytes.to_u64, buffer_peak_bytes.to_u64,
      )
      {retained_decoder, reply}
    ensure
      preload.try(&.close)
      stack.close
      model.close
    end
  ensure
    lease.close
  end
end

private def canonical_generation_path(path : String) : String
  expanded = File.expand_path(path)
  cursor = expanded
  suffix = [] of String
  until File.exists?(cursor) || File.symlink?(cursor)
    parent = File.dirname(cursor)
    break if parent == cursor
    suffix << File.basename(cursor)
    cursor = parent
  end

  resolved = if File.exists?(cursor) || File.symlink?(cursor)
               File.realpath(cursor)
             else
               cursor
             end
  suffix.reverse_each { |component| resolved = File.join(resolved, component) }
  resolved
end

private def validate_generation_batch2_output_paths!(
  requests : Array(ML::QwenImage21::GenerationWorkerProtocol::Request),
  dump_latents : Bool,
) : Nil
  unless requests.size == 2
    raise ArgumentError.new("generation worker batch must contain exactly two jobs")
  end

  requests.each_with_index do |request, index|
    if request.conditioning_path.strip.empty? || request.output_dir.strip.empty? || request.image_path.strip.empty?
      raise ArgumentError.new("batch job #{index == 0 ? "A" : "B"} paths must not be empty")
    end
  end

  output_dirs = requests.map { |request| canonical_generation_path(request.output_dir) }
  unless output_dirs.uniq.size == 2
    raise ArgumentError.new("batch jobs A and B must use distinct output directories")
  end

  outputs = [] of String
  inputs = [] of String
  requests.each do |request|
    outputs << canonical_generation_path(request.image_path)
    conditioning_path = canonical_generation_path(request.conditioning_path)
    inputs << conditioning_path
    inputs << canonical_generation_path(
      File.join(File.dirname(request.conditioning_path), ML::GGUF::QwenImage21ConditioningBundle::PAYLOAD_FILE),
    )
    if dump_latents
      outputs << canonical_generation_path(File.join(request.output_dir, "qwen_image21_latents.bin"))
      outputs << canonical_generation_path(File.join(request.output_dir, "qwen_image21_latents.json"))
    end
  end

  unless outputs.uniq.size == outputs.size
    raise ArgumentError.new("batch jobs A and B have colliding output paths")
  end
  if outputs.any? { |path| output_dirs.includes?(path) }
    raise ArgumentError.new("batch output path collides with an output directory")
  end
  if outputs.any? { |path| inputs.includes?(path) }
    raise ArgumentError.new("batch output path collides with a conditioning input")
  end
end

private def validate_generation_batch2_inputs!(
  requests : Array(ML::QwenImage21::GenerationWorkerProtocol::Request),
  conditioning_a : ML::GGUF::QwenImage21ConditioningBundle,
  conditioning_b : ML::GGUF::QwenImage21ConditioningBundle,
  solver : ML::GGUF::QwenImage21FlowMatchSolver,
  latent_state_precision : ML::GGUF::QwenImage21LatentStatePrecision,
) : Nil
  request_a = requests[0]
  request_b = requests[1]
  unless request_a.steps.in?(2..100) && request_b.steps.in?(2..100)
    raise ArgumentError.new("batch jobs A and B steps must be in 2..100")
  end
  unless request_a.steps == request_b.steps
    raise ArgumentError.new("batch jobs A and B must use the same denoising schedule")
  end
  unless conditioning_a.image_width == conditioning_b.image_width &&
         conditioning_a.image_height == conditioning_b.image_height &&
         conditioning_a.latent_width == conditioning_b.latent_width &&
         conditioning_a.latent_height == conditioning_b.latent_height &&
         conditioning_a.img_shapes == conditioning_b.img_shapes
    raise ArgumentError.new("batch jobs A and B must use the same image geometry")
  end
  unless conditioning_a.model_revision == conditioning_b.model_revision
    raise ArgumentError.new("batch jobs A and B must use the same conditioning model revision")
  end
  unless conditioning_a.reference_latents.empty? && conditioning_b.reference_latents.empty?
    raise ArgumentError.new("resident generation batches currently require text-to-image conditioning")
  end
  unless solver == ML::GGUF::QwenImage21FlowMatchSolver::Euler &&
         latent_state_precision == ML::GGUF::QwenImage21LatentStatePrecision::Float32
    raise ArgumentError.new("resident generation batches require float32 Euler generation")
  end
  if ENV["COGNI_IMAGE_DENOISE_STOP_AFTER"]? || ENV["COGNI_IMAGE_DENOISE_RESUME_FROM"]?
    raise ArgumentError.new("resident generation batches do not support denoising checkpoints")
  end
  if ENV["QWEN_IMAGE21_STEP_LATENT_DIR"]? || ENV["QWEN_IMAGE21_STEP_HASHES"]? == "1"
    raise ArgumentError.new("resident generation batches do not support step snapshots or hashes")
  end
  if ENV["QWEN_IMAGE21_PROFILE"]? == "phases"
    raise ArgumentError.new("resident generation batches do not support phase profiling")
  end
end

private def run_direct_generation_batch2(
  gguf_path : String,
  model_dir : String,
  requests : Array(ML::QwenImage21::GenerationWorkerProtocol::Request),
  conditioning_a : ML::GGUF::QwenImage21ConditioningBundle,
  conditioning_b : ML::GGUF::QwenImage21ConditioningBundle,
  timestep_precision : ML::GGUF::QwenImage21ModelTimestepPrecision,
  decoder : ML::QwenImage21::Metal::VaeDecode::Decoder?,
) : {ML::QwenImage21::Metal::VaeDecode::Decoder, ML::QwenImage21::GenerationWorkerProtocol::BatchReply}
  request_a = requests[0]
  request_b = requests[1]
  steps = request_a.steps
  step_observer = if ENV["QWEN_IMAGE21_STEP_TIMING"]? == "1"
                    ->(index : Int32, sigma : Float32, timestep : Float32, elapsed : Time::Span) {
                      puts "denoising_step index=#{index} sigma=#{sigma} timestep=#{timestep} " \
                           "elapsed_ms=#{elapsed.total_milliseconds.round(3)} batch_pair=true"
                      nil
                    }
                  else
                    nil
                  end

  lease = ML::Metal::ProcessLease.acquire
  model = nil.as(ML::GGUF::QwenImage21Weights?)
  batch_results = nil.as(Tuple(ML::GGUF::QwenImage21MetalDenoisingResult,
                               ML::GGUF::QwenImage21MetalDenoisingResult)?)
  begin
    load_started = Time.instant
    active_model = ML::GGUF::QwenImage21Weights.from_gguf(gguf_path)
    model = active_model
    config = active_model.transformer_config
    begin
      ML::QwenImage21::ContextCapacity.check_denoiser_batch2!(
        {conditioning_a.encoder_hidden_states_mask.size, conditioning_b.encoder_hidden_states_mask.size},
        conditioning_a.latent_width * conditioning_a.latent_height,
        config.hidden_dim, config.block.intermediate_dim, active_model.layers.size, File.size(gguf_path),
      )
    rescue error : ML::QwenImage21::ContextCapacity::Error
      raise ArgumentError.new("#{ML::QwenImage21::ContextCapacity::ERROR_PREFIX}#{error.message}")
    end
    loaded_at = Time.instant

    ML::Metal::AutoreleasePool.with_pool do
      batch_results = ML::GGUF::QwenImage21LatentDenoiser.run_metal_resident_batch2(
        {conditioning_a, conditioning_b}, active_model.transformer_weights, config, steps,
        step_observer: step_observer, timestep_precision: timestep_precision,
      )
    end
    denoised_at = Time.instant
    results = batch_results.not_nil!
    unless results[0].transformer_evaluations == steps && results[1].transformer_evaluations == steps
      raise "paired denoiser returned unexpected per-job transformer counts"
    end
    unless results[0].final_readbacks == 0 && results[1].final_readbacks == 0
      raise "paired denoiser read back a final transformer output"
    end

    active_model.close
    model = nil
    GC.collect
    released_at = Time.instant
    puts "generation_worker_batch_denoise prefix_builds=2 paired_steps=#{steps - 1} " \
         "job_a_transformer_evaluations=#{results[0].transformer_evaluations} " \
         "job_b_transformer_evaluations=#{results[1].transformer_evaluations} " \
         "job_a_final_readbacks=#{results[0].final_readbacks} job_b_final_readbacks=#{results[1].final_readbacks}"
    puts "timing model_load_ms=#{(loaded_at - load_started).total_milliseconds.round(3)} " \
         "denoise_ms=#{(denoised_at - loaded_at).total_milliseconds.round(3)} " \
         "dit_release_ms=#{(released_at - denoised_at).total_milliseconds.round(3)}"

    dump_latents = ENV["COGNI_IMAGE_DUMP_GPU_LATENTS"]? == "1"
    conditions = [conditioning_a, conditioning_b]
    result_list = [results[0], results[1]]
    replies = [] of ML::QwenImage21::GenerationWorkerProtocol::Reply
    requests.zip(conditions).zip(result_list).each do |((job_request, conditioning), result)|
      cache_hit = !decoder.nil?
      decoder = decode_resident_rgba(
        model_dir, job_request.image_path, result.buffer,
        conditioning.latent_height, conditioning.latent_width, decoder,
      )
      if dump_latents
        dump_started = Time.instant
        write_latent_bundle(job_request.output_dir, conditioning, result.read_latents, steps,
          ML::GGUF::QwenImage21FlowMatchSolver::Euler, timestep_precision,
          ML::GGUF::QwenImage21LatentStatePrecision::Float32, gguf_path)
        puts "timing latent_dump_ms=#{(Time.instant - dump_started).total_milliseconds.round(3)}"
      end
      result.release
      GC.collect
      metal_bytes = ML::Metal::Device.instance.current_allocated_size
      buffer_peak_bytes = ML::MetalBuffer.stats[:peak_bytes]
      raise "negative Metal allocation telemetry" if metal_bytes < 0 || buffer_peak_bytes < 0
      unless File.file?(job_request.image_path) && File.size(job_request.image_path) > 0
        raise IO::Error.new("Qwen generation worker batch job image is missing")
      end
      replies << ML::QwenImage21::GenerationWorkerProtocol::Reply.new(
        cache_hit, metal_bytes.to_u64, buffer_peak_bytes.to_u64,
      )
    end

    batch_reply = ML::QwenImage21::GenerationWorkerProtocol::BatchReply.new(replies)
    batch_reply.validate!
    {decoder.not_nil!, batch_reply}
  ensure
    if results = batch_results
      results[0].release
      results[1].release
    end
    model.try(&.close)
    lease.close
  end
end

private def parse_generation_settings
  solver = begin
    ML::GGUF::QwenImage21FlowMatchSolver.parse(ENV["QWEN_IMAGE21_SOLVER"]? || "euler")
  rescue error : ArgumentError
    raise ArgumentError.new("invalid QWEN_IMAGE21_SOLVER: #{error.message}")
  end
  timestep_precision = begin
    ML::GGUF::QwenImage21ModelTimestepPrecision.parse(
      ENV["QWEN_IMAGE21_TIMESTEP_PRECISION"]? || "float32"
    )
  rescue error : ArgumentError
    raise ArgumentError.new("invalid QWEN_IMAGE21_TIMESTEP_PRECISION: #{error.message}")
  end
  latent_state_precision = begin
    ML::GGUF::QwenImage21LatentStatePrecision.parse(
      ENV["QWEN_IMAGE21_LATENT_STATE_PRECISION"]? || "float32"
    )
  rescue error : ArgumentError
    raise ArgumentError.new("invalid QWEN_IMAGE21_LATENT_STATE_PRECISION: #{error.message}")
  end
  {solver: solver, timestep_precision: timestep_precision, latent_state_precision: latent_state_precision}
end

private def run_generation_worker(gguf_path : String, model_dir : String) : Nil
  raise ArgumentError.new("GGUF file not found: #{gguf_path}") unless File.file?(gguf_path)
  raise "Metal backend unavailable" unless ML::GGUF::QwenImage21MetalProjectionBackend.available?

  STDOUT.sync = true
  decoder = nil.as(ML::QwenImage21::Metal::VaeDecode::Decoder?)
  while line = STDIN.gets
    request = ML::QwenImage21::GenerationWorkerProtocol.parse_request(line)
    case request
    when ML::QwenImage21::GenerationWorkerProtocol::Request
      raise ArgumentError.new("steps must be in 2..100") unless request.steps.in?(2..100)

      conditioning = ML::GGUF::QwenImage21ConditioningBundle.load(request.conditioning_path)
      settings = parse_generation_settings

      step_latent_dir = resolve_new_step_latent_directory(
        ENV["QWEN_IMAGE21_STEP_LATENT_DIR"]?, request.output_dir,
      )
      create_step_latent_directory(step_latent_dir)
      if directory = step_latent_dir
        puts "step_latent_snapshot_format directory=#{directory} layout=tokens_hwc " \
             "channels=64 latent_height=#{conditioning.latent_height} " \
             "latent_width=#{conditioning.latent_width} dtype=float32-le " \
             "scaling=diffusers_normalized"
      end
      decoder, reply = run_direct_generation(
        gguf_path, model_dir, conditioning, request.output_dir, request.image_path,
        request.steps, settings[:solver], settings[:timestep_precision], settings[:latent_state_precision],
        step_latent_dir, decoder,
      )
      ML::GGUF::QwenImage21MetalAttentionRouteDiagnostics.write_summary(STDERR, reset: true)
      puts "#{ML::QwenImage21::GenerationWorkerProtocol::REPLY_PREFIX}#{reply.to_json}"
    when ML::QwenImage21::GenerationWorkerProtocol::BatchRequest
      requests = request.batch
      dump_latents = ENV["COGNI_IMAGE_DUMP_GPU_LATENTS"]? == "1"
      validate_generation_batch2_output_paths!(requests, dump_latents)
      conditioning_a = begin
        ML::GGUF::QwenImage21ConditioningBundle.load(requests[0].conditioning_path)
      rescue error
        raise ArgumentError.new("batch job A conditioning is invalid: #{error.message}")
      end
      conditioning_b = begin
        ML::GGUF::QwenImage21ConditioningBundle.load(requests[1].conditioning_path)
      rescue error
        raise ArgumentError.new("batch job B conditioning is invalid: #{error.message}")
      end
      settings = parse_generation_settings
      validate_generation_batch2_inputs!(
        requests, conditioning_a, conditioning_b, settings[:solver], settings[:latent_state_precision],
      )

      decoder, reply = run_direct_generation_batch2(
        gguf_path, model_dir, requests, conditioning_a, conditioning_b,
        settings[:timestep_precision], decoder,
      )
      ML::GGUF::QwenImage21MetalAttentionRouteDiagnostics.write_summary(STDERR, reset: true)
      puts "#{ML::QwenImage21::GenerationWorkerProtocol::BATCH_REPLY_PREFIX}#{reply.to_json}"
    end
  end
end

if ARGV.size == 3 && ARGV[0] == "--worker"
  begin
    ML::Metal::AutoreleasePool.on_isolated_thread("qwen-image21-generation") do
      run_generation_worker(ARGV[1], ARGV[2])
    end
    exit 0
  rescue ex
    STDERR.puts "qwen_image21_generate_latents: worker request failed: #{ex.message}"
    exit 2
  end
end

usage = "usage: qwen_image21_generate_latents MODEL.gguf CONDITIONING.json OUTPUT_DIR [STEPS=40] [--gpu-resident-to-vae MODEL_DIR OUTPUT.png]"
gpu_vae_dir, gpu_png_path = if ARGV.size > 4
                              abort usage unless ARGV.size == 7 && ARGV[4] == "--gpu-resident-to-vae"
                              {ARGV[5], ARGV[6]}
                            else
                              {nil, nil}
                            end
gguf_path = ARGV[0]? || abort usage
conditioning_path = ARGV[1]? || abort "missing CONDITIONING.json"
output_dir = ARGV[2]? || abort "missing OUTPUT_DIR"
steps = ARGV[3]?.try(&.to_i) || 40
abort "steps must be in 2..100" unless steps >= 2 && steps <= 100
stop_after_text = ENV["COGNI_IMAGE_DENOISE_STOP_AFTER"]?
resume_directory = ENV["COGNI_IMAGE_DENOISE_RESUME_FROM"]?
abort "COGNI_IMAGE_DENOISE_STOP_AFTER must not be empty" if stop_after_text == ""
abort "COGNI_IMAGE_DENOISE_RESUME_FROM must not be empty" if resume_directory == ""
abort "choose either stop-after or resume mode" if stop_after_text && resume_directory
stop_after_step = if value = stop_after_text
                    abort "COGNI_IMAGE_DENOISE_STOP_AFTER must be an integer" unless value.matches?(/\A[0-9]+\z/)
                    count = value.to_i
                    abort "native preview checkpoints require step 6 of a 12-step run" unless count == 6 && steps == 12
                    count
                  else
                    nil
                  end
checkpoint_mode = !stop_after_step.nil? || !resume_directory.nil?
step_latent_dir = resolve_new_step_latent_directory(
  ENV["QWEN_IMAGE21_STEP_LATENT_DIR"]?, output_dir,
)
solver = begin
  ML::GGUF::QwenImage21FlowMatchSolver.parse(ENV["QWEN_IMAGE21_SOLVER"]? || "euler")
rescue error : ArgumentError
  abort "invalid QWEN_IMAGE21_SOLVER: #{error.message}"
end
if checkpoint_mode
  abort "native checkpoint mode requires the Euler solver" unless solver == ML::GGUF::QwenImage21FlowMatchSolver::Euler
  abort "native checkpoint mode requires a 12-step schedule" unless steps == 12
end
timestep_precision = begin
  ML::GGUF::QwenImage21ModelTimestepPrecision.parse(
    ENV["QWEN_IMAGE21_TIMESTEP_PRECISION"]? || "float32"
  )
rescue error : ArgumentError
  abort "invalid QWEN_IMAGE21_TIMESTEP_PRECISION: #{error.message}"
end
latent_state_precision = begin
  ML::GGUF::QwenImage21LatentStatePrecision.parse(
    ENV["QWEN_IMAGE21_LATENT_STATE_PRECISION"]? || "float32"
  )
rescue error : ArgumentError
  abort "invalid QWEN_IMAGE21_LATENT_STATE_PRECISION: #{error.message}"
end
abort "GGUF file not found: #{gguf_path}" unless File.file?(gguf_path)
abort "Metal backend unavailable" unless ML::GGUF::QwenImage21MetalProjectionBackend.available?

conditioning = ML::GGUF::QwenImage21ConditioningBundle.load(conditioning_path)
if gpu_vae_dir
  unless !checkpoint_mode && solver == ML::GGUF::QwenImage21FlowMatchSolver::Euler &&
         latent_state_precision == ML::GGUF::QwenImage21LatentStatePrecision::Float32 &&
         conditioning.reference_latents.empty? && ENV["QWEN_IMAGE21_PROFILE"]? != "phases"
    abort "resident Metal latents require an uninterrupted float32 Euler generation without reference latents or phase profiling"
  end
end
schedule = ML::GGUF::QwenImage21FlowMatch.schedule(
  steps, conditioning.latent_height * conditioning.latent_width,
)
initial_latents = conditioning.initial_target_latents
start_step_index = 0
stop_step_index = stop_after_step || steps
resumed_from_step_index : Int32? = nil
if checkpoint_mode
  write_unused_output_checkpoint_guard(output_dir)
  if resume_path = resume_directory
    begin
      initial_latents, start_step_index = load_checkpoint(
        resume_path, conditioning, steps, schedule, solver,
        timestep_precision, latent_state_precision, gguf_path,
      )
    rescue error : Exception
      abort "invalid native denoising checkpoint: #{error.message}"
    end
    resumed_from_step_index = start_step_index
    puts "denoise_resume_completed_steps=#{start_step_index}"
  end
end
create_step_latent_directory(step_latent_dir)
if directory = step_latent_dir
  puts "step_latent_snapshot_format directory=#{directory} layout=tokens_hwc " \
       "channels=64 latent_height=#{conditioning.latent_height} " \
       "latent_width=#{conditioning.latent_width} dtype=float32-le " \
       "scaling=diffusers_normalized"
end
timing = ENV["QWEN_IMAGE21_TIMING"]? == "1"
prepare_generation_step_timing
if vae_dir = gpu_vae_dir
  run_direct_generation(
    gguf_path, vae_dir, conditioning, output_dir, gpu_png_path.not_nil!, steps,
    solver, timestep_precision, latent_state_precision, step_latent_dir, nil,
  )
  ML::GGUF::QwenImage21MetalAttentionRouteDiagnostics.write_summary
else
  begin
    load_started = Time.instant
    model = ML::GGUF::QwenImage21Weights.from_gguf(gguf_path)
    config = model.transformer_config
    begin
      ML::QwenImage21::ContextCapacity.check_denoiser!(
        conditioning.encoder_hidden_states_mask.size,
        conditioning.encoder_img_mask.count(true),
        conditioning.latent_width * conditioning.latent_height,
        config.hidden_dim, config.block.intermediate_dim, model.layers.size, File.size(gguf_path),
      )
    rescue error : ML::QwenImage21::ContextCapacity::Error
      abort "#{ML::QwenImage21::ContextCapacity::ERROR_PREFIX}#{error.message}"
    end
    stack = ML::GGUF::QwenImage21MetalLayerStackBackend.new
    loaded_at = Time.instant
    puts "denoising prompt=#{conditioning.prompt.inspect} image=#{conditioning.image_width}x#{conditioning.image_height} seed=#{conditioning.seed} steps=#{steps} solver=#{solver.label} model_timestep_precision=#{timestep_precision.label} latent_state_precision=#{latent_state_precision.label}"
    observers = build_generation_observers(stack, step_latent_dir)
    result = ML::GGUF::QwenImage21LatentDenoiser.run(
      initial_latents,
      conditioning.reference_latents,
      conditioning.encoder_hidden_states,
      conditioning.img_shapes,
      conditioning.encoder_img_mask,
      model.transformer_weights,
      config,
      steps,
      encoder_hidden_states_mask: conditioning.encoder_hidden_states_mask,
      backend: ML::GGUF::QwenImage21MetalProjectionBackend.new(strict: true),
      layer_stack_backend: stack,
      step_observer: observers[:step],
      step_latent_hash_observer: observers[:hash],
      step_latent_snapshot_observer: observers[:snapshot],
      solver: solver,
      timestep_precision: timestep_precision,
      latent_state_precision: latent_state_precision,
      start_step_index: start_step_index,
      stop_after_step: stop_step_index,
      prime_prefix_cache_on_resume: resumed_from_step_index != nil,
    )
    denoised_at = Time.instant
    expected_evaluations = stop_step_index - start_step_index
    raise "wrong number of transformer evaluations" unless result.transformer_evaluations == expected_evaluations
    raise "denoiser stopped at an unexpected scheduler index" unless result.next_step_index == stop_step_index
    if prime_ms = result.resume_cache_prime_ms
      puts "denoise_resume_prefix_cache_prime index=#{start_step_index} " \
           "timestep=#{result.schedule.model_timestep(start_step_index, timestep_precision)} " \
           "model_evaluations=1 scheduler_updates=0 output=discarded " \
           "cache_builds=#{stack.prefix_cache_builds} cache_hits=#{stack.prefix_cache_hits}"
      puts "timing resume_cache_prime_ms=#{prime_ms.round(3)}"
    end
    if stop_after_step
      write_checkpoint(
        output_dir, conditioning, result.latents,
        result.next_step_index, steps, result.schedule, solver,
        timestep_precision, latent_state_precision, gguf_path,
      )
      velocity = result.last_model_output || raise "partial denoising result omitted its final velocity"
      sigma = result.schedule.sigmas[result.next_step_index]
      preview_latents = Array(Float32).new(result.latents.size) do |index|
        result.latents[index] - sigma * velocity[index]
      end
      write_latent_bundle(
        output_dir, conditioning, preview_latents, steps,
        solver, timestep_precision, latent_state_precision, gguf_path,
        preview_completed_steps: result.next_step_index,
      )
    else
      write_latent_bundle(
        output_dir, conditioning, result.latents, steps, solver,
        timestep_precision, latent_state_precision, gguf_path,
        resumed_from_step_index: resumed_from_step_index,
      )
    end
    if timing || observers[:step_timing]
      written_at = Time.instant
      puts "timing model_load_ms=#{(loaded_at - load_started).total_milliseconds.round(3)} " \
           "denoise_ms=#{(denoised_at - loaded_at).total_milliseconds.round(3)} " \
           "bundle_write_ms=#{(written_at - denoised_at).total_milliseconds.round(3)}"
    end
    ML::GGUF::QwenImage21MetalAttentionRouteDiagnostics.write_summary
  ensure
    stack.try(&.close)
    model.try(&.close)
  end
end
