require "../context_capacity"
require "../text_encoder"
require "json"
require "file_utils"
require "../../../core/png_decode"
require "./hair_matte"
require "./resident_vae"
require "./resident_conditioning"
require "./resident_generation"

module ML::QwenImage21::Studio
  record JobInput,
    token : Store::JobToken,
    prompt : String,
    seed : Int64,
    steps : Int32,
    width : Int32?,
    height : Int32?,
    source_path : String?,
    mask_path : String?,
    matte : HairMatteReferences?,
    window : String,
    preview_at_step : Int32? = nil,
    checkpoint_dir : String? = nil,
    reference_paths : Array(String)? = nil

  record JobOutput, path : String, width : Int32, height : Int32, checkpoint_dir : String?

  # Thin launcher for the existing staged native executables. The launcher
  # scripts resolve build paths from their own location, independent of cwd.
  class NativeBackend
    QWEN_MODEL                = "qwen-image21"
    IDEOGRAM_MODEL            = "ideogram46"
    EDIT_REFERENCE_SIZE       = 512
    MAX_EDIT_REFERENCES       =   2
    DEFAULT_IDEOGRAM_LAUNCHER = File.expand_path("../../../../../scripts/ideogram46_generate_native.sh", __DIR__)
    DEFAULT_QWEN_LAUNCHER     = File.expand_path("../../../../../scripts/qwen_image21_generate_native.sh", __DIR__)

    class UnavailableError < Exception
    end

    @model_dir : String
    @gguf : String
    @repo_root : String
    @qwen_bin_dir : String
    @enhancer_model : String?
    @enhancer_ple : String?
    @ideogram_bin_dir : String
    @ideogram_bf16 : String?
    @ideogram_packed : String?
    @ideogram_launcher : String
    @process_mutex : Mutex
    @process : Process?
    @resident_vae : ResidentVae?
    @resident_conditioning : ResidentConditioning?
    @resident_generation : ResidentGeneration?
    @timing : Bool
    @closed : Bool

    def initialize(@model_dir : String, @gguf : String)
      @repo_root = File.expand_path("../../../../../", __DIR__)
      @process_mutex = Mutex.new
      @process = nil.as(Process?)
      @closed = false
      @qwen_bin_dir = expand_repo_path(ENV["QWEN_IMAGE21_BIN_DIR"]? || File.join(@repo_root, "build"))
      @enhancer_model = ENV["COGNI_IMAGE_STUDIO_QWEN4_MODEL"]?.try(&.presence).try { |path| expand_repo_path(path) }
      @enhancer_ple = ENV["COGNI_IMAGE_STUDIO_QWEN4_PLE"]?.try(&.presence).try { |path| expand_repo_path(path) }
      @resident_generation = ResidentGeneration.new(
        File.join(@qwen_bin_dir, "qwen_image21_generate_latents"), @gguf, @model_dir, @repo_root)
      unless ENV["QWEN_IMAGE21_STUDIO_RESIDENT_VAE"]? == "0"
        @resident_vae = ResidentVae.new(qwen_decoder, @model_dir, @repo_root)
      end
      if ENV["COGNI_IMAGE_STUDIO_RESIDENT_CONDITIONING"]? == "1"
        @resident_conditioning = ResidentConditioning.new(@repo_root)
      end
      @timing = ENV["QWEN_IMAGE21_STUDIO_TIMING"]? == "1"
      @ideogram_bin_dir = expand_repo_path(ENV["IDEOGRAM46_BIN_DIR"]? || File.join(@repo_root, "build"))
      @ideogram_bf16 = ENV["IDEOGRAM46_BF16_MODEL_DIR"]?.try { |path| expand_repo_path(path) }
      @ideogram_packed = ENV["IDEOGRAM46_PACKED_MODEL_DIR"]?.try { |path| expand_repo_path(path) }
      @ideogram_launcher = expand_repo_path(ENV["IDEOGRAM46_NATIVE_LAUNCHER"]? || DEFAULT_IDEOGRAM_LAUNCHER)
    end

    def status : JSON::Any
      qwen_generate = qwen_generation_ready?
      qwen_edit = qwen_edit_ready?
      ideogram_available = ideogram_ready?
      ideogram_edit = ideogram_available && ENV["IDEOGRAM46_ENABLE_EDIT"]? == "1"
      JSON.parse({
        "status"          => "ok",
        "default_model"   => QWEN_MODEL,
        "prompt_enhancer" => {available: enhancer_available?},
        "models"          => [
          {
            "id"                  => QWEN_MODEL,
            "label"               => "Qwen Image 2.1",
            "available"           => qwen_generate || qwen_edit,
            "can_generate"        => qwen_generate,
            "can_preview"         => qwen_generate && qwen_euler?,
            "can_preview_context" => qwen_context_preview_ready?,
            "can_edit"            => qwen_edit,
            "edit_reference_size" => qwen_edit ? EDIT_REFERENCE_SIZE : nil,
            "max_edit_references" => qwen_edit ? MAX_EDIT_REFERENCES : nil,
            "steps_min"           => 2,
            "steps_max"           => 100,
            "dimension_multiple"  => 32,
            "max_dimension"       => 4096,
            "window_modes"        => ["auto", "full", "custom"],
            "unavailable_reason"  => qwen_generate ? nil : "Qwen native model files or build executables are unavailable.",
          },
          {
            "id"                  => IDEOGRAM_MODEL,
            "label"               => "Ideogram 4.6",
            "available"           => ideogram_available,
            "can_generate"        => ideogram_available,
            "can_preview"         => ideogram_available,
            "can_edit"            => ideogram_edit,
            "edit_reference_size" => ideogram_edit ? EDIT_REFERENCE_SIZE : nil,
            "max_edit_references" => ideogram_edit ? MAX_EDIT_REFERENCES : nil,
            "generation_sizes"    => [512, 1024],
            "fixed_steps"         => 12,
            "window_modes"        => ideogram_edit ? ["auto", "full", "custom"] : [] of String,
            "edit_window_width"   => 512,
            "edit_window_height"  => 512,
            "unavailable_reason"  => ideogram_available ? nil : "Ideogram native checkpoints or build executables are unavailable.",
          },
        ],
      }.to_json)
    end

    def available?(model : String) : Bool
      case model
      when QWEN_MODEL     then qwen_generation_ready? || qwen_edit_ready?
      when IDEOGRAM_MODEL then ideogram_ready?
      else                     false
      end
    end

    def can_edit?(model : String) : Bool
      case model
      when QWEN_MODEL
        qwen_edit_ready?
      when IDEOGRAM_MODEL
        ideogram_ready? && ENV["IDEOGRAM46_ENABLE_EDIT"]? == "1"
      else
        false
      end
    end

    def ensure_available!(model : String, operation : String) : Nil
      capability = operation == "edit" ? can_edit?(model) : available?(model)
      unless capability
        message = operation == "edit" ? "#{model} masked editing is unavailable" : "#{model} native generation is unavailable"
        raise UnavailableError.new(message)
      end
    end

    def ensure_edit_geometry!(model : String, width : Int32, height : Int32) : Nil
      case model
      when QWEN_MODEL
        unless width % 32 == 0 && height % 32 == 0 && width.to_i64 * height >= 65_536
          raise ArgumentError.new("Qwen edit context windows must have sides divisible by 32 and at least 256×256 pixels")
        end
      when IDEOGRAM_MODEL
        unless width == 512 && height == 512
          raise ArgumentError.new("Ideogram masked editing currently requires a 512×512 context window")
        end
      else
        raise ArgumentError.new("unknown image model")
      end
    end

    def ensure_generation_geometry!(model : String, width : Int32, height : Int32) : Nil
      case model
      when QWEN_MODEL
        unless width.in?(256..4096) && height.in?(256..4096) && width % 32 == 0 && height % 32 == 0
          raise ArgumentError.new("Qwen output dimensions must be multiples of 32 between 256 and 4096")
        end
      when IDEOGRAM_MODEL
        unless width == height && width.in?({512, 1024})
          raise ArgumentError.new("Ideogram generation requires 512×512 or 1024×1024 output")
        end
      else
        raise ArgumentError.new("unknown image model")
      end
    end

    def validate_generation!(model : String, width : Int32, height : Int32, steps : Int32,
                             *, preview_at_step : Int32? = nil) : Nil
      ensure_available!(model, "generate")
      ensure_generation_geometry!(model, width, height)
      case model
      when QWEN_MODEL
        raise ArgumentError.new("Qwen generation steps must be in 2..100") unless steps.in?(2..100)
        if preview_at_step && !qwen_euler?
          raise ArgumentError.new("Qwen denoise preview requires the Euler solver")
        end
      when IDEOGRAM_MODEL
        unless steps == 12
          raise ArgumentError.new("Ideogram generation requires its fixed 12-step schedule")
        end
        if preview_at_step && width != 512
          raise ArgumentError.new("Ideogram denoise preview currently requires 512×512 output")
        end
      else
        raise ArgumentError.new("unknown image model")
      end
    end

    def load_context_preview_tokenizer : ML::GGUF::Qwen35Tokenizer
      raise UnavailableError.new("Qwen-Image 2.1 context preview tokenizer is unavailable") unless qwen_context_preview_ready?
      ML::QwenImage21::TextEncoder.load_tokenizer_for_prompt(@model_dir)
    rescue ex : ArgumentError | IO::Error
      raise UnavailableError.new("Qwen-Image 2.1 context preview tokenizer could not be read")
    end

    def run(input : JobInput, output_dir : String, &progress : String, Int32? -> Nil) : JobOutput
      token = input.token
      ensure_available!(token.model, token.operation)
      @resident_conditioning.try(&.switch_to(token.model))
      FileUtils.mkdir_p(File.dirname(output_dir))
      args = case token.model
             when QWEN_MODEL     then qwen_args(input, output_dir)
             when IDEOGRAM_MODEL then ideogram_args(input, output_dir)
             else                     raise ArgumentError.new("unknown image model")
             end
      launcher = token.model == QWEN_MODEL ? DEFAULT_QWEN_LAUNCHER : @ideogram_launcher
      raise ArgumentError.new("native image launcher is unavailable") unless File::Info.executable?(launcher)

      resident = nil.as(ResidentVae?)
      resident_generation_route = token.model == QWEN_MODEL && qwen_resident_generation?(input)
      if token.model == QWEN_MODEL
        @resident_generation.try(&.unload) unless resident_generation_route
        if qwen_gpu_resident_latents?(input)
          # The generation worker owns its VAE on this route; the legacy
          # direct driver also decodes in-process and must not overlap a VAE worker.
          @resident_vae.try(&.unload)
        else
          resident = @resident_vae
        end
      else
        @resident_generation.try(&.unload)
      end
      log_path = File.join(File.dirname(output_dir), "#{token.job_id}.log")
      progress_stage = nil.as(String?)
      progress_step = nil.as(Int32?)
      on_progress = ->(stage : String, step : Int32?) do
        progress_stage = stage
        progress_step = step if step
        progress.call(stage, step)
      end
      image = File.join(output_dir, "image.png")
      status = File.open(log_path, "w") do |log|
        prepared = if resident_generation_route
                     prepare_qwen_generation_conditioning(input, output_dir, log, log_path, &on_progress)
                   elsif checkpoint_dir = input.checkpoint_dir
                     Dir.mkdir(output_dir)
                     File.symlink(File.join(checkpoint_dir, "conditioning"), File.join(output_dir, "conditioning"))
                     true
                   else
                     prepare_resident_conditioning(input, output_dir, log)
                   end
        env = {
          "COGNI_IMAGE_DENOISE_STOP_AFTER"  => input.preview_at_step.try(&.to_s),
          "COGNI_IMAGE_DENOISE_RESUME_FROM" => input.checkpoint_dir.try { |dir| File.join(dir, "latents") },
        }

        if resident_generation_route && prepared
          log.puts "studio_stage=denoising"
          log.flush
          on_progress.call("denoising", nil)
          request = GenerationWorkerProtocol::Request.new(
            File.join(output_dir, "conditioning", "qwen_image21_conditioning.json"),
            File.join(output_dir, "latents"), image, input.steps)
          diagnostic_start = log.pos
          begin
            worker = @resident_generation.not_nil!
            pid, reply, request_ms = worker.generate(request, failure_log: log) do |line|
              log.puts line
              log.flush
              stage, step = read_progress(log_path, token.model, input.steps)
              if stage && (stage != progress_stage || step != progress_step)
                progress_stage = stage
                progress_step = step if step
                progress.call(stage, step)
              end
            end
            if @timing
              log.puts "generation_worker_pid=#{pid} generation_request_ms=#{request_ms.round(3)} " \
                       "generation_vae_cache_hit=#{reply.vae_cache_hit} generation_metal_bytes=#{reply.metal_bytes} " \
                       "generation_buffer_peak_bytes=#{reply.buffer_peak_bytes}"
            end
            nil
          rescue IO::Error | File::Error | JSON::ParseException | JSON::SerializableError
            # Keep the already prepared conditioning and rerun the original
            # one-shot GPU direct route after discarding only worker outputs.
            log.puts "generation_worker_fallback=true"
            log.flush
            report_generation_fallback(log_path, input, output_dir, diagnostic_start)
            FileUtils.rm_rf(File.join(output_dir, "latents"))
            File.delete(image) if File.exists?(image)
            fallback_args = args.dup
            fallback_args.unshift("--prepared-conditioning")
            run_process(launcher, fallback_args, log, log_path, input, env: env, &on_progress)
          end
        else
          @resident_generation.try(&.unload) if resident_generation_route
          args.unshift("--prepared-conditioning") if prepared
          args.unshift("--latents-only") if resident
          result = run_process(launcher, args, log, log_path, input, env: env, &on_progress)
          if result.success? && input.checkpoint_dir && !confirmed_resume?(log_path)
            raise "native denoiser did not confirm checkpoint resumption"
          end
          if result.success? && resident
            log.puts "studio_stage=decoding"
            log.flush
            on_progress.call("decoding", nil)
            conditioning = File.join(output_dir, "conditioning") if token.operation == "edit"
            request = VaeWorkerProtocol::Request.new(
              File.join(output_dir, "latents", "qwen_image21_latents.json"), image, conditioning)
            diagnostic_start = log.pos
            begin
              pid, reply = resident.decode(request, failure_log: log)
              if @timing
                log.puts "vae_worker_pid=#{pid} vae_cache_hit=#{reply.cache_hit} vae_load_ms=#{reply.load_ms.round(3)} " \
                         "vae_decode_ms=#{reply.decode_ms.round(3)} png_write_ms=#{reply.png_ms.round(3)} " \
                         "vae_cleanup_ms=#{reply.cleanup_ms.round(3)} vae_metal_bytes=#{reply.metal_bytes} " \
                         "vae_buffer_peak_bytes=#{reply.buffer_peak_bytes}"
              end
            rescue IO::Error | File::Error | JSON::ParseException | JSON::SerializableError
              # Recover from a crashed worker or a decoder from an older build.
              # The completed conditioning and denoise artifacts are still valid.
              log.puts "vae_worker_fallback=true"
              log.flush
              report_vae_fallback(log_path, input, output_dir, diagnostic_start)
              File.delete(image) if File.exists?(image)
              decode_args = [@model_dir, request.manifest, request.output]
              decode_args.concat(["--edit-mask", conditioning]) if conditioning
              result = run_process(qwen_decoder, decode_args, log, log_path, input, &on_progress)
            end
          end
          result
        end
      end
      unless status.nil? || status.success?
        summary = native_failure_summary(log_path, input, output_dir)
        unless summary.empty?
          STDERR.puts "Qwen Image Studio native failure (#{token.model}, exit #{status.exit_code}):"
          STDERR.puts summary
        end
        if token.model == QWEN_MODEL
          prefix = ContextCapacity::ERROR_PREFIX
          summary.each_line do |line|
            raise ArgumentError.new(line.lchop(prefix).strip) if line.starts_with?(prefix)
          end
        end
        context = progress_stage ? " during #{progress_stage}" : ""
        step_context = progress_step ? " at step #{progress_step}/#{input.steps}" : ""
        raise "native image job failed#{context}#{step_context} (exit status #{status.exit_code})"
      end

      log_timing(log_path, token) if @timing
      raise "native image launcher completed without an image" unless File.file?(image)
      size = File.size(image)
      raise "generated image exceeds the Studio image size limit" if size > Store::MAX_SNAPSHOT_BYTES
      raster = ML::PNG.read_rgba(image, max_side: 4096)
      if token.operation == "edit"
        source = ML::PNG.read_rgba(input.source_path.not_nil!, max_side: 4096)
        unless raster[:width] == source[:width] && raster[:height] == source[:height]
          raise "native edit output dimensions do not match the source image"
        end
        if matte = input.matte
          mask = ML::PNG.read_gray8(input.mask_path.not_nil!, max_side: 4096)
          rewrite_with_matte!(image, raster, source, mask, matte)
        end
      elsif input.width && input.height
        unless raster[:width] == input.width && raster[:height] == input.height
          raise "native generation output dimensions do not match the requested size"
        end
      end
      checkpoint = retain_preview_state(output_dir) if input.preview_at_step
      JobOutput.new(image, raster[:width], raster[:height], checkpoint)
    ensure
      File.delete(log_path) if log_path && File.exists?(log_path)
    end

    private def enhancer_executable : String
      File.join(@qwen_bin_dir, "qwen4_scene_prompt")
    end

    private def enhancer_available? : Bool
      backbone = @enhancer_model || return false
      ple = @enhancer_ple || return false
      File.file?(backbone) && File.file?(ple) && File.file?(enhancer_executable) &&
        File::Info.executable?(enhancer_executable)
    end

    # Called under the same Store lease as rendering and segmentation. A resident
    # image worker can hold tens of GiB even when its Metal queue is idle.
    def enhance_prompt(model : String, prompt : String, width : Int32, height : Int32) : String
      raise UnavailableError.new("Local Qwen 4 is unavailable") unless enhancer_available?
      @resident_generation.try(&.unload)
      @resident_vae.try(&.unload)
      @resident_conditioning.try(&.switch_to("qwen4"))
      request = {model: model, prompt: prompt, width: width, height: height}.to_json
      output = IO::Memory.new
      process = @process_mutex.synchronize do
        raise UnavailableError.new("Studio is shutting down") if @closed
        @process = Process.new(enhancer_executable, [@enhancer_model.not_nil!, @enhancer_ple.not_nil!],
          input: IO::Memory.new(request), output: output, error: STDERR, chdir: @repo_root)
      end
      status = wait_for_enhancer(process)
      case status.exit_code?
      when 0
        draft = JSON.parse(output.to_s)["prompt"].as_s
        if draft.strip.empty? || draft.bytesize > 8192 || !draft.valid_encoding? || draft.includes?('\0')
          raise UnavailableError.new("Qwen 4 returned an invalid prompt")
        end
        draft
      when 2 then raise UnavailableError.new("Qwen 4 could not produce a complete, valid suggestion. Try a simpler description.")
      when 3 then raise ArgumentError.new("The scene exceeds the Qwen 4 context. Shorten the prompt before enhancing.")
      when 4 then raise Store::BusyError.new("Metal is busy. Try again when the other model finishes.")
      else        raise UnavailableError.new("Qwen 4 prompt preparation failed")
      end
    rescue IO::Error | JSON::ParseException | TypeCastError | KeyError
      raise UnavailableError.new("Invalid response from the local Qwen 4 worker")
    ensure
      @process_mutex.synchronize { @process = nil if @process == process }
    end

    private def wait_for_enhancer(process : Process) : Process::Status
      result = Channel(Process::Status | Exception).new(1)
      spawn do
        begin
          result.send(process.wait)
        rescue ex
          result.send(ex)
        end
      end
      select
      when status = result.receive
        raise status if status.is_a?(Exception)
        status
      when timeout(180.seconds)
        begin
          process.signal(Signal::KILL)
        rescue IO::Error
        end
        result.receive
        raise UnavailableError.new("Qwen 4 prompt preparation timed out")
      end
    end

    def close : Nil
      @process_mutex.synchronize do
        @closed = true
        @process.try do |process|
          begin
            process.terminate
          rescue
          end
        end
      end
      @resident_generation.try(&.close)
      @resident_conditioning.try(&.close)
      @resident_vae.try(&.close)
    end

    private def prepare_qwen_generation_conditioning(input : JobInput, output_dir : String,
                                                     log : File, log_path : String,
                                                     &progress : String, Int32? -> Nil) : Bool
      if File.exists?(output_dir) || Dir.exists?(output_dir) || File.symlink?(output_dir)
        log.puts "generation_conditioning_prepare_fallback=true"
        log.flush
        return false
      end
      return true if prepare_resident_conditioning(input, output_dir, log)

      executable = File.join(@qwen_bin_dir, "qwen_image21_prepare_native_conditioning")
      conditioning_dir = File.join(output_dir, "conditioning")
      owns_output_dir = false
      begin
        Dir.mkdir(output_dir)
        owns_output_dir = true
        log.puts "studio_stage=conditioning"
        log.flush
        progress.call("conditioning", nil)
        args = [@model_dir, conditioning_dir, input.width.not_nil!.to_s, input.height.not_nil!.to_s,
                input.seed.to_s, input.prompt]
        status = run_process(executable, args, log, log_path, input, &progress)
        valid_bundle = %w[qwen_image21_conditioning.json qwen_image21_conditioning.bin]
          .all? { |name| File.file?(File.join(conditioning_dir, name)) }
        return true if status.success? && valid_bundle

        FileUtils.rm_rf(output_dir)
        owns_output_dir = false
        log.puts "generation_conditioning_prepare_fallback=true"
        log.flush
        false
      rescue ex : IO::Error | File::Error
        FileUtils.rm_rf(output_dir) if owns_output_dir
        log.puts "generation_conditioning_prepare_fallback=true"
        log.flush
        false
      end
    end

    private def prepare_resident_conditioning(input : JobInput, output_dir : String, log : IO) : Bool
      worker = @resident_conditioning
      return false unless worker && input.token.operation == "generate"

      model = input.token.model
      if model == QWEN_MODEL
        executable = File.join(@qwen_bin_dir, "qwen_image21_prepare_native_conditioning")
        model_dir = @model_dir
      else
        # Custom launchers own their conditioning interface.
        return false unless @ideogram_launcher == DEFAULT_IDEOGRAM_LAUNCHER
        executable = File.join(@ideogram_bin_dir, "ideogram46-prepare-native-input")
        model_dir = @ideogram_bf16.not_nil!
      end

      Dir.mkdir(output_dir)
      request = ConditioningWorkerProtocol::Request.new(File.join(output_dir, "conditioning"),
        input.width.not_nil!, input.height.not_nil!, input.seed, input.prompt)
      started = Time.instant
      begin
        log.puts "studio_stage=conditioning"
        pid = worker.prepare(model, executable, model_dir, request, log)
        log.puts "conditioning_worker_pid=#{pid} conditioning_request_ms=#{(Time.instant - started).total_milliseconds.round(3)}"
        log.flush
        true
      rescue ex : IO::Error | File::Error
        # Only this job's newly reserved directory can contain partial output.
        FileUtils.rm_rf(output_dir)
        log.puts "conditioning_worker_fallback=true"
        log.flush
        false
      end
    end

    private def qwen_decoder : String
      File.join(@qwen_bin_dir, "qwen_image21_decode_latent")
    end

    private def retain_preview_state(output_dir : String) : String
      latents = File.join(output_dir, "latents")
      checkpoint = File.join(output_dir, "checkpoint")
      Dir.mkdir(checkpoint, 0o700)
      retained_latents = File.join(checkpoint, "latents")
      Dir.mkdir(retained_latents, 0o700)
      %w[checkpoint.f32 checkpoint.json].each do |name|
        file = File.join(latents, name)
        unless File.file?(file) && File.size(file) > 0
          raise "native denoiser did not produce a preview checkpoint"
        end
        File.rename(file, File.join(retained_latents, name))
      end
      File.rename(File.join(output_dir, "conditioning"), File.join(checkpoint, "conditioning"))
      checkpoint
    end

    private def confirmed_resume?(log_path : String) : Bool
      expected = "denoise_resume_completed_steps=#{Store::PREVIEW_STEP}"
      File.each_line(log_path) { |line| return true if line == expected }
      false
    end

    private def run_process(command : String, args : Array(String), log : File, log_path : String,
                            input : JobInput, *, env = nil, &progress : String, Int32? -> Nil) : Process::Status
      process = @process_mutex.synchronize do
        raise "native image backend is closed" if @closed
        @process = Process.new(command, args, env: env, output: log, error: log, chdir: @repo_root)
      end
      wait_for_process(process, log_path, input.token.model, input.steps, &progress)
    ensure
      @process_mutex.synchronize { @process = nil if @process == process }
    end

    private def log_timing(log_path : String, token : Store::JobToken) : Nil
      stage = "conditioning"
      File.each_line(log_path) do |line|
        if match = line.match(/\Astudio_stage=(conditioning|denoising|decoding)\z/)
          stage = match[1]
        elsif line.matches?(/\A(?:timing (?:[a-z_]+_ms=[\d.]+ ?)+|(?:load|text|denoise|decode|denoise_load|dit_release|vae_(?:load|input|decode)|rgb_conversion|png_write|total|latent_dump)_seconds=[\d.]+|resident_path=1|conditioning_worker_pid=\d+ conditioning_request_ms=[\d.]+|conditioning_worker_fallback=true|generation_conditioning_prepare_fallback=true|generation_worker_fallback=true|generation_worker_pid=\d+ generation_request_ms=[\d.]+ generation_vae_cache_hit=(?:true|false) generation_metal_bytes=\d+ generation_buffer_peak_bytes=\d+|generation_worker_failure=[a-z_]+ generation_worker_pid=\d+ generation_worker_kill_sent=(?:true|false)|generation_worker_exit_(?:signal|code)=\d+|vae_worker_fallback=true|text_metal_weights (?:[a-z_]+=\d+ ?)+|vae_worker_pid=\d+ vae_cache_hit=(?:true|false) (?:[a-z_]+=[\d.]+ ?)+|denoising_step index=\d+ .*|step=\d+ seconds=[\d.]+)\z/)
          STDERR.puts "studio_native_timing job=#{token.job_id} model=#{token.model} stage=#{stage} #{line}"
        end
      end
    end

    private def qwen_generation_ready? : Bool
      File.directory?(@model_dir) && File.file?(@gguf) &&
        File::Info.executable?(DEFAULT_QWEN_LAUNCHER) &&
        %w[qwen_image21_prepare_native_conditioning qwen_image21_generate_latents qwen_image21_decode_latent]
          .all? { |name| File::Info.executable?(File.join(@qwen_bin_dir, name)) }
    end

    private def qwen_context_preview_ready? : Bool
      File.directory?(@model_dir) && File.file?(File.join(@model_dir, "processor", "tokenizer.json"))
    end

    private def qwen_gpu_resident_latents?(input : JobInput) : Bool
      ENV["COGNI_IMAGE_GPU_RESIDENT_LATENTS"]? == "1" &&
        input.token.operation == "generate" && !input.preview_at_step && !input.checkpoint_dir &&
        (ENV["QWEN_IMAGE21_SOLVER"]? || "euler") == "euler" &&
        (ENV["QWEN_IMAGE21_LATENT_STATE_PRECISION"]? || "float32") == "float32" &&
        ENV["QWEN_IMAGE21_PROFILE"]? != "phases"
    end

    private def qwen_resident_generation?(input : JobInput) : Bool
      references = input.reference_paths
      qwen_gpu_resident_latents?(input) &&
        ENV["QWEN_IMAGE21_STUDIO_RESIDENT_GENERATION"]? == "1" &&
        (references.nil? || references.empty?)
    end

    private def qwen_euler? : Bool
      (ENV["QWEN_IMAGE21_SOLVER"]? || "euler").downcase == "euler"
    end

    private def qwen_edit_ready? : Bool
      qwen_generation_ready? && File::Info.executable?(File.join(@qwen_bin_dir, "qwen_image21_prepare_native_edit"))
    end

    private def ideogram_ready? : Bool
      bf16 = @ideogram_bf16 || return false
      packed = @ideogram_packed || return false
      File.directory?(bf16) && File.directory?(packed) &&
        File::Info.executable?(@ideogram_launcher) &&
        %w[ideogram46-prepare-native-input ideogram46-generate-latents ideogram46_decode_latent]
          .all? { |name| File::Info.executable?(File.join(@ideogram_bin_dir, name)) }
    end

    private def wait_for_process(process : Process, log_path : String, model : String, steps : Int32,
                                 &progress : String, Int32? -> Nil) : Process::Status
      result = Channel(Process::Status | Exception).new(1)
      spawn do
        begin
          result.send(process.wait)
        rescue ex
          result.send(ex)
        end
      end

      reported_stage = nil.as(String?)
      reported_step = nil.as(Int32?)
      loop do
        stage, step = read_progress(log_path, model, steps)
        stage ||= reported_stage
        step ||= reported_step
        if stage && (stage != reported_stage || step != reported_step)
          progress.call(stage, step)
          reported_stage = stage
          reported_step = step
        end

        select
        when value = result.receive
          raise value if value.is_a?(Exception)
          return value.as(Process::Status)
        when timeout(100.milliseconds)
        end
      end
    end

    private def read_progress(log_path : String, model : String, steps : Int32) : {String?, Int32?}
      return {nil, nil} unless File.file?(log_path)
      tail = File.open(log_path, "r") do |file|
        file.seek(Math.max(0_i64, file.size - 64 * 1024), IO::Seek::Set)
        file.gets_to_end
      end

      stage = nil.as(String?)
      step = nil.as(Int32?)
      tail.each_line do |line|
        if match = line.match(/\Astudio_stage=(conditioning|denoising|decoding)\s*\z/)
          stage = match[1]
          step = nil unless stage == "denoising"
        elsif match = line.match(/\Adenoising_step index=([0-9]+)\s/)
          stage = "denoising"
          step = Math.min(match[1].to_i + 1, steps)
        elsif model == IDEOGRAM_MODEL && (match = line.match(/\Astep=([0-9]+) seconds=/))
          stage = "denoising"
          step = Math.min(match[1].to_i, steps)
        end
      end
      {stage, step}
    end

    private def report_vae_fallback(log_path : String, input : JobInput, output_dir : String, from : Int64) : Nil
      detail = native_failure_summary(log_path, input, output_dir, from: from)
      STDERR.puts "Qwen Image Studio VAE fallback (job #{input.token.job_id}):\n#{detail}"
    rescue IO::Error | File::Error
      # Failure reporting must not interfere with the one-shot recovery.
    end

    private def report_generation_fallback(log_path : String, input : JobInput,
                                           output_dir : String, from : Int64) : Nil
      detail = native_failure_summary(log_path, input, output_dir, from: from)
      STDERR.puts "Qwen Image Studio generation worker fallback (job #{input.token.job_id}):\n#{detail}"
    rescue IO::Error | File::Error
      # Failure reporting must not interfere with the one-shot recovery.
    end

    private def native_failure_summary(log_path : String, input : JobInput, output_dir : String, *, from = 0_i64) : String
      return "" unless File.file?(log_path)
      tail = File.open(log_path, "r") do |file|
        file.seek(Math.max(from, file.size - 4 * 1024), IO::Seek::Set)
        file.gets_to_end
      end
      tail = tail.gsub(input.prompt, "[prompt redacted]") unless input.prompt.empty?
      paths = [
        @repo_root,
        @model_dir,
        @gguf,
        @ideogram_bf16,
        @ideogram_packed,
        input.source_path,
        input.mask_path,
        output_dir,
        log_path,
      ].compact
      paths.concat(input.reference_paths.not_nil!) if input.reference_paths
      paths.uniq.sort_by { |path| -path.bytesize }.each do |path|
        tail = tail.gsub(path, "[local path]") unless path.empty?
      end
      tail = tail.gsub(/(?:\/[A-Za-z0-9._-]+){2,}/, "[local path]")
      tail.gsub(/\e\[[0-9;]*[A-Za-z]/, "").chars.select do |character|
        character == '\n' || character == '\r' || character == '\t' || !character.control?
      end.join.chars.last(4 * 1024).join.strip
    end

    private def qwen_args(input : JobInput, output_dir : String) : Array(String)
      if input.token.operation == "edit"
        args = ["--edit", "--mask", input.mask_path.not_nil!]
        input.reference_paths.try &.each do |reference|
          args.concat(["--edit-reference-image", reference])
        end
        unless input.window == "full"
          args.concat(["--context-window", input.window])
        end
        args.concat([
          @model_dir,
          @gguf,
          input.source_path.not_nil!,
          output_dir,
          input.seed.to_s,
          input.prompt,
          input.steps.to_s,
        ])
      else
        [
          @model_dir,
          @gguf,
          output_dir,
          input.width.not_nil!.to_s,
          input.height.not_nil!.to_s,
          input.seed.to_s,
          input.prompt,
          input.steps.to_s,
        ]
      end
    end

    private def ideogram_args(input : JobInput, output_dir : String) : Array(String)
      if input.token.operation == "edit"
        args = ["--edit", "--mask", input.mask_path.not_nil!]
        input.reference_paths.try &.each do |reference|
          args.concat(["--edit-reference-image", reference])
        end
        unless input.window == "full"
          args.concat(["--context-window", input.window])
        end
        args.concat([
          @ideogram_bf16.not_nil!,
          @ideogram_packed.not_nil!,
          input.source_path.not_nil!,
          output_dir,
          input.seed.to_s,
          input.prompt,
          "12",
        ])
      else
        [
          @ideogram_bf16.not_nil!,
          @ideogram_packed.not_nil!,
          output_dir,
          input.width.not_nil!.to_s,
          input.height.not_nil!.to_s,
          input.seed.to_s,
          input.prompt,
          "12",
        ]
      end
    end

    private def expand_repo_path(path : String) : String
      Path.new(path).absolute? ? File.expand_path(path) : File.expand_path(path, @repo_root)
    end

    private def rewrite_with_matte!(image_path : String, output : ML::PNG::Raster,
                                    source : ML::PNG::Raster, mask : ML::PNG::Raster,
                                    matte : HairMatteReferences) : Nil
      matte.apply!(source, mask, output)
      temporary = "#{image_path}.hair-matte.tmp.png"
      ML::PNG.write(temporary, output[:pixels].to_a, output[:width], output[:height], alpha: true)
      File.rename(temporary, image_path)
    ensure
      File.delete(temporary) if temporary && File.exists?(temporary)
    end
  end
end
