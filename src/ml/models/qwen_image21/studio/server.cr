require "base64"
require "http/server"
require "json"
require "uuid"
require "../../../core/png_decode"
require "../edit_mask"
require "../text_encoder"
require "../../qwen3vl/vision"
require "./store"
require "./backend"
require "./sam3_backend"
require "./scene_graph"
require "./scene_objects"
require "./scene_adapter"
require "./scene_decode"
require "./scene_memory"

module ML::QwenImage21::Studio
  class App
    JSON_LIMIT            = 128 * 1024
    GENERATION_JSON_LIMIT = 512 * 1024
    EDIT_JSON_LIMIT       = 34 * 1024 * 1024
    IMAGE_LIMIT           = 20 * 1024 * 1024
    REFERENCE_LIMIT       = 2 * 1024 * 1024
    PROMPT_LIMIT          = 8 * 1024
    QWEN_PROMPT_LIMIT     = 64 * 1024
    STATIC_ROOT           = File.expand_path("../../../../../web/qwen_image21_studio", __DIR__)

    @cutouts = {} of String => SceneCutout
    @memories = {} of String => SceneMemory
    @scene_adapters = {} of String => SceneAdapter
    @object_adapters = {} of String => SceneAdapter

    def initialize(@store : Store, @backend : NativeBackend, @port : Int32,
                   scene_adapter_dir : String? = ENV["COGNI_IMAGE_SCENE_ADAPTER_DIR"]?,
                   scene_memory_dir : String? = ENV["COGNI_IMAGE_SCENE_MEMORY_DIR"]?)
      if directory = scene_memory_dir.presence
        begin
          %w[qwen ideogram].each { |codec| @memories[codec] = SceneMemory.load(directory, codec) }
        rescue ex : ArgumentError | IO::Error
          @memories.clear
          STDERR.puts "Scene Lab object memory disabled: #{ex.message}"
        end
        if !@memories.empty? && File.file?(File.join(directory, "qwen", "ninja-cutout.f32"))
          begin
            %w[qwen ideogram].each { |codec| @cutouts[codec] = SceneCutout.load(directory, codec) }
          rescue ex : ArgumentError | IO::Error
            @cutouts.clear
            STDERR.puts "Scene Lab layered memory disabled: #{ex.message}"
          end
        end
      end
      if directory = scene_adapter_dir.presence
        %w[qwen ideogram].each do |codec|
          {false, true}.each do |objects|
            name = objects ? "scene_objects_#{codec}.bin" : "scene_adapter_#{codec}.bin"
            next unless File.file?(File.join(directory, name))
            begin
              adapters = objects ? @object_adapters : @scene_adapters
              adapters[codec] = SceneAdapter.load(directory, codec, objects: objects)
            rescue ex : ArgumentError | IO::Error
              STDERR.puts "Scene Lab disabled #{name}: #{ex.message}"
            end
          end
        end
      end
      @closed = false
      @thread_mutex = Mutex.new
      @preview_tokenizer_mutex = Mutex.new
      @preview_tokenizer = nil.as(ML::GGUF::Qwen35Tokenizer?)
      @sam3 = SAM3Backend.new
      FileUtils.mkdir_p(File.join(@store.root, "tmp"))
      @scene_decode = SceneDecode.new(File.join(@store.root, "tmp"))
    end

    def close : Nil
      @thread_mutex.synchronize { @closed = true }
      @backend.close
      @sam3.close
    end

    def call(context : HTTP::Server::Context) : Nil
      response = context.response
      response.headers["X-Content-Type-Options"] = "nosniff"
      response.headers["Referrer-Policy"] = "no-referrer"
      response.headers["Cache-Control"] = "no-store"
      response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"

      request = context.request
      host = request.headers["Host"]?
      unless host.in?("127.0.0.1:#{@port}", "localhost:#{@port}")
        return error(context, 403, "local Host required")
      end
      unless safe_origin?(request)
        return error(context, 403, "same-origin request required")
      end
      route(context)
    rescue ex : Store::ConflictError
      error(context, 409, ex.message || "revision conflict")
    rescue ex : Store::BusyError
      error(context, 409, ex.message || "another image job is running")
    rescue ex : SceneDecode::BusyError
      error(context, 409, ex.message || "another scene decode is running")
    rescue ex : SceneDecode::UnavailableError
      error(context, 503, ex.message || "scene decoder is unavailable")
    rescue ex : Store::CapacityError
      error(context, 507, ex.message || "studio storage limit reached")
    rescue ex : NativeBackend::UnavailableError | SAM3Backend::UnavailableError
      error(context, 503, ex.message || "native model is unavailable")
    rescue ex : KeyError
      error(context, 404, ex.message || "document not found")
    rescue ex : ArgumentError | Base64::Error | JSON::ParseException | TypeCastError | OverflowError
      error(context, 400, ex.message || "invalid request")
    rescue ex
      STDERR.puts "Qwen Image Studio request failed: #{ex.message}"
      error(context, 500, "request failed; see the local server log")
    end

    private def route(context : HTTP::Server::Context) : Nil
      request = context.request
      path = request.path
      method = request.method

      if method == "GET" && (asset = static_asset(path))
        mime, file = asset
        raise KeyError.new("studio interface asset is missing") unless File.file?(file)
        raise ArgumentError.new("studio interface asset is too large") if File.size(file) > 2 * 1024 * 1024
        context.response.content_type = mime
        context.response.print(File.read(file))
      elsif method == "GET" && (match = path.match(/\A\/api\/scene-lab\/memory\/(qwen|ideogram)\/((?:ninja|box|background|ninja-cutout|box-cutout|shutter|slate|sand)\.(?:png|f32)|(?:ninja|box)-context\.f32)\z/))
        memory_render(context, match[1], match[2])
      elsif method == "POST" && (match = path.match(/\A\/api\/scene-lab\/memory\/(qwen|ideogram)\/((?:raw-|cutout-)?(?:latent|decode)|plate-decode)\z/))
        memory_render(context, match[1], match[2])
      elsif method == "POST" && path == "/api/scene-lab/preview"
        scene_render(context)
      elsif method == "POST" && (match = path.match(/\A\/api\/scene-lab\/latent\/(qwen|ideogram)\z/))
        scene_render(context, match[1])
      elsif method == "POST" && (match = path.match(/\A\/api\/scene-lab\/decode\/(qwen|ideogram)\z/))
        scene_render(context, match[1], decode: true)
      elsif method == "GET" && path == "/api/status"
        status = JSON.parse(@backend.status.to_json)
        status.as_h["active_job"] = JSON::Any.new(@store.status["active_job"].as_bool)
        json(context, status)
      elsif method == "POST" && path == "/api/documents"
        upload_document(context)
      elsif method == "POST" && path == "/api/generations"
        create_generation(context)
      elsif method == "POST" && path == "/api/enhance-prompt"
        enhance_prompt(context)
      elsif method == "POST" && path == "/api/context-preview"
        preview_context(context)
      elsif method == "GET" && path == "/api/segmentation"
        json(context, {available: @sam3.available?})
      elsif method == "GET" && (match = path.match(/\A\/api\/documents\/([^\/]+)\/revisions\/([^\/]+)\.png\z/))
        serve_revision(context, match[1], match[2])
      elsif method == "GET" && (match = path.match(/\A\/api\/documents\/([^\/]+)\z/))
        json(context, @store.document(match[1]))
      elsif method == "POST" && (match = path.match(/\A\/api\/documents\/([^\/]+)\/edit\z/))
        edit_document(context, match[1])
      elsif method == "POST" && (match = path.match(/\A\/api\/documents\/([^\/]+)\/drag\z/))
        drag_document(context, match[1])
      elsif method == "POST" && (match = path.match(/\A\/api\/documents\/([^\/]+)\/resume\z/))
        resume_document(context, match[1])
      elsif method == "POST" && (match = path.match(/\A\/api\/documents\/([^\/]+)\/segment\z/))
        segment_document(context, match[1])
      elsif method == "POST" && (match = path.match(/\A\/api\/documents\/([^\/]+)\/(undo|redo)\z/))
        history_action(context, match[1], match[2])
      else
        error(context, 404, "route not found")
      end
    end

    private def static_asset(path : String) : {String, String}?
      case path
      when "/scene-lab/memory"                       then {"text/html; charset=utf-8", File.join(STATIC_ROOT, "scene_memory.html")}
      when "/qwen_image21_studio/scene_memory.js"    then {"text/javascript; charset=utf-8", File.join(STATIC_ROOT, "scene_memory.js")}
      when "/qwen_image21_studio/scene_memory.css"   then {"text/css; charset=utf-8", File.join(STATIC_ROOT, "scene_memory.css")}
      when "/scene-lab"                              then {"text/html; charset=utf-8", File.join(STATIC_ROOT, "scene_lab.html")}
      when "/qwen_image21_studio/scene_lab.js"       then {"text/javascript; charset=utf-8", File.join(STATIC_ROOT, "scene_lab.js")}
      when "/qwen_image21_studio/scene_lab.css"      then {"text/css; charset=utf-8", File.join(STATIC_ROOT, "scene_lab.css")}
      when "/"                                       then {"text/html; charset=utf-8", File.join(STATIC_ROOT, "index.html")}
      when "/qwen_image21_studio/app.js"             then {"text/javascript; charset=utf-8", File.join(STATIC_ROOT, "app.js")}
      when "/qwen_image21_studio/mask_refinement.js" then {"text/javascript; charset=utf-8", File.join(STATIC_ROOT, "mask_refinement.js")}
      when "/qwen_image21_studio/hair_matting.js"    then {"text/javascript; charset=utf-8", File.join(STATIC_ROOT, "hair_matting.js")}
      when "/qwen_image21_studio/drag_warp.js"       then {"text/javascript; charset=utf-8", File.join(STATIC_ROOT, "drag_warp.js")}
      when "/qwen_image21_studio/drag_tool.js"       then {"text/javascript; charset=utf-8", File.join(STATIC_ROOT, "drag_tool.js")}
      when "/qwen_image21_studio/styles.css"         then {"text/css; charset=utf-8", File.join(STATIC_ROOT, "styles.css")}
      else                                                nil
      end
    end

    private def memory_render(context : HTTP::Server::Context, codec : String, action : String) : Nil
      bank = @memories[codec]?
      return error(context, 503, "object memory is unavailable") unless bank
      start = Time.instant
      decode = action.ends_with?("decode")
      layers = @cutouts[codec]?
      if action.starts_with?("cutout-") || action == "plate-decode"
        return error(context, 503, "layered object memory is unavailable") unless layers
        fields = json_body(context, 1024).as_h
        if action == "plate-decode"
          bytes = @scene_decode.decode(codec, layers.compose(fields, bank), SceneMemory::SIDE)
        else
          bytes = layers.compose(fields)
          bytes = @scene_decode.decode_cutout(codec, bytes) if decode
        end
      elsif decode || action.ends_with?("latent")
        bytes = bank.compose(json_body(context, 1024).as_h, contextual: !action.starts_with?("raw-"))
        bytes = @scene_decode.decode(codec, bytes, SceneMemory::SIDE) if decode
      elsif SceneCutout.asset?(action)
        return error(context, 503, "layered object memory is unavailable") unless layers
        bytes = layers.asset(action)
      else
        bytes = bank.asset(action)
      end
      response = context.response
      response.headers["X-Scene-Cutout"] = "1" if layers
      response.headers["X-Scene-Affine"] = "1" if layers
      if arm = layers.try(&.arm)
        response.headers["X-Scene-Arm"] = "1"
        response.headers["X-Scene-Arm-Rig"] = arm.to_json if action == "background.png"
      end
      response.headers["X-Scene-Ms"] = (Time.instant - start).total_milliseconds.round(3).to_s
      response.content_type = decode || action.ends_with?(".png") ? "image/png" : "application/octet-stream"
      response.content_length = bytes.size
      response.write(bytes)
    end

    private def scene_keys(fields, names)
      unless fields.size == names.size && names.all? { |name| fields.has_key?(name) }
        raise ArgumentError.new("expected scene fields #{names.join(", ")}")
      end
    end

    private def scene_number(fields, name) : Float64
      case value = fields[name].raw
      when Float64, Int64 then value.to_f
      else                     raise ArgumentError.new("#{name} must be a number")
      end
    end

    private def scene_graph(fields)
      if fields.has_key?("objects")
        scene_keys(fields, %w[objects azimuth elevation])
        poses = fields["objects"].as_a.map do |entry|
          item = entry.as_h
          scene_keys(item, %w[id x y z angle])
          SceneObjects::Pose.new(item["id"].as_s, scene_number(item, "x"), scene_number(item, "y"),
            scene_number(item, "z"), scene_number(item, "angle"))
        end
        SceneObjects.new(poses, scene_number(fields, "azimuth"), scene_number(fields, "elevation"))
      else
        scene_keys(fields, %w[x y z azimuth elevation])
        SceneGraph.new(scene_number(fields, "x"), scene_number(fields, "y"), scene_number(fields, "z"),
          scene_number(fields, "azimuth"), scene_number(fields, "elevation"))
      end
    end

    # Stateless lab requests never acquire a document revision or a generation worker.
    private def scene_render(context : HTTP::Server::Context, codec : String? = nil, decode : Bool = false) : Nil
      fields = json_body(context, 1024).as_h
      start = Time.instant
      scene = scene_graph(fields)
      adapters = scene.is_a?(SceneObjects) ? @object_adapters : @scene_adapters
      if codec
        raise SceneDecode::UnavailableError.new("scene decoder is unavailable") if decode && !@scene_decode.available?(codec)
        adapter = adapters[codec]?
        return error(context, 503, "scene projection is unavailable") unless adapter
        values = adapter.predict(scene.features)
        # The on-disk codec uses little-endian float32 tokens.
        data = IO::Memory.new(values.size * 4)
        values.each { |v| data.write_bytes(v, IO::ByteFormat::LittleEndian) }
        bytes = data.to_slice
        bytes = @scene_decode.decode(codec, bytes) if decode
      else
        rgba = scene.rgba(512)
        bytes = Bytes.new(rgba.to_unsafe, rgba.size)
      end
      response = context.response
      response.headers["X-Scene-Ms"] = (Time.instant - start).total_milliseconds.round(3).to_s
      response.headers["X-Scene-Codecs"] = adapters.keys.join(",")
      if !codec
        response.headers["X-Scene-Memory"] = "1" unless @memories.empty?
        response.headers["X-Scene-Objects"] = "2"
        response.headers["X-Scene-Decoders"] = %w[qwen ideogram].select { |name| adapters.has_key?(name) && @scene_decode.available?(name) }.join(",")
      end
      response.content_type = decode ? "image/png" : "application/octet-stream"
      response.content_length = bytes.size
      response.write(bytes)
    end

    private def upload_document(context : HTTP::Server::Context) : Nil
      require_media_type!(context, "image/png")
      png = read_bounded(context, IMAGE_LIMIT)
      temporary = File.join(@store.root, "tmp", "#{UUID.random}.upload.png")
      File.write(temporary, png)
      image = ML::PNG.read_rgba(temporary, max_side: 4096)
      state = @store.create_document(png, image[:width], image[:height])
      context.response.status_code = 201
      json(context, state)
    ensure
      File.delete(temporary) if temporary && File.exists?(temporary)
    end

    private def enhance_prompt(context : HTTP::Server::Context) : Nil
      fields = json_body(context, GENERATION_JSON_LIMIT).as_h
      model = required_string(fields, "model")
      prompt = required_prompt(fields, model)
      width = required_int(fields, "width", 1, 4096)
      height = required_int(fields, "height", 1, 4096)
      @backend.ensure_generation_geometry!(model, width, height)
      started = Time.instant
      draft = @store.with_prompt_preview do
        @sam3.release
        @backend.enhance_prompt(model, prompt, width, height)
      end
      json(context, {prompt: draft, elapsed_ms: (Time.instant - started).total_milliseconds.round.to_i64})
    end

    private def create_generation(context : HTTP::Server::Context) : Nil
      fields = json_body(context, GENERATION_JSON_LIMIT).as_h
      model = optional_string(fields, "model") || NativeBackend::QWEN_MODEL
      prompt = required_prompt(fields, model)
      width = required_int(fields, "width", 1, 4096)
      height = required_int(fields, "height", 1, 4096)
      seed = optional_seed(fields)
      default_steps = model == NativeBackend::IDEOGRAM_MODEL ? 12 : 40
      steps = optional_int(fields, "steps", default_steps, 2, 100)
      preview_at_step = if fields.has_key?("preview_at_step")
                          required_int(fields, "preview_at_step", Store::PREVIEW_STEP, Store::PREVIEW_STEP)
                        end
      if preview_at_step && steps != Store::PREVIEW_STEPS
        raise ArgumentError.new("denoise preview requires a 12-step schedule")
      end
      @backend.validate_generation!(model, width, height, steps, preview_at_step: preview_at_step)
      token = @store.create_generation(model, prompt, width, height, seed, steps)
      job_input = JobInput.new(token, prompt, seed, steps, width, height, nil, nil, nil, "full",
        preview_at_step: preview_at_step)
      schedule_job(job_input)
      context.response.status_code = 202
      json(context, @store.document(token.document_id))
    end

    private def preview_context(context : HTTP::Server::Context) : Nil
      fields = json_body(context, EDIT_JSON_LIMIT).as_h
      model = optional_string(fields, "model") || NativeBackend::QWEN_MODEL
      raise ArgumentError.new("context preview is available only for Qwen Image 2.1") unless model == NativeBackend::QWEN_MODEL
      operation = required_string(fields, "operation")
      prompt = required_prompt(fields, model)

      case operation
      when "generate"
        width = required_int(fields, "width", 1, 4096)
        height = required_int(fields, "height", 1, 4096)
        @backend.ensure_generation_geometry!(model, width, height)
        input = ML::QwenImage21::TextEncoder.prepare_prompt(prompt, context_preview_tokenizer)
        scale = ML::GGUF::QwenImage21ConditioningBundle::VAE_SCALE_FACTOR
        target_rows = (width // scale) * (height // scale)
        context_preview_response(context, operation, prompt, input.raw_token_ids.size.to_i32,
          input.retained_rows.size.to_i32, [] of Int32, target_rows)
      when "edit"
        preview_edit_context(context, fields, prompt)
      else
        raise ArgumentError.new("operation must be generate or edit")
      end
    end

    private def preview_edit_context(context : HTTP::Server::Context,
                                     fields : Hash(String, JSON::Any), prompt : String) : Nil
      preview_dir = nil.as(String?)
      document_id = required_string(fields, "document_id")
      revision = required_string(fields, "revision")
      current_revision = @store.document(document_id)["revision"]?.try(&.as_s?)
      raise Store::ConflictError.new("document revision conflict") unless current_revision == revision
      source_path = @store.revision_path(document_id, revision)

      window = edit_window(fields)
      mask_bytes = decode_edit_mask(fields)

      preview_dir = File.join(@store.root, "tmp", "context-#{UUID.random}")
      Dir.mkdir(preview_dir, 0o700)
      mask_path = File.join(preview_dir, "mask.png")
      File.write(mask_path, mask_bytes, perm: 0o600)
      reference_paths = edit_references(fields).map_with_index do |reference, index|
        save_edit_reference(reference, File.join(preview_dir, "reference-#{index + 2}.png"))
      end

      source = ML::PNG.read_rgba(source_path, max_side: 4096)
      mask = ML::PNG.read_gray8(mask_path, max_side: 4096)
      raise ArgumentError.new("mask must cover at least one pixel") unless mask[:pixels].any? { |value| value != 0 }
      selection = ML::QwenImage21::EditMask.new(source, mask, window == "full" ? nil : window)
      @backend.ensure_edit_geometry!(NativeBackend::QWEN_MODEL, selection.window.width, selection.window.height)

      grid_height, grid_width, source_slots = ML::GGUF::Qwen3VLVision.grid_for_geometry(
        selection.window.width, selection.window.height,
      )
      grids = [{grid_height, grid_width}] of Tuple(Int32, Int32)
      reference_paths.each do
        donor_height, donor_width, _slots = ML::GGUF::Qwen3VLVision.grid_for_geometry(
          NativeBackend::EDIT_REFERENCE_SIZE, NativeBackend::EDIT_REFERENCE_SIZE,
        )
        grids << {donor_height, donor_width}
      end
      tokenizer = context_preview_tokenizer
      input = if reference_paths.empty?
                ML::QwenImage21::TextEncoder.prepare_single_image_edit_prompt(
                  prompt, tokenizer, grid_height, grid_width,
                )
              else
                ML::QwenImage21::TextEncoder.prepare_multi_image_edit_prompt(prompt, tokenizer, grids)
              end
      image_slots = input.image_slots
      unless image_slots.first == source_slots
        raise "Qwen-Image 2.1 preview image slots differ from validated source geometry"
      end

      # A revision may have advanced while a large mask or prompt was being
      # prepared. Do not return a preview for a source that is no longer current.
      unless @store.document(document_id)["revision"]?.try(&.as_s?) == revision
        raise Store::ConflictError.new("document revision changed during context preview")
      end
      scale = ML::GGUF::QwenImage21ConditioningBundle::VAE_SCALE_FACTOR
      target_rows = (selection.window.width // scale) * (selection.window.height // scale)
      context_preview_response(context, "edit", prompt, input.raw_token_ids.size.to_i32,
        input.retained_count, image_slots, target_rows)
    ensure
      FileUtils.rm_rf(preview_dir) if preview_dir && File.directory?(preview_dir)
    end

    private def context_preview_tokenizer : ML::GGUF::Qwen35Tokenizer
      @preview_tokenizer_mutex.synchronize do
        @preview_tokenizer ||= @backend.load_context_preview_tokenizer
      end
    end

    private def context_preview_response(context : HTTP::Server::Context, operation : String,
                                         prompt : String, raw_rows : Int32, retained_rows : Int32,
                                         image_slots : Array(Int32), target_rows : Int32) : Nil
      total_slots = image_slots.sum
      encoder_estimate = ML::QwenImage21::ContextCapacity.encoder_bytes(raw_rows, total_slots)
      available = ML::QwenImage21::ContextCapacity.current_host_available_bytes
      prefix_rows = ML::QwenImage21::ContextCapacity.prefix_rows(retained_rows, total_slots)
      json(context, {
        model:                    NativeBackend::QWEN_MODEL,
        operation:                operation,
        prompt_bytes:             prompt.bytesize,
        raw_encoder_rows:         raw_rows,
        retained_encoder_rows:    retained_rows,
        prompt_and_template_rows: retained_rows - total_slots,
        image_slots:              image_slots,
        denoiser:                 {
          prefix_rows: prefix_rows,
          target_rows: target_rows,
          joint_rows:  prefix_rows + target_rows,
        },
        memory: {
          stage:                "text encoder",
          estimated_bytes:      encoder_estimate,
          available_host_bytes: available,
          sufficient:           available.try { |bytes| encoder_estimate <= bytes },
          reservation:          false,
          note:                 "Point-in-time host estimate for the text encoder; not a reservation. Metal denoiser memory is checked before denoising.",
        },
      })
    end

    private def resume_document(context : HTTP::Server::Context, document_id : String) : Nil
      fields = json_body(context).as_h
      revision = required_string(fields, "revision")
      source = @store.start_resume(document_id, revision)
      input = JobInput.new(source.token, source.prompt, source.seed, Store::PREVIEW_STEPS, source.width,
        source.height, nil, nil, nil, "full", checkpoint_dir: source.checkpoint_dir)
      schedule_job(input)
      context.response.status_code = 202
      json(context, @store.document(document_id))
    end

    private def edit_document(context : HTTP::Server::Context, document_id : String) : Nil
      fields = json_body(context, EDIT_JSON_LIMIT).as_h
      revision = required_string(fields, "revision")
      model = optional_string(fields, "model") || NativeBackend::QWEN_MODEL
      @backend.ensure_available!(model, "edit")
      prompt = required_prompt(fields, model)
      seed = optional_seed(fields)
      steps = optional_int(fields, "steps", model == NativeBackend::IDEOGRAM_MODEL ? 12 : 40, 2, 100)
      if model == NativeBackend::IDEOGRAM_MODEL && steps != 12
        raise ArgumentError.new("Ideogram masked editing uses its fixed 12-step schedule")
      end
      window = edit_window(fields)
      source_path = @store.revision_path(document_id, revision)
      mask_bytes = decode_edit_mask(fields)

      job_id = UUID.random.to_s.downcase
      job_dir = File.join(@store.root, "tmp", job_id)
      Dir.mkdir(job_dir, 0o700)
      mask_path = File.join(job_dir, "mask.png")
      File.write(mask_path, mask_bytes)
      reference_paths = edit_references(fields).map_with_index do |reference, index|
        save_edit_reference(reference, File.join(job_dir, "reference-#{index + 2}.png"))
      end

      source = ML::PNG.read_rgba(source_path, max_side: 4096)
      mask = ML::PNG.read_gray8(mask_path, max_side: 4096)
      raise ArgumentError.new("mask must cover at least one pixel") unless mask[:pixels].any? { |value| value != 0 }
      matte = if matte_text = optional_string(fields, "matte")
                encoded_limit = ((HairMatteReferences::MAX_BYTES + 2) // 3) * 4
                raise ArgumentError.new("hair matte references are too large") if matte_text.bytesize > encoded_limit
                records = Base64.decode(matte_text)
                HairMatteReferences.new(records, source, mask)
              else
                nil
              end
      edit_selection = ML::QwenImage21::EditMask.new(
        source,
        mask,
        window == "full" ? nil : window,
        auto_size: model == NativeBackend::IDEOGRAM_MODEL ? 512 : nil,
      )
      @backend.ensure_edit_geometry!(model, edit_selection.window.width, edit_selection.window.height)

      token = @store.start_edit(document_id, revision, model, prompt, seed, steps, window)
      job_input = JobInput.new(token, prompt, seed, steps, nil, nil, source_path, mask_path, matte, window,
        reference_paths: reference_paths)
      schedule_job(job_input, job_dir)
      context.response.status_code = 202
      json(context, @store.document(document_id))
    rescue ex
      FileUtils.rm_rf(job_dir) if job_dir && File.directory?(job_dir)
      raise ex
    end

    private def edit_references(fields : Hash(String, JSON::Any)) : Array(String)
      single = optional_string(fields, "reference_image")
      if references = fields["reference_images"]?
        raise ArgumentError.new("use either reference_images or reference_image") if single
        images = references.as_a? || raise ArgumentError.new("reference_images must be an array of strings")
        limit = NativeBackend::MAX_EDIT_REFERENCES
        raise ArgumentError.new("reference_images accepts up to #{limit} donors") if images.size > limit
        return images.map { |image| image.as_s? || raise ArgumentError.new("reference_images must be an array of strings") }
      end
      single ? [single] : [] of String
    end

    private def edit_window(fields : Hash(String, JSON::Any)) : String
      window = optional_string(fields, "window") || "auto"
      unless window == "full" || window == "auto" || /\A[0-9]+,[0-9]+,[0-9]+,[0-9]+\z/.matches?(window)
        raise ArgumentError.new("window must be auto, full, or x,y,width,height")
      end
      window
    end

    private def decode_edit_mask(fields : Hash(String, JSON::Any)) : Bytes
      mask_text = required_string(fields, "mask")
      encoded_limit = ((IMAGE_LIMIT + 2) // 3) * 4
      raise ArgumentError.new("mask PNG is too large") if mask_text.bytesize > encoded_limit
      mask_bytes = Base64.decode(mask_text)
      raise ArgumentError.new("mask PNG is empty or too large") if mask_bytes.empty? || mask_bytes.size > IMAGE_LIMIT
      mask_bytes
    end

    private def save_edit_reference(encoded : String, path : String) : String
      encoded_limit = ((REFERENCE_LIMIT + 2) // 3) * 4
      raise ArgumentError.new("reference PNG exceeds 2 MiB") if encoded.bytesize > encoded_limit
      bytes = Base64.decode(encoded)
      raise ArgumentError.new("reference PNG is empty or exceeds 2 MiB") if bytes.empty? || bytes.size > REFERENCE_LIMIT
      File.write(path, bytes, perm: 0o600)
      size = NativeBackend::EDIT_REFERENCE_SIZE
      raster = ML::PNG.read_rgba(path, max_side: size)
      unless {raster[:width], raster[:height]} == {size, size}
        raise ArgumentError.new("reference PNG must be #{size}×#{size}")
      end
      path
    rescue ex : IO::Error
      # Truncated or invalid compressed PNG data can fail during decoding.
      raise ArgumentError.new("could not read reference PNG")
    end

    private def history_action(context : HTTP::Server::Context, id : String, action : String) : Nil
      fields = json_body(context).as_h
      revision = required_string(fields, "revision")
      state = action == "undo" ? @store.undo(id, revision) : @store.redo(id, revision)
      json(context, state)
    end

    private def drag_document(context : HTTP::Server::Context, id : String) : Nil
      require_media_type!(context, "image/png")
      query = context.request.query_params
      revisions = query.fetch_all("revision")
      epochs = query.fetch_all("epoch")
      raise ArgumentError.new("revision and epoch are required") unless revisions.size == 1 && epochs.size == 1
      epoch = epochs[0].to_i64?
      raise ArgumentError.new("epoch must be a nonnegative integer") unless epoch && epoch >= 0
      png = read_bounded(context, Store::MAX_SNAPSHOT_BYTES)
      temporary = File.join(@store.root, "tmp", "#{UUID.random}.drag.png")
      File.write(temporary, png)
      begin
        image = ML::PNG.read_rgba(temporary, max_side: 4096)
      rescue ex : IO::Error | Compress::Zlib::Error
        raise ArgumentError.new("invalid drag PNG")
      end
      state = @store.commit_drag(id, revisions[0], epoch, png, image[:width], image[:height])
      json(context, state)
    ensure
      File.delete(temporary) if temporary && File.exists?(temporary)
    end

    private def segment_document(context : HTTP::Server::Context, id : String) : Nil
      raise SAM3Backend::UnavailableError.new("native SAM 3 is unavailable") unless @sam3.available?
      fields = json_body(context, 4 * 1024).as_h
      revision = required_string(fields, "base_revision_id")
      points = fields["points"]?.try(&.as_a?)
      unless points && points.size.in?(1..SAM3Backend::MAX_POINTS)
        raise ArgumentError.new("selection needs 1 to #{SAM3Backend::MAX_POINTS} points")
      end

      image = @store.with_selection_source(id, revision) do |source|
        clicks = points.map do |point|
          point_fields = point.as_h
          SAM3Backend::Point.new(
            required_int(point_fields, "x", 0, source.width - 1),
            required_int(point_fields, "y", 0, source.height - 1),
            required_int(point_fields, "label", 0, 1),
          )
        end
        raise ArgumentError.new("selection needs a foreground point") unless clicks.any? { |click| click.label == 1 }
        directory = File.join(@store.root, "tmp", "sam3-#{UUID.random}")
        @sam3.preview(source, clicks, directory)
      end
      context.response.content_type = "image/png"
      context.response.content_length = image.size
      context.response.write(image)
    end

    private def schedule_job(input : JobInput, job_dir : String? = nil) : Nil
      token = input.token
      directory = job_dir || File.join(@store.root, "tmp", token.job_id)
      output_dir = File.join(directory, "output")
      FileUtils.mkdir_p(directory)
      @thread_mutex.synchronize do
        raise Store::BusyError.new("studio server is closing") if @closed
        spawn do
          begin
            @sam3.release
            stage = input.checkpoint_dir ? "loading denoise checkpoint" : "conditioning"
            @store.update_job_stage(token, stage, steps: input.steps)
            output = @backend.run(input, output_dir) do |stage, step|
              @store.update_job_stage(token, stage, step: step, steps: input.steps)
            end
            @store.update_job_stage(token, "saving immutable image snapshot", steps: input.steps)
            @store.finish_job(token, output.path, output.width, output.height, output.checkpoint_dir)
          rescue ex
            begin
              @store.fail_job(token, ex.message || "native image job failed")
            rescue persist_error
              STDERR.puts "Qwen Image Studio could not persist job failure: #{persist_error.message}"
            end
          ensure
            @store.release_job(token)
            FileUtils.rm_rf(directory) if File.directory?(directory)
          end
        end
      end
    rescue ex
      @store.fail_job(input.token, ex.message || "native image job could not start")
      FileUtils.rm_rf(directory) if directory && File.directory?(directory)
      raise ex
    end

    private def serve_revision(context : HTTP::Server::Context, id : String, revision : String) : Nil
      path = @store.revision_path(id, revision)
      context.response.content_type = "image/png"
      context.response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
      context.response.content_length = File.size(path)
      File.open(path, "rb") { |file| IO.copy(file, context.response) }
    end

    private def safe_origin?(request : HTTP::Request) : Bool
      host = request.headers["Host"]?
      if origin = request.headers["Origin"]?
        return origin == "http://#{host}"
      end
      if site = request.headers["Sec-Fetch-Site"]?
        return site == "same-origin" || site == "none"
      end
      true # Native local clients do not normally send Origin or Fetch Metadata.
    end

    private def require_media_type!(context : HTTP::Server::Context, expected : String) : Nil
      type = context.request.headers["Content-Type"]?.try { |value| value.split(';', 2)[0].strip.downcase }
      raise ArgumentError.new("#{expected} content type required") unless type == expected
    end

    private def json_body(context : HTTP::Server::Context, limit : Int32 = JSON_LIMIT) : JSON::Any
      require_media_type!(context, "application/json")
      input = JSON.parse(String.new(read_bounded(context, limit)))
      input.as_h
      input
    end

    private def read_bounded(context : HTTP::Server::Context, limit : Int32) : Bytes
      if length = context.request.content_length
        raise ArgumentError.new("request body is too large") if length > limit
      end
      io = context.request.body
      raise ArgumentError.new("request body required") unless io
      buffer = IO::Memory.new
      chunk = Bytes.new(16_384)
      while (count = io.read(chunk)) > 0
        raise ArgumentError.new("request body is too large") if buffer.size + count > limit
        buffer.write(chunk[0, count])
      end
      buffer.to_slice.dup
    end

    private def required_prompt(fields : Hash(String, JSON::Any), model : String) : String
      prompt = required_string(fields, "prompt")
      raise ArgumentError.new("prompt must not be empty") if prompt.strip.empty?
      prompt_limit = model == NativeBackend::QWEN_MODEL ? QWEN_PROMPT_LIMIT : PROMPT_LIMIT
      raise ArgumentError.new("prompt is too long") if prompt.bytesize > prompt_limit
      prompt
    end

    private def required_string(fields : Hash(String, JSON::Any), key : String) : String
      value = fields[key]?.try(&.as_s?) || raise ArgumentError.new("#{key} must be a string")
      raise ArgumentError.new("#{key} must not be empty") if value.empty?
      value
    end

    private def optional_string(fields : Hash(String, JSON::Any), key : String) : String?
      value = fields[key]?
      return nil unless value
      text = value.as_s?
      raise ArgumentError.new("#{key} must be a string") unless text
      text
    end

    private def required_int(fields : Hash(String, JSON::Any), key : String, minimum : Int32, maximum : Int32) : Int32
      value = fields[key]?.try(&.as_i?) || raise ArgumentError.new("#{key} must be an integer")
      raise ArgumentError.new("#{key} is out of range") unless value.in?(minimum.to_i64..maximum.to_i64)
      value.to_i32
    end

    private def optional_int(fields : Hash(String, JSON::Any), key : String, fallback : Int32,
                             minimum : Int32, maximum : Int32) : Int32
      return fallback unless fields.has_key?(key)
      required_int(fields, key, minimum, maximum)
    end

    private def optional_seed(fields : Hash(String, JSON::Any)) : Int64
      return 0_i64 unless value = fields["seed"]?
      seed = value.as_i?
      raise ArgumentError.new("seed must be a nonnegative integer") unless seed && seed >= 0
      seed.to_i64
    end

    private def json(context : HTTP::Server::Context, value) : Nil
      context.response.content_type = "application/json; charset=utf-8"
      context.response.print(value.to_json)
    end

    private def error(context : HTTP::Server::Context, status : Int32, message : String) : Nil
      context.response.status_code = status
      json(context, {error: message})
    end
  end
end
