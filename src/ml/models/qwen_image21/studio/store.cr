require "file_utils"
require "json"
require "uuid"

module ML::QwenImage21::Studio
  # Local manifests reference immutable PNG snapshots. Undo and redo only move
  # a persisted cursor, so the underlying image bytes are never rewritten.
  class Store
    MAX_DOCUMENTS      = 1_000
    MAX_SNAPSHOTS      =   128
    MAX_OPERATIONS     =   512
    MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
    MAX_STORE_BYTES    = 2_i64 * 1024 * 1024 * 1024
    PREVIEW_STEP       =  6
    PREVIEW_STEPS      = 12
    UUID_PATTERN       = /\A[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\z/

    class ConflictError < ArgumentError
    end

    class BusyError < Exception
    end

    class CapacityError < Exception
    end

    record JobToken, document_id : String, job_id : String, source_revision : String?, source_epoch : Int64,
      model : String, operation : String
    record SelectionSource, path : String, width : Int32, height : Int32
    record ResumeSource, token : JobToken, prompt : String, seed : Int64, width : Int32, height : Int32,
      checkpoint_dir : String

    getter root : String

    @mutex : Mutex
    @documents : Hash(String, JSON::Any)
    @active_job_id : String?
    @stored_bytes : Int64

    def initialize(root : String)
      @root = File.expand_path(root)
      @documents_dir = File.join(@root, "documents")
      @tmp_dir = File.join(@root, "tmp")
      @mutex = Mutex.new
      @documents = {} of String => JSON::Any
      @active_job_id = nil
      @stored_bytes = 0_i64
      FileUtils.mkdir_p(@documents_dir)
      FileUtils.mkdir_p(@tmp_dir)
      load_documents!
    end

    def create_document(png : Bytes, width : Int32, height : Int32) : JSON::Any
      validate_dimensions!(width, height)
      raise ArgumentError.new("PNG file is too large") if png.size > MAX_SNAPSHOT_BYTES

      @mutex.synchronize do
        ensure_capacity!(png.size.to_i64)
        raise CapacityError.new("document limit reached") if @documents.size >= MAX_DOCUMENTS

        id = new_id
        revision = new_id
        snapshot = snapshot_record(revision, width, height, "upload", "import")
        doc = JSON.parse({
          "id"         => id,
          "history"    => [revision],
          "cursor"     => 0,
          "epoch"      => 0_i64,
          "snapshots"  => {revision => snapshot},
          "operations" => [] of JSON::Any,
          "job"        => nil,
        }.to_json)

        path = snapshot_path(id, revision)
        write_snapshot!(path, png)
        begin
          persist_document!(doc)
          @documents[id] = doc
          @stored_bytes += png.size
        rescue ex
          File.delete(path) if File.exists?(path)
          raise ex
        end
        state_unlocked(doc)
      end
    end

    def create_generation(model : String, prompt : String, width : Int32, height : Int32,
                          seed : Int64, steps : Int32) : JobToken
      validate_dimensions!(width, height)
      @mutex.synchronize do
        ensure_idle!
        raise CapacityError.new("document limit reached") if @documents.size >= MAX_DOCUMENTS

        id = new_id
        doc = empty_document(id)
        token = JobToken.new(id, new_id, nil, 0_i64, model, "generate")
        begin_job!(doc, token, prompt, seed, steps, nil, width, height)
        persist_document!(doc)
        @documents[id] = doc
        @active_job_id = token.job_id
        token
      end
    end

    def start_edit(document_id : String, revision : String, model : String, prompt : String,
                   seed : Int64, steps : Int32, window : String) : JobToken
      validate_id!(document_id, "document id")
      validate_id!(revision, "revision")
      @mutex.synchronize do
        ensure_idle!
        doc = document!(document_id)
        actual = current_revision(doc)
        raise ConflictError.new("document revision conflict") unless actual == revision
        raise ConflictError.new("document has no image to edit") unless actual
        raise CapacityError.new("document snapshot limit reached") if doc["snapshots"].as_h.size >= MAX_SNAPSHOTS

        token = JobToken.new(document_id, new_id, revision, doc["epoch"].as_i64, model, "edit")
        updated = copy(doc)
        begin_job!(updated, token, prompt, seed, steps, window, nil, nil)
        persist_document!(updated)
        @documents[document_id] = updated
        @active_job_id = token.job_id
        token
      end
    end

    def start_resume(document_id : String, revision : String) : ResumeSource
      validate_id!(document_id, "document id")
      validate_id!(revision, "revision")
      @mutex.synchronize do
        ensure_idle!
        doc = document!(document_id)
        raise ConflictError.new("document revision conflict") unless current_revision(doc) == revision
        preview = current_preview(doc, revision)
        raise ConflictError.new("this revision has no resumable denoise checkpoint") unless preview
        raise CapacityError.new("document snapshot limit reached") if doc["snapshots"].as_h.size >= MAX_SNAPSHOTS

        original = operation_for(doc, preview["job_id"].as_s)
        model = original["model"].as_s
        prompt = original["prompt"].as_s
        seed = original["seed"].as_i64
        width = original["width"].as_i
        height = original["height"].as_i
        token = JobToken.new(document_id, new_id, revision, doc["epoch"].as_i64, model, "resume")
        updated = copy(doc)
        begin_job!(updated, token, prompt, seed, PREVIEW_STEPS, nil, width, height)
        persist_document!(updated)
        @documents[document_id] = updated
        @active_job_id = token.job_id
        ResumeSource.new(token, prompt, seed, width, height, checkpoint_path(document_id))
      end
    end

    def document(id : String) : JSON::Any
      validate_id!(id, "document id")
      @mutex.synchronize { state_unlocked(document!(id)) }
    end

    def status : JSON::Any
      @mutex.synchronize do
        JSON.parse({"active_job" => !@active_job_id.nil?}.to_json)
      end
    end

    # Prompt proposals share the GPU slot without creating an image or revision.
    def with_prompt_preview(&)
      lease = new_id
      @mutex.synchronize do
        ensure_idle!
        @active_job_id = lease
      end
      yield
    ensure
      @mutex.synchronize { @active_job_id = nil if lease && @active_job_id == lease }
    end

    def revision_path(id : String, revision : String) : String
      validate_id!(id, "document id")
      validate_id!(revision, "revision")
      @mutex.synchronize do
        doc = document!(id)
        raise KeyError.new("unknown revision") unless doc["snapshots"].as_h.has_key?(revision)
        path = snapshot_path(id, revision)
        raise KeyError.new("revision image missing") unless File.file?(path)
        path
      end
    end

    # A preview consumes the same native resources as an image job, but
    # holds no document job record and writes no history or snapshot.
    def with_selection_source(id : String, revision : String, &)
      validate_id!(id, "document id")
      validate_id!(revision, "revision")
      lease = new_id
      source, epoch = @mutex.synchronize do
        ensure_idle!
        doc = document!(id)
        raise ConflictError.new("document revision conflict") unless current_revision(doc) == revision
        snapshot = doc["snapshots"][revision]
        path = snapshot_path(id, revision)
        raise KeyError.new("revision image missing") unless File.file?(path)
        source = SelectionSource.new(path, snapshot["width"].as_i, snapshot["height"].as_i)
        @active_job_id = lease
        {source, doc["epoch"].as_i64}
      end
      preview = yield source
      @mutex.synchronize do
        doc = document!(id)
        unless current_revision(doc) == revision && doc["epoch"].as_i64 == epoch
          raise ConflictError.new("document revision changed during selection")
        end
      end
      preview
    ensure
      @mutex.synchronize { @active_job_id = nil if lease && @active_job_id == lease }
    end

    def undo(id : String, expected_revision : String) : JSON::Any
      move_history(id, expected_revision, -1)
    end

    # Publish a locally computed image only against the exact head it used.
    def commit_drag(id : String, revision : String, epoch : Int64, png : Bytes,
                    width : Int32, height : Int32) : JSON::Any
      validate_id!(id, "document id")
      validate_id!(revision, "revision")
      raise ArgumentError.new("PNG file is too large") if png.size > MAX_SNAPSHOT_BYTES
      @mutex.synchronize do
        ensure_idle!
        doc = document!(id)
        unless current_revision(doc) == revision && doc["epoch"].as_i64 == epoch
          raise ConflictError.new("document revision conflict")
        end
        raise ConflictError.new("document revision epoch exhausted") if epoch == Int64::MAX
        snapshot = doc["snapshots"][revision]
        unless {width, height} == {snapshot["width"].as_i, snapshot["height"].as_i}
          raise ArgumentError.new("drag dimensions must match the current image")
        end
        raise CapacityError.new("document snapshot limit reached") if doc["snapshots"].as_h.size >= MAX_SNAPSHOTS
        ensure_capacity!(png.size.to_i64)
        next_revision = new_id
        updated = copy(doc)
        history = updated["history"].as_a
        cursor = updated["cursor"].as_i
        while history.size > cursor + 1
          history.pop
        end
        history << JSON::Any.new(next_revision)
        updated.as_h["cursor"] = JSON::Any.new(history.size - 1)
        updated.as_h["epoch"] = JSON::Any.new(epoch + 1)
        updated["snapshots"].as_h[next_revision] = snapshot_record(next_revision, width, height, "local", "drag")
        destination = snapshot_path(id, next_revision)
        write_snapshot!(destination, png)
        begin
          persist_document!(updated)
        rescue ex
          File.delete(destination) if File.exists?(destination)
          raise ex
        end
        @documents[id] = updated
        @stored_bytes += png.size
        state_unlocked(updated)
      end
    end

    def redo(id : String, expected_revision : String) : JSON::Any
      move_history(id, expected_revision, 1)
    end

    # If the current revision changed during inference, do not publish the
    # result. The caller marks the associated job discarded and cleans its temp.
    def finish_job(token : JobToken, image_path : String, width : Int32, height : Int32,
                   checkpoint_dir : String? = nil) : Bool
      validate_dimensions!(width, height)
      size = File.size(image_path)
      raise CapacityError.new("generated PNG exceeds the snapshot limit") if size > MAX_SNAPSHOT_BYTES

      @mutex.synchronize do
        doc = @documents[token.document_id]?
        unless doc && active_job?(doc, token) && current_revision(doc) == token.source_revision &&
               doc["epoch"].as_i64 == token.source_epoch
          mark_discarded_unlocked(token)
          return false
        end

        checkpoint_bytes = checkpoint_dir ? checkpoint_size(checkpoint_dir) : 0_i64
        ensure_capacity!(size + checkpoint_bytes)
        raise CapacityError.new("document snapshot limit reached") if doc["snapshots"].as_h.size >= MAX_SNAPSHOTS

        revision = new_id
        snapshot = snapshot_record(revision, width, height, token.model, token.operation)
        updated = copy(doc)
        history = updated["history"].as_a
        cursor = updated["cursor"].as_i
        while history.size > cursor + 1
          history.pop
        end
        history << JSON::Any.new(revision)
        updated.as_h["cursor"] = JSON::Any.new(history.size - 1)
        updated.as_h["epoch"] = JSON::Any.new(token.source_epoch + 1)
        updated.as_h["snapshots"].as_h[revision] = snapshot
        updated.as_h["job"] = terminal_job(updated, token, "succeeded", "completed", revision)
        update_operation!(updated, token.job_id) do |operation|
          operation["status"] = JSON::Any.new("succeeded")
          operation["result_revision"] = JSON::Any.new(revision)
        end

        retained = checkpoint_path(token.document_id)
        destination = snapshot_path(token.document_id, revision)
        published_checkpoint = false
        begin
          write_snapshot_from_file!(destination, image_path)
          if checkpoint_dir
            File.rename(checkpoint_dir, retained)
            published_checkpoint = true
            updated.as_h["preview"] = JSON.parse({revision: revision, job_id: token.job_id}.to_json)
          elsif token.operation == "resume"
            updated.as_h.delete("preview")
          end
          persist_document!(updated)
        rescue ex
          File.delete(destination) if File.exists?(destination)
          FileUtils.rm_rf(retained) if published_checkpoint
          raise ex
        end
        @documents[token.document_id] = updated
        @stored_bytes += size + checkpoint_bytes
        remove_consumed_checkpoint(retained) if token.operation == "resume"
        @active_job_id = nil if @active_job_id == token.job_id
        true
      end
    end

    def fail_job(token : JobToken, message : String) : Nil
      text = message.chars.first(1_000).join
      text = "native image job failed" if text.empty?
      @mutex.synchronize do
        if doc = @documents[token.document_id]?
          if active_job?(doc, token)
            updated = copy(doc)
            updated.as_h["job"] = terminal_job(updated, token, "failed", text, nil)
            update_operation!(updated, token.job_id) do |operation|
              operation["status"] = JSON::Any.new("failed")
              operation["error"] = JSON::Any.new(text)
            end
            persist_document!(updated)
            @documents[token.document_id] = updated
          end
        end
        @active_job_id = nil if @active_job_id == token.job_id
      end
    end

    def update_job_stage(token : JobToken, stage : String, step : Int32? = nil, steps : Int32? = nil) : Nil
      safe_stage = stage.chars.first(128).join
      @mutex.synchronize do
        if doc = @documents[token.document_id]?
          if active_job?(doc, token)
            updated = copy(doc)
            current = updated["job"].as_h
            current["stage"] = JSON::Any.new(safe_stage)
            current["step"] = JSON::Any.new(step.to_i64) if step
            current["steps"] = JSON::Any.new(steps.to_i64) if steps
            update_operation!(updated, token.job_id) do |operation|
              operation["stage"] = JSON::Any.new(safe_stage)
              operation["step"] = JSON::Any.new(step.to_i64) if step
              operation["steps"] = JSON::Any.new(steps.to_i64) if steps
            end
            persist_document!(updated)
            @documents[token.document_id] = updated
          end
        end
      end
    end

    def release_job(token : JobToken) : Nil
      @mutex.synchronize { @active_job_id = nil if @active_job_id == token.job_id }
    end

    private def move_history(id : String, expected_revision : String, direction : Int32) : JSON::Any
      validate_id!(id, "document id")
      validate_id!(expected_revision, "revision")
      @mutex.synchronize do
        doc = document!(id)
        raise ConflictError.new("document revision conflict") unless current_revision(doc) == expected_revision
        history = doc["history"].as_a
        cursor = doc["cursor"].as_i
        next_cursor = cursor + direction
        raise ConflictError.new(direction < 0 ? "nothing to undo" : "nothing to redo") unless next_cursor.in?(0...history.size)
        raise ConflictError.new("document revision epoch exhausted") if doc["epoch"].as_i64 == Int64::MAX
        updated = copy(doc)
        updated.as_h["cursor"] = JSON::Any.new(next_cursor)
        updated.as_h["epoch"] = JSON::Any.new(doc["epoch"].as_i64 + 1)
        persist_document!(updated)
        @documents[id] = updated
        state_unlocked(updated)
      end
    end

    private def load_documents! : Nil
      Dir.children(@documents_dir).each do |id|
        next unless UUID_PATTERN.matches?(id)
        manifest = File.join(document_dir(id), "document.json")
        next unless File.file?(manifest)
        doc = JSON.parse(File.read(manifest))
        validate_manifest!(id, doc)
        @documents[id] = doc
        doc["snapshots"].as_h.each do |revision, _snapshot|
          path = snapshot_path(id, revision)
          raise "studio snapshot is missing: #{revision}" unless File.file?(path)
          size = File.size(path)
          raise "studio snapshot exceeds its size limit" if size > MAX_SNAPSHOT_BYTES
          @stored_bytes += size
        end
        checkpoint = checkpoint_path(id)
        if Dir.exists?(checkpoint)
          if doc["preview"]?
            @stored_bytes += checkpoint_size(checkpoint)
          else
            # A crash between the directory rename and manifest update, or
            # after committing a resume, can leave an unreferenced checkpoint.
            FileUtils.rm_rf(checkpoint)
          end
        end
        if job = doc["job"]?.try(&.as_h?)
          if job["status"]?.try(&.as_s?) == "running"
            updated = copy(doc)
            job_id = job["id"].as_s
            message = "server restarted while the job was running"
            updated.as_h["job"] = JSON.parse({
              "id"     => job_id,
              "status" => "failed",
              "model"  => job["model"].as_s,
              "stage"  => "interrupted",
              "error"  => message,
            }.to_json)
            update_operation!(updated, job_id) do |operation|
              operation["status"] = JSON::Any.new("failed")
              operation["error"] = JSON::Any.new(message)
            end
            persist_document!(updated)
            @documents[id] = updated
          end
        end
      end
      raise CapacityError.new("studio image storage limit reached") if @stored_bytes > MAX_STORE_BYTES
    end

    private def validate_manifest!(id : String, doc : JSON::Any) : Nil
      raise "invalid studio document manifest" unless doc.as_h["id"].as_s == id
      history = doc["history"].as_a
      cursor = doc["cursor"].as_i
      raise "invalid studio history cursor" unless history.empty? ? cursor == -1 : cursor.in?(0...history.size)
      raise "invalid studio revision epoch" unless doc["epoch"].as_i64 >= 0
      snapshots = doc["snapshots"].as_h
      raise "too many studio snapshots" if snapshots.size > MAX_SNAPSHOTS
      raise "too many studio operations" if doc["operations"].as_a.size > MAX_OPERATIONS
      history.each { |revision| raise "invalid studio revision id" unless UUID_PATTERN.matches?(revision.as_s) }
      snapshots.each do |revision, snapshot|
        raise "invalid studio revision id" unless UUID_PATTERN.matches?(revision)
        raise "invalid studio snapshot metadata" unless snapshot["revision"].as_s == revision
        validate_dimensions!(snapshot["width"].as_i, snapshot["height"].as_i)
      end
      unless history.all? { |revision| snapshots.has_key?(revision.as_s) }
        raise "studio history references a missing snapshot"
      end
    end

    private def empty_document(id : String) : JSON::Any
      JSON.parse({
        "id"         => id,
        "history"    => [] of String,
        "cursor"     => -1,
        "epoch"      => 0_i64,
        "snapshots"  => {} of String => JSON::Any,
        "operations" => [] of JSON::Any,
        "job"        => nil,
      }.to_json)
    end

    private def begin_job!(doc : JSON::Any, token : JobToken, prompt : String, seed : Int64,
                           steps : Int32, window : String?, width : Int32?, height : Int32?) : Nil
      operations = doc["operations"].as_a
      raise CapacityError.new("document operation limit reached") if operations.size >= MAX_OPERATIONS
      operations << JSON.parse({
        "id"              => token.job_id,
        "model"           => token.model,
        "operation"       => token.operation,
        "source_revision" => token.source_revision,
        "source_epoch"    => token.source_epoch,
        "prompt"          => prompt,
        "seed"            => seed,
        "steps"           => steps,
        "window"          => window,
        "width"           => width,
        "height"          => height,
        "status"          => "running",
        "started_at"      => Time.utc.to_unix,
      }.to_json)
      doc.as_h["job"] = JSON.parse({
        "id"     => token.job_id,
        "status" => "running",
        "model"  => token.model,
        "stage"  => "preparing #{token.operation == "generate" ? "generation" : token.operation}",
        "step"   => token.operation == "resume" ? PREVIEW_STEP : nil,
        "steps"  => steps,
      }.to_json)
    end

    private def terminal_job(doc : JSON::Any, token : JobToken, status : String, message : String,
                             result_revision : String?) : JSON::Any
      JSON.parse({
        "id"       => token.job_id,
        "status"   => status,
        "model"    => token.model,
        "stage"    => status == "succeeded" ? "completed" : status,
        "error"    => status == "failed" || status == "discarded" ? message : nil,
        "steps"    => operation_for(doc, token.job_id)["steps"].as_i,
        "revision" => result_revision,
      }.to_json)
    end

    private def mark_discarded_unlocked(token : JobToken) : Nil
      if doc = @documents[token.document_id]?
        if active_job?(doc, token)
          updated = copy(doc)
          message = "document revision changed while the job was running"
          updated.as_h["job"] = terminal_job(updated, token, "discarded", message, nil)
          update_operation!(updated, token.job_id) do |operation|
            operation["status"] = JSON::Any.new("discarded")
            operation["error"] = JSON::Any.new(message)
          end
          persist_document!(updated)
          @documents[token.document_id] = updated
        end
      end
      @active_job_id = nil if @active_job_id == token.job_id
    end

    private def update_operation!(doc : JSON::Any, job_id : String, &block : Hash(String, JSON::Any) ->) : Nil
      operation = operation_for(doc, job_id).as_h
      yield operation
    end

    private def operation_for(doc : JSON::Any, job_id : String) : JSON::Any
      doc["operations"].as_a.find { |operation| operation["id"].as_s == job_id } ||
        raise "studio operation record is missing"
    end

    private def state_unlocked(doc : JSON::Any) : JSON::Any
      history = doc["history"].as_a
      cursor = doc["cursor"].as_i
      revision = cursor >= 0 ? history[cursor].as_s : nil
      snapshot = revision ? doc["snapshots"].as_h[revision] : nil
      preview = current_preview(doc, revision)
      revision_models = {} of String => String
      doc["snapshots"].as_h.each do |id, record|
        revision_models[id] = record["model"].as_s
      end
      JSON.parse({
        "id"        => doc["id"].as_s,
        "revision"  => revision,
        "epoch"     => doc["epoch"].as_i64,
        "image_url" => revision ? "/api/documents/#{doc["id"].as_s}/revisions/#{revision}.png" : nil,
        "width"     => snapshot ? snapshot["width"].as_i : 0,
        "height"    => snapshot ? snapshot["height"].as_i : 0,
        "can_undo"  => cursor > 0,
        "can_redo"  => cursor >= 0 && cursor + 1 < history.size,
        "job"       => doc["job"]?,
        "preview"   => preview ? {
          "revision"        => revision,
          "completed_steps" => PREVIEW_STEP,
          "total_steps"     => PREVIEW_STEPS,
          "can_resume"      => doc["job"]?.try { |job| job["status"]?.try(&.as_s?) } != "running",
        } : nil,
        "revision_models" => revision_models,
      }.to_json)
    end

    private def snapshot_record(revision : String, width : Int32, height : Int32,
                                model : String, operation : String) : JSON::Any
      JSON.parse({
        "revision"   => revision,
        "width"      => width,
        "height"     => height,
        "model"      => model,
        "operation"  => operation,
        "created_at" => Time.utc.to_unix,
      }.to_json)
    end

    private def current_revision(doc : JSON::Any) : String?
      cursor = doc["cursor"].as_i
      cursor >= 0 ? doc["history"].as_a[cursor].as_s : nil
    end

    private def active_job?(doc : JSON::Any, token : JobToken) : Bool
      @active_job_id == token.job_id &&
        doc["job"]?.try { |job| job["id"]?.try(&.as_s?) == token.job_id && job["status"]?.try(&.as_s?) == "running" } == true
    end

    private def ensure_idle! : Nil
      raise BusyError.new("another image job is already running") if @active_job_id
    end

    private def document!(id : String) : JSON::Any
      @documents[id]? || raise KeyError.new("unknown document")
    end

    private def persist_document!(doc : JSON::Any) : Nil
      directory = document_dir(doc["id"].as_s)
      FileUtils.mkdir_p(File.join(directory, "revisions"))
      atomic_write(File.join(directory, "document.json"), doc.to_json.to_slice)
    end

    private def snapshot_path(id : String, revision : String) : String
      File.join(document_dir(id), "revisions", "#{revision}.png")
    end

    private def document_dir(id : String) : String
      File.join(@documents_dir, id)
    end

    private def current_preview(doc : JSON::Any, revision : String?) : JSON::Any?
      preview = doc["preview"]?
      return unless revision && preview && preview["revision"].as_s == revision
      preview if File.file?(File.join(checkpoint_path(doc["id"].as_s), "latents", "checkpoint.f32"))
    end

    private def checkpoint_path(id : String) : String
      File.join(document_dir(id), "checkpoint")
    end

    private def checkpoint_size(path : String) : Int64
      Dir.glob(File.join(path, "**", "*")).sum(0_i64) { |entry| File.file?(entry) ? File.size(entry) : 0_i64 }
    end

    private def remove_consumed_checkpoint(path : String) : Nil
      bytes = checkpoint_size(path)
      FileUtils.rm_rf(path)
      @stored_bytes -= bytes unless Dir.exists?(path)
    rescue ex : IO::Error | File::Error
      STDERR.puts "Image Studio could not remove a consumed denoise checkpoint: #{ex.message}"
    end

    private def write_snapshot!(path : String, png : Bytes) : Nil
      atomic_write(path, png)
    end

    private def write_snapshot_from_file!(path : String, source : String) : Nil
      temporary = "#{path}.#{new_id}.tmp"
      FileUtils.mkdir_p(File.dirname(path))
      File.open(source, "rb") do |input|
        File.open(temporary, "wb") do |output|
          IO.copy(input, output)
          output.flush
        end
      end
      File.rename(temporary, path)
    ensure
      File.delete(temporary) if temporary && File.exists?(temporary)
    end

    private def atomic_write(path : String, bytes : Bytes) : Nil
      temporary = "#{path}.#{new_id}.tmp"
      FileUtils.mkdir_p(File.dirname(path))
      File.open(temporary, "wb") do |file|
        file.write(bytes)
        file.flush
      end
      File.rename(temporary, path)
    ensure
      File.delete(temporary) if temporary && File.exists?(temporary)
    end

    private def ensure_capacity!(additional : Int64) : Nil
      raise CapacityError.new("studio image storage limit reached") if @stored_bytes + additional > MAX_STORE_BYTES
    end

    private def validate_dimensions!(width : Int32, height : Int32) : Nil
      unless width.in?(1..4096) && height.in?(1..4096)
        raise ArgumentError.new("PNG dimensions exceed the supported range")
      end
    end

    private def validate_id!(id : String, label : String) : Nil
      raise ArgumentError.new("invalid #{label}") unless UUID_PATTERN.matches?(id)
    end

    private def copy(value : JSON::Any) : JSON::Any
      JSON.parse(value.to_json)
    end

    private def new_id : String
      UUID.random.to_s.downcase
    end
  end
end
