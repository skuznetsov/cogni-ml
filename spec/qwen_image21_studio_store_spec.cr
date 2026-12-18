require "./spec_helper"
require "file_utils"
require "../src/ml/core/png"
require "../src/ml/models/qwen_image21/studio/store"

private def qwen_studio_png(path : String, value : UInt8) : Bytes
  ML::PNG.write(path, Array(UInt8).new(4 * 4 * 4, value), 4, 4, alpha: true)
  File.read(path).to_slice.dup
end

private def qwen_studio_document(store : ML::QwenImage21::Studio::Store, value : UInt8 = 10_u8) : JSON::Any
  source = File.join(store.root, "tmp", "source.png")
  store.create_document(qwen_studio_png(source, value), 4, 4)
end

private def qwen_studio_finish(store : ML::QwenImage21::Studio::Store,
                               token : ML::QwenImage21::Studio::Store::JobToken,
                               value : UInt8) : Bool
  output = File.join(store.root, "tmp", "#{token.job_id}.png")
  qwen_studio_png(output, value)
  store.finish_job(token, output, 4, 4)
end

describe ML::QwenImage21::Studio::Store do
  it "keeps a resumable checkpoint bound to its original revision across a drag" do
    root = File.tempname("qwen-image21-studio-drag-preview")
    store = ML::QwenImage21::Studio::Store.new(root)
    path = File.join(root, "tmp", "preview.png")
    png = qwen_studio_png(path, 62_u8)
    stage = File.join(root, "tmp", "checkpoint")
    FileUtils.mkdir_p(File.join(stage, "latents"))
    File.write(File.join(stage, "latents", "checkpoint.f32"), "step six")
    token = store.create_generation("qwen-image21", "preview", 4, 4, 17_i64, 12)
    store.finish_job(token, path, 4, 4, stage).should be_true
    preview = store.document(token.document_id)
    preview["preview"]["can_resume"].as_bool.should be_true
    dragged = store.commit_drag(token.document_id, preview["revision"].as_s, preview["epoch"].as_i64, png, 4, 4)
    dragged["preview"].raw.should be_nil
    expect_raises(ML::QwenImage21::Studio::Store::ConflictError) do
      store.start_resume(token.document_id, dragged["revision"].as_s)
    end
    undone = store.undo(token.document_id, dragged["revision"].as_s)
    undone["preview"]["can_resume"].as_bool.should be_true
    store.start_resume(token.document_id, undone["revision"].as_s)
  ensure
    FileUtils.rm_rf(root) if root && File.exists?(root)
  end

  it "publishes a drag as immutable history and rejects stale epochs, dimensions and busy slots" do
    root = File.tempname("qwen-image21-studio-drag")
    store = ML::QwenImage21::Studio::Store.new(root)
    original = qwen_studio_document(store)
    id = original["id"].as_s
    revision = original["revision"].as_s
    epoch = original["epoch"].as_i64
    bytes = qwen_studio_png(File.join(root, "tmp", "drag.png"), 120_u8)
    original_bytes = File.read(store.revision_path(id, revision))
    expect_raises(ArgumentError, "dimensions") { store.commit_drag(id, revision, epoch, bytes, 3, 4) }
    job = store.start_edit(id, revision, "qwen-image21", "busy", 1_i64, 4, "full")
    expect_raises(ML::QwenImage21::Studio::Store::BusyError) { store.commit_drag(id, revision, epoch, bytes, 4, 4) }
    store.fail_job(job, "cancelled")
    dragged = store.commit_drag(id, revision, epoch, bytes, 4, 4)
    next_revision = dragged["revision"].as_s
    next_revision.should_not eq(revision)
    File.read(store.revision_path(id, next_revision)).to_slice.should eq(bytes)
    File.read(store.revision_path(id, revision)).should eq(original_bytes)
    store.undo(id, next_revision)["revision"].as_s.should eq(revision)
    expect_raises(ML::QwenImage21::Studio::Store::ConflictError) { store.commit_drag(id, revision, epoch, bytes, 4, 4) }
    store.redo(id, revision)["revision"].as_s.should eq(next_revision)
  ensure
    FileUtils.rm_rf(root) if root && File.exists?(root)
  end

  it "preserves an unconsumed preview after a failed or interrupted resume" do
    root = File.tempname("qwen-image21-studio-resume-restart")
    store = ML::QwenImage21::Studio::Store.new(root)
    png = File.join(root, "tmp", "preview.png")
    qwen_studio_png(png, 62_u8)
    stage = File.join(root, "tmp", "checkpoint")
    FileUtils.mkdir_p(File.join(stage, "latents"))
    File.write(File.join(stage, "latents", "checkpoint.f32"), "step six")

    token = store.create_generation("qwen-image21", "original description", 4, 4, 17_i64, 12)
    store.finish_job(token, png, 4, 4, stage).should be_true
    id = token.document_id
    revision = store.document(id)["revision"].as_s
    store = ML::QwenImage21::Studio::Store.new(root)
    first = store.start_resume(id, revision)
    first.token.model.should eq("qwen-image21")
    first.prompt.should eq("original description")
    first.seed.should eq(17_i64)
    store.document(id)["preview"]["can_resume"].as_bool.should be_false
    store.fail_job(first.token, "launcher failed")
    store.document(id)["preview"]["can_resume"].as_bool.should be_true
    store.start_resume(id, revision)

    restarted = ML::QwenImage21::Studio::Store.new(root)
    restarted.document(id)["job"]["stage"].as_s.should eq("interrupted")
    retry_job = restarted.start_resume(id, revision)
    File.read(File.join(retry_job.checkpoint_dir, "latents", "checkpoint.f32")).should eq("step six")
    final_png = File.join(root, "tmp", "result.png")
    qwen_studio_png(final_png, 92_u8)
    restarted.finish_job(retry_job.token, final_png, 4, 4).should be_true
    Dir.exists?(retry_job.checkpoint_dir).should be_false
    final = restarted.document(id)
    undone = restarted.undo(id, final["revision"].as_s)
    undone["revision"].as_s.should eq(revision)
    undone["preview"].raw.should be_nil
    File.read(restarted.revision_path(id, revision)).should eq(File.read(png))
  ensure
    FileUtils.rm_rf(root) if root && File.exists?(root)
  end

  it "keeps immutable snapshots across undo, redo, and a branched edit" do
    root = File.tempname("qwen-image21-studio-history")
    begin
      store = ML::QwenImage21::Studio::Store.new(root)
      original = qwen_studio_document(store)
      id = original["id"].as_s
      revision0 = original["revision"].as_s
      path0 = store.revision_path(id, revision0)
      bytes0 = File.read(path0)

      first = store.start_edit(id, revision0, "qwen-image21", "first edit", 7_i64, 4, "full")
      qwen_studio_finish(store, first, 80_u8).should be_true
      revision1 = store.document(id)["revision"].as_s
      path1 = store.revision_path(id, revision1)
      bytes1 = File.read(path1)

      undone = store.undo(id, revision1)
      undone["revision"].as_s.should eq(revision0)
      undone["can_redo"].as_bool.should be_true
      store.redo(id, revision0)["revision"].as_s.should eq(revision1)
      store.undo(id, revision1)["revision"].as_s.should eq(revision0)

      branch = store.start_edit(id, revision0, "ideogram46", "branch edit", 8_i64, 12, "auto")
      qwen_studio_finish(store, branch, 160_u8).should be_true
      branched = store.document(id)
      revision2 = branched["revision"].as_s
      revision2.should_not eq(revision1)
      branched["can_undo"].as_bool.should be_true
      branched["can_redo"].as_bool.should be_false

      File.read(store.revision_path(id, revision0)).should eq(bytes0)
      File.read(store.revision_path(id, revision1)).should eq(bytes1)
      store.undo(id, revision2)["revision"].as_s.should eq(revision0)
      store.redo(id, revision0)["revision"].as_s.should eq(revision2)
    ensure
      FileUtils.rm_rf(root) if File.exists?(root)
    end
  end

  it "discards a job made stale by undo and redo returning to the same revision" do
    root = File.tempname("qwen-image21-studio-stale-job")
    begin
      store = ML::QwenImage21::Studio::Store.new(root)
      original = qwen_studio_document(store)
      id = original["id"].as_s
      revision0 = original["revision"].as_s

      initial_edit = store.start_edit(id, revision0, "qwen-image21", "first", 1_i64, 4, "full")
      qwen_studio_finish(store, initial_edit, 60_u8).should be_true
      revision1 = store.document(id)["revision"].as_s

      stale = store.start_edit(id, revision1, "qwen-image21", "stale", 2_i64, 4, "full")
      store.undo(id, revision1)["revision"].as_s.should eq(revision0)
      store.redo(id, revision0)["revision"].as_s.should eq(revision1)
      qwen_studio_finish(store, stale, 200_u8).should be_false

      state = store.document(id)
      state["revision"].as_s.should eq(revision1)
      state["job"]["status"].as_s.should eq("discarded")
      state["job"]["error"].as_s.should contain("revision changed")
      store.revision_path(id, revision1).should be_a(String)
      state["revision_models"].as_h.size.should eq(2)
    ensure
      FileUtils.rm_rf(root) if File.exists?(root)
    end
  end

  it "marks an interrupted edit failed after restart without changing the active revision" do
    root = File.tempname("qwen-image21-studio-restart")
    begin
      store = ML::QwenImage21::Studio::Store.new(root)
      original = qwen_studio_document(store)
      id = original["id"].as_s
      revision = original["revision"].as_s
      store.start_edit(id, revision, "qwen-image21", "interrupted", 3_i64, 4, "full")

      restarted = ML::QwenImage21::Studio::Store.new(root)
      state = restarted.document(id)
      state["revision"].as_s.should eq(revision)
      state["job"]["status"].as_s.should eq("failed")
      state["job"]["stage"].as_s.should eq("interrupted")
      state["job"]["error"].as_s.should eq("server restarted while the job was running")
      restarted.status["active_job"].as_bool.should be_false
    ensure
      FileUtils.rm_rf(root) if File.exists?(root)
    end
  end

  it "uses the image slot for a selection and discards a preview after undo and redo" do
    root = File.tempname("qwen-image21-studio-stale-selection")
    store = ML::QwenImage21::Studio::Store.new(root)
    document = qwen_studio_document(store)
    id = document["id"].as_s
    original = document["revision"].as_s
    edit = store.start_edit(id, original, "qwen-image21", "edit", 1_i64, 4, "full")
    qwen_studio_finish(store, edit, 60_u8).should be_true
    revision = store.document(id)["revision"].as_s

    expect_raises(ML::QwenImage21::Studio::Store::ConflictError, "revision changed") do
      store.with_selection_source(id, revision) do |source|
        source.path.should eq(store.revision_path(id, revision))
        expect_raises(ML::QwenImage21::Studio::Store::BusyError) do
          store.create_generation("ideogram46", "busy", 512, 512, 1_i64, 12)
        end
        store.undo(id, revision)
        store.redo(id, original)
      end
    end

    store.status["active_job"].as_bool.should be_false
    store.document(id)["revision"].as_s.should eq(revision)
  ensure
    FileUtils.rm_rf(root) if root && File.exists?(root)
  end
end
