require "./spec_helper"
require "file_utils"
require "../src/ml/models/qwen_image21/studio/store"
require "../src/ml/models/qwen_image21/studio/backend"
require "../src/ml/models/qwen_image21/studio/resident_conditioning"

private class ResidentConditioningFixture
  getter root : String
  getter qwen_model : String
  getter ideogram_model : String
  getter executable : String
  getter build_dir : String
  getter qwen_gguf : String
  getter source_png : String
  getter mask_png : String
  getter ideogram_bf16 : String
  getter ideogram_packed : String

  def initialize
    @root = File.tempname("qwen-studio-resident-conditioning")
    @qwen_model = File.join(@root, "qwen")
    @ideogram_model = File.join(@root, "ideogram")
    @build_dir = File.join(@root, "build")
    @qwen_gguf = File.join(@root, "qwen.gguf")
    @source_png = File.join(@root, "source.png")
    @mask_png = File.join(@root, "mask.png")
    @ideogram_bf16 = File.join(@root, "ideogram-bf16")
    @ideogram_packed = File.join(@root, "ideogram-packed")
    FileUtils.mkdir_p(@qwen_model)
    FileUtils.mkdir_p(@ideogram_model)
    FileUtils.mkdir_p(@build_dir)
    FileUtils.mkdir_p(@ideogram_bf16)
    FileUtils.mkdir_p(@ideogram_packed)
    File.touch(@qwen_gguf)
    ML::PNG.write(@source_png, Array(UInt8).new(256 * 256 * 4, 80_u8), 256, 256, alpha: true)
    File.touch(@mask_png)

    @executable = File.join(@root, "conditioning-worker")
    File.write(@executable, <<-'SH')
      #!/bin/sh
      set -eu
      if [ "${1-}" != "--studio-worker" ]; then
        output_dir=$2
        mkdir -p "$output_dir"
        : > "$output_dir/qwen_image21_conditioning.json"
        : > "$output_dir/qwen_image21_conditioning.bin"
        exit 0
      fi
      model_dir=$2
      echo "$$" >> "$model_dir/worker-pids"

      while IFS= read -r line; do
        mode_file="$model_dir/worker-mode"
        mode=ok
        if [ -f "$mode_file" ]; then
          mode=$(cat "$mode_file")
          rm -f "$mode_file"
        fi

        output_dir=${line#*\"output_dir\":\"}
        output_dir=${output_dir%%\"*}
        mkdir -p "$output_dir"

        case "$mode" in
          eof)
            echo partial-worker-output > "$output_dir/qwen_image21_conditioning.json"
            exit 17
            ;;
          incomplete)
            echo partial-worker-output > "$output_dir/qwen_image21_conditioning.json"
            echo 'studio_conditioning_reply={"ok":true}'
            continue
            ;;
          malformed)
            echo 'studio_conditioning_reply={bad-json'
            exit 19
            ;;
        esac

        case "$model_dir" in
          */ideogram)
            : > "$output_dir/input.safetensors"
            ;;
          *)
            : > "$output_dir/qwen_image21_conditioning.json"
            : > "$output_dir/qwen_image21_conditioning.bin"
            ;;
        esac
        echo "worker-log pid=$$"
        echo 'studio_conditioning_reply={"ok":true}'
      done
      SH
    File.chmod(@executable, 0o755)
  end

  def request(name : String) : ML::QwenImage21::ConditioningWorkerProtocol::Request
    ML::QwenImage21::ConditioningWorkerProtocol::Request.new(
      File.join(@root, name, "conditioning"), 512, 512, 7_i64, "fixture prompt")
  end

  def qwen_pids : Array(Int64)
    worker_pids(@qwen_model)
  end

  def ideogram_pids : Array(Int64)
    worker_pids(@ideogram_model)
  end

  def fail_next(model_dir : String, mode : String) : Nil
    File.write(File.join(model_dir, "worker-mode"), mode)
  end

  def setup_backend_files : Nil
    copy_executable("qwen_image21_prepare_native_conditioning", @executable)
    File.copy(@source_png, File.join(@qwen_model, "fixture.png"))
    File.copy(@source_png, File.join(@ideogram_bf16, "fixture.png"))
    executable("ideogram46-prepare-native-input", <<-'SH')
      #!/bin/sh
      set -eu
      mkdir -p "$2"
      : > "$2/input.safetensors"
      SH
    executable("qwen_image21_prepare_native_edit", <<-'SH')
      #!/bin/sh
      set -eu
      mkdir -p "$2"
      : > "$2/qwen_image21_conditioning.json"
      : > "$2/qwen_image21_conditioning.bin"
      SH
    executable("qwen_image21_generate_latents", <<-'SH')
      #!/bin/sh
      set -eu
      mkdir -p "$3"
      : > "$3/qwen_image21_latents.json"
      SH
    executable("qwen_image21_decode_latent", <<-'SH')
      #!/bin/sh
      set -eu
      cp "$1/fixture.png" "$3"
      SH
    executable("ideogram46-generate-latents", <<-'SH')
      #!/bin/sh
      set -eu
      mkdir -p "$3"
      : > "$3/latent.f32"
      SH
    executable("ideogram46_decode_latent", <<-'SH')
      #!/bin/sh
      set -eu
      cp "$1/fixture.png" "$3"
      SH
  end

  private def worker_pids(model_dir : String) : Array(Int64)
    path = File.join(model_dir, "worker-pids")
    File.exists?(path) ? File.read_lines(path).map(&.to_i64) : [] of Int64
  end

  private def copy_executable(name : String, source : String) : String
    path = File.join(@build_dir, name)
    File.copy(source, path)
    File.chmod(path, 0o755)
    path
  end

  private def executable(name : String, body : String) : String
    path = File.join(@build_dir, name)
    File.write(path, body)
    File.chmod(path, 0o755)
    path
  end
end

describe ML::QwenImage21::Studio::ResidentConditioning do
  it "reuses one process for same-model requests and reaps it in both model-switch directions" do
    fixture = ResidentConditioningFixture.new
    worker = ML::QwenImage21::Studio::ResidentConditioning.new(fixture.root)
    log = IO::Memory.new

    qwen_pid = worker.prepare("qwen-image21", fixture.executable, fixture.qwen_model,
      fixture.request("qwen-first"), log)
    worker.prepare("qwen-image21", fixture.executable, fixture.qwen_model,
      fixture.request("qwen-second"), log).should eq(qwen_pid)
    fixture.qwen_pids.should eq([qwen_pid])

    worker.switch_to("ideogram46")
    Process.exists?(qwen_pid).should be_false
    ideogram_pid = worker.prepare("ideogram46", fixture.executable, fixture.ideogram_model,
      fixture.request("ideogram-first"), log)
    fixture.ideogram_pids.should eq([ideogram_pid])

    worker.switch_to("qwen-image21")
    Process.exists?(ideogram_pid).should be_false
    next_qwen_pid = worker.prepare("qwen-image21", fixture.executable, fixture.qwen_model,
      fixture.request("qwen-after-switch"), log)
    next_qwen_pid.should_not eq(qwen_pid)
    fixture.qwen_pids.should eq([qwen_pid, next_qwen_pid])
    log.to_s.should contain("worker-log")

    worker.close
    Process.exists?(next_qwen_pid).should be_false
  ensure
    worker.try(&.close)
    FileUtils.rm_rf(fixture.root) if fixture
  end

  it "reaps a failed worker after EOF, malformed reply, or an incomplete bundle" do
    fixture = ResidentConditioningFixture.new
    worker = ML::QwenImage21::Studio::ResidentConditioning.new(fixture.root)
    log = IO::Memory.new
    failures = {"eof", "malformed", "incomplete"}

    failures.each do |mode|
      fixture.fail_next(fixture.qwen_model, mode)
      expect_raises(IO::Error) do
        worker.prepare("qwen-image21", fixture.executable, fixture.qwen_model,
          fixture.request("qwen-#{mode}"), log)
      end
      failed_pid = fixture.qwen_pids.last
      Process.exists?(failed_pid).should be_false
    end

    recovered_pid = worker.prepare("qwen-image21", fixture.executable, fixture.qwen_model,
      fixture.request("qwen-recovered"), log)
    fixture.qwen_pids.size.should eq(4)
    Process.exists?(recovered_pid).should be_true
    worker.close
    Process.exists?(recovered_pid).should be_false
  ensure
    worker.try(&.close)
    FileUtils.rm_rf(fixture.root) if fixture
  end
end

describe ML::QwenImage21::Studio::NativeBackend do
  it "reaps the Qwen worker on an Ideogram edit and falls back after worker failure" do
    fixture = ResidentConditioningFixture.new
    fixture.setup_backend_files
    worker_env = ENV["COGNI_IMAGE_STUDIO_RESIDENT_CONDITIONING"]?
    vae_env = ENV["QWEN_IMAGE21_STUDIO_RESIDENT_VAE"]?
    qwen_bin_env = ENV["QWEN_IMAGE21_BIN_DIR"]?
    ideogram_bin_env = ENV["IDEOGRAM46_BIN_DIR"]?
    ideogram_bf16_env = ENV["IDEOGRAM46_BF16_MODEL_DIR"]?
    ideogram_packed_env = ENV["IDEOGRAM46_PACKED_MODEL_DIR"]?
    edit_env = ENV["IDEOGRAM46_ENABLE_EDIT"]?
    launcher_env = ENV["IDEOGRAM46_NATIVE_LAUNCHER"]?
    backend : ML::QwenImage21::Studio::NativeBackend? = nil

    ENV["COGNI_IMAGE_STUDIO_RESIDENT_CONDITIONING"] = "1"
    ENV["QWEN_IMAGE21_STUDIO_RESIDENT_VAE"] = "0"
    ENV["QWEN_IMAGE21_BIN_DIR"] = fixture.build_dir
    ENV["IDEOGRAM46_BIN_DIR"] = fixture.build_dir
    ENV["IDEOGRAM46_BF16_MODEL_DIR"] = fixture.ideogram_bf16
    ENV["IDEOGRAM46_PACKED_MODEL_DIR"] = fixture.ideogram_packed
    ENV["IDEOGRAM46_ENABLE_EDIT"] = "1"
    ENV.delete("IDEOGRAM46_NATIVE_LAUNCHER")

    backend = ML::QwenImage21::Studio::NativeBackend.new(fixture.qwen_model, fixture.qwen_gguf)
    qwen_token = ML::QwenImage21::Studio::Store::JobToken.new("doc", "qwen-generate", nil, 0_i64,
      ML::QwenImage21::Studio::NativeBackend::QWEN_MODEL, "generate")
    qwen_input = ML::QwenImage21::Studio::JobInput.new(qwen_token, "fixture prompt", 1_i64, 2,
      256, 256, nil, nil, nil, "full")

    # A dead resident worker must be reaped, its partial output discarded, and
    # this job must complete through the launcher's one-shot conditioning path.
    fixture.fail_next(fixture.qwen_model, "eof")
    first_output_dir = File.join(fixture.root, "qwen-job", "output")
    qwen_output = backend.not_nil!.run(qwen_input, first_output_dir) { |_, _| }
    File.file?(qwen_output.path).should be_true
    qwen_pid = fixture.qwen_pids.last
    Process.exists?(qwen_pid).should be_false
    File.read(File.join(first_output_dir, "conditioning", "qwen_image21_conditioning.json")).should eq("")

    # A subsequent request can start a clean worker; switching model then reaps it.
    qwen_token = ML::QwenImage21::Studio::Store::JobToken.new("doc", "qwen-generate-2", nil, 0_i64,
      ML::QwenImage21::Studio::NativeBackend::QWEN_MODEL, "generate")
    qwen_input = ML::QwenImage21::Studio::JobInput.new(qwen_token, "fixture prompt", 1_i64, 2,
      256, 256, nil, nil, nil, "full")
    qwen_output = backend.not_nil!.run(qwen_input, File.join(fixture.root, "qwen-job-2", "output")) { |_, _| }
    File.file?(qwen_output.path).should be_true
    qwen_pid = fixture.qwen_pids.last
    Process.exists?(qwen_pid).should be_true

    ideogram_token = ML::QwenImage21::Studio::Store::JobToken.new("doc", "ideogram-edit", "revision", 0_i64,
      ML::QwenImage21::Studio::NativeBackend::IDEOGRAM_MODEL, "edit")
    ideogram_input = ML::QwenImage21::Studio::JobInput.new(ideogram_token, "fixture edit", 1_i64, 12,
      nil, nil, fixture.source_png, fixture.mask_png, nil, "full")
    ideogram_output = backend.not_nil!.run(ideogram_input,
      File.join(fixture.root, "ideogram-job", "output")) { |_, _| }
    File.file?(ideogram_output.path).should be_true
    Process.exists?(qwen_pid).should be_false
  ensure
    backend.try(&.close)
    ENV["COGNI_IMAGE_STUDIO_RESIDENT_CONDITIONING"] = worker_env
    ENV["QWEN_IMAGE21_STUDIO_RESIDENT_VAE"] = vae_env
    ENV["QWEN_IMAGE21_BIN_DIR"] = qwen_bin_env
    ENV["IDEOGRAM46_BIN_DIR"] = ideogram_bin_env
    ENV["IDEOGRAM46_BF16_MODEL_DIR"] = ideogram_bf16_env
    ENV["IDEOGRAM46_PACKED_MODEL_DIR"] = ideogram_packed_env
    ENV["IDEOGRAM46_ENABLE_EDIT"] = edit_env
    ENV["IDEOGRAM46_NATIVE_LAUNCHER"] = launcher_env
    FileUtils.rm_rf(fixture.root) if fixture
  end
end

describe ML::QwenImage21::ConditioningWorkerProtocol::CheckpointSnapshot do
  it "rejects an atomic same-size replacement with the original modification time" do
    root = File.tempname("qwen-conditioning-checkpoint-snapshot")
    path = File.join(root, "checkpoint.safetensors")
    replacement = "#{path}.replacement"
    FileUtils.mkdir_p(root)
    File.write(path, "original")
    original = File.info(path)
    snapshot = ML::QwenImage21::ConditioningWorkerProtocol::CheckpointSnapshot.new([path])

    File.write(replacement, "replaced")
    File.utime(Time.utc(2020, 1, 1), original.modification_time, replacement)
    File.rename(replacement, path)
    current = File.info(path)
    current.size.should eq(original.size)
    current.modification_time.should eq(original.modification_time)
    current.same_file?(original).should be_false

    expect_raises(IO::Error) { snapshot.validate! }
  ensure
    FileUtils.rm_rf(root) if root
  end
end
