require "./spec_helper"
require "file_utils"
require "../src/ml/models/qwen_image21/studio/store"
require "../src/ml/models/qwen_image21/studio/backend"

private class ResidentVaeFixture
  getter root : String
  getter model : String
  getter checkpoint : String
  getter gguf : String
  getter source : String
  getter decoder : String

  def initialize
    @root = File.tempname("qwen-studio-resident-vae")
    @model = File.join(@root, "model")
    @checkpoint = File.join(@model, "vae", "diffusion_pytorch_model.safetensors")
    @gguf = File.join(@root, "test.gguf")
    @source = File.join(@model, "fixture.png")
    FileUtils.mkdir_p(File.dirname(@checkpoint))
    File.touch(@gguf)
    File.touch(@checkpoint)
    File.touch(File.join(@model, "vae", "config.json"))
    ML::PNG.write(@source, Array(UInt8).new(256 * 256 * 4, 80_u8), 256, 256, alpha: true)

    %w[qwen_image21_prepare_native_conditioning qwen_image21_prepare_native_edit].each do |name|
      executable(name, "#!/bin/sh\nmkdir -p \"$2\"\n")
    end
    executable("qwen_image21_generate_latents", <<-'SH')
      #!/bin/sh
      set -eu
      echo denoise >> "$(dirname "$1")/calls"
      if [ "${5-}" = "--gpu-resident-to-vae" ]; then
        echo studio_stage=decoding
        cp "$6/fixture.png" "$7"
        exit 0
      fi
      mkdir -p "$3"
      touch "$3/qwen_image21_latents.json"
      SH
    @decoder = executable("qwen_image21_decode_latent", <<-'SH')
      #!/bin/sh
      set -eu
      if [ "$1" = "--worker" ]; then
        echo "$$" >> "$2/worker-pids"
        while IFS= read -r line; do
          output=${line#*\"output\":\"}
          output=${output%%\"*}
          if [ -f "$2/crash" ]; then
            rm "$2/crash"
            echo partial > "$output"
            echo discarded-diagnostic >&2
            /usr/bin/awk 'BEGIN { for (i=0; i<16384; ++i) printf "x"; printf "\n" }' >&2
            echo last-decoder-diagnostic >&2
            exit 17
          fi
          if [ -f "$2/drop-reply" ]; then
            rm "$2/drop-reply"
            echo '{}'  # The worker stays alive after this invalid reply.
            continue
          fi
          if [ -f "$2/close-output" ]; then
            rm "$2/close-output"
            exec 1>&-
            continue
          fi
          case "$line" in
            *\"conditioning_dir\":*) echo edit >> "$2/routes" ;;
            *) echo generate >> "$2/routes" ;;
          esac
          cp "$2/fixture.png" "$output"
          echo '{"cache_hit":true,"load_ms":0,"decode_ms":1,"png_ms":1,"cleanup_ms":1,"metal_bytes":2,"buffer_peak_bytes":4}'
        done
      else
        if [ -e "$3" ]; then exit 18; fi
        echo fallback >> "$1/routes"
        cp "$(dirname "$3").log" "$(dirname "$3").captured-log"
        cp "$1/fixture.png" "$3"
      fi
      SH
  end

  def worker_pids : Array(Int64)
    File.read_lines(File.join(@model, "worker-pids")).map(&.to_i64)
  end

  private def executable(name : String, body : String) : String
    path = File.join(@root, name)
    File.write(path, body)
    File.chmod(path, 0o755)
    path
  end
end

describe ML::QwenImage21::Studio::NativeBackend do
  it "reuses one worker for generation and editing, recovers once from a partial decode, and reloads changed weights" do
    fixture = ResidentVaeFixture.new
    prior_bin = ENV["QWEN_IMAGE21_BIN_DIR"]?
    prior_worker = ENV["QWEN_IMAGE21_STUDIO_RESIDENT_VAE"]?
    prior_gpu_latents = ENV["COGNI_IMAGE_GPU_RESIDENT_LATENTS"]?
    ENV["QWEN_IMAGE21_BIN_DIR"] = fixture.root
    ENV["QWEN_IMAGE21_STUDIO_RESIDENT_VAE"] = "1"
    ENV.delete("COGNI_IMAGE_GPU_RESIDENT_LATENTS")
    backend = ML::QwenImage21::Studio::NativeBackend.new(fixture.model, fixture.gguf)
    run = ->(id : String, edit : Bool) do
      token = ML::QwenImage21::Studio::Store::JobToken.new("doc", id, nil, 0_i64,
        "qwen-image21", edit ? "edit" : "generate")
      input = ML::QwenImage21::Studio::JobInput.new(token, "fixture", 1_i64, 2, 256, 256,
        edit ? fixture.source : nil, edit ? fixture.source : nil, nil, "full")
      output = backend.run(input, File.join(fixture.root, id)) { |_, _| }
      File.read(output.path).should eq(File.read(fixture.source))
    end

    run.call("first", false)
    run.call("edit", true)
    fixture.worker_pids.size.should eq(1)
    File.touch(File.join(fixture.model, "crash"))
    run.call("recovered", false)
    fixture.worker_pids.size.should eq(1)
    Process.exists?(fixture.worker_pids.first).should be_false
    crash_log = File.read(File.join(fixture.root, "recovered.captured-log"))
    crash_log.should contain("vae_worker_fallback=true")
    crash_log.should contain("vae_worker_failure=eof")
    crash_log.should contain("vae_worker_exit_code=17")
    crash_log.should contain("vae_worker_kill_sent=false")
    crash_log.should contain("last-decoder-diagnostic")
    crash_log.should_not contain("discarded-diagnostic")

    run.call("restarted", false)
    fixture.worker_pids.size.should eq(2)
    File.write(fixture.checkpoint, "new checkpoint")
    run.call("new-checkpoint", false)
    fixture.worker_pids.size.should eq(3)
    Process.exists?(fixture.worker_pids[1]).should be_false
    File.touch(File.join(fixture.model, "drop-reply"))
    run.call("invalid-reply", false)
    invalid_log = File.read(File.join(fixture.root, "invalid-reply.captured-log"))
    invalid_log.should contain("vae_worker_fallback=true")
    invalid_log.should contain("vae_worker_failure=reply")
    invalid_log.should contain("vae_worker_exit_signal=KILL")
    invalid_log.should contain("vae_worker_kill_sent=true")
    Process.exists?(fixture.worker_pids.last).should be_false

    run.call("after-invalid-reply", false)
    fixture.worker_pids.size.should eq(4)
    File.touch(File.join(fixture.model, "close-output"))
    run.call("closed-output", false)
    closed_log = File.read(File.join(fixture.root, "closed-output.captured-log"))
    closed_log.should contain("vae_worker_failure=eof")
    closed_log.should contain("vae_worker_exit_signal=KILL")
    closed_log.should contain("vae_worker_kill_sent=true")
    Process.exists?(fixture.worker_pids.last).should be_false

    run.call("after-closed-output", false)
    fixture.worker_pids.size.should eq(5)
    File.read_lines(File.join(fixture.model, "routes")).should eq(%w[generate edit fallback generate generate fallback generate fallback generate])
    File.read_lines(File.join(fixture.root, "calls")).size.should eq(9)

    ENV["COGNI_IMAGE_GPU_RESIDENT_LATENTS"] = "1"
    run.call("gpu-resident", false)
    File.exists?(File.join(fixture.root, "gpu-resident", "latents", "qwen_image21_latents.json")).should be_false
    fixture.worker_pids.size.should eq(5)
    Process.exists?(fixture.worker_pids.last).should be_false

    run.call("edit-after-direct", true)
    fixture.worker_pids.size.should eq(6)
    backend.close
    Process.exists?(fixture.worker_pids.last).should be_false
  ensure
    backend.try(&.close)
    ENV["QWEN_IMAGE21_BIN_DIR"] = prior_bin
    ENV["QWEN_IMAGE21_STUDIO_RESIDENT_VAE"] = prior_worker
    ENV["COGNI_IMAGE_GPU_RESIDENT_LATENTS"] = prior_gpu_latents
    FileUtils.rm_rf(fixture.root) if fixture
  end
end
