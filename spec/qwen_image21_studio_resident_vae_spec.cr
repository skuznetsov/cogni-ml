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
            exit 17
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
    ENV["QWEN_IMAGE21_BIN_DIR"] = fixture.root
    ENV["QWEN_IMAGE21_STUDIO_RESIDENT_VAE"] = "1"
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

    run.call("restarted", false)
    fixture.worker_pids.size.should eq(2)
    File.write(fixture.checkpoint, "new checkpoint")
    run.call("new-checkpoint", false)
    fixture.worker_pids.size.should eq(3)
    Process.exists?(fixture.worker_pids[1]).should be_false
    File.read_lines(File.join(fixture.model, "routes")).should eq(%w[generate edit fallback generate generate])
    File.read_lines(File.join(fixture.root, "calls")).size.should eq(5)

    backend.close
    Process.exists?(fixture.worker_pids.last).should be_false
  ensure
    backend.try(&.close)
    ENV["QWEN_IMAGE21_BIN_DIR"] = prior_bin
    ENV["QWEN_IMAGE21_STUDIO_RESIDENT_VAE"] = prior_worker
    FileUtils.rm_rf(fixture.root) if fixture
  end
end
