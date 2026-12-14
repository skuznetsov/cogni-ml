require "./spec_helper"
require "file_utils"
require "../src/ml/models/qwen_image21/studio/store"
require "../src/ml/models/qwen_image21/studio/backend"

private class ResidentGenerationFixture
  getter root : String
  getter model : String
  getter vae_config : String
  getter vae_weights : String
  getter gguf : String
  getter build_dir : String
  getter ideogram_bf16 : String
  getter ideogram_packed : String
  getter ideogram_launcher : String

  def initialize
    @root = File.tempname("qwen-studio-resident-generation")
    @model = File.join(@root, "model")
    vae_dir = File.join(@model, "vae")
    @vae_config = File.join(vae_dir, "config.json")
    @vae_weights = File.join(vae_dir, "diffusion_pytorch_model.safetensors")
    @gguf = File.join(@root, "model.gguf")
    @build_dir = File.join(@root, "build")
    @ideogram_bf16 = File.join(@root, "ideogram-bf16")
    @ideogram_packed = File.join(@root, "ideogram-packed")
    @ideogram_launcher = File.join(@root, "ideogram-launcher")
    FileUtils.mkdir_p(vae_dir)
    FileUtils.mkdir_p(@build_dir)
    File.write(@vae_config, "{}")
    File.write(@vae_weights, "weights-a")
    File.touch(@gguf)
    ML::PNG.write(File.join(@model, "fixture.png"), Array(UInt8).new(256 * 256 * 4, 80_u8), 256, 256, alpha: true)

    executable("qwen_image21_prepare_native_conditioning", <<-'SH')
      #!/bin/sh
      set -eu
      mkdir -p "$2"
      printf '{}\n' > "$2/qwen_image21_conditioning.json"
      printf 'bundle\n' > "$2/qwen_image21_conditioning.bin"
      echo prepared >> "$1/prepare-runs"
      SH

    executable("qwen_image21_generate_latents", <<-'SH')
      #!/bin/sh
      set -eu
      if [ "${1-}" = "--worker" ]; then
        model_dir=$3
        echo "$$" >> "$model_dir/generation-pids"
        while IFS= read -r line; do
          echo "$line" >> "$model_dir/generation-requests"
          conditioning=$(printf '%s' "$line" | sed -n 's/.*"conditioning_path":"\([^"]*\)".*/\1/p')
          output_dir=$(printf '%s' "$line" | sed -n 's/.*"output_dir":"\([^"]*\)".*/\1/p')
          image=$(printf '%s' "$line" | sed -n 's/.*"image_path":"\([^"]*\)".*/\1/p')
          test -f "$conditioning"
          mode=ok
          if [ -f "$model_dir/worker-mode" ]; then
            mode=$(cat "$model_dir/worker-mode")
            rm "$model_dir/worker-mode"
          fi
          case "$mode" in
            eof)
              mkdir -p "$output_dir"
              echo partial-latents > "$output_dir/partial.bin"
              echo partial-image > "$image"
              echo worker-crashed >&2
              exit 17
              ;;
            malformed)
              echo 'generation_worker_reply={bad-json'
              continue
              ;;
            no-image)
              echo 'generation_worker_reply={"vae_cache_hit":false,"metal_bytes":2,"buffer_peak_bytes":4}'
              continue
              ;;
          esac
          if [ "${COGNI_IMAGE_DUMP_GPU_LATENTS:-0}" = "1" ]; then
            mkdir -p "$output_dir"
            dd if=/dev/zero of="$output_dir/qwen_image21_latents.bin" bs=65536 count=1 2>/dev/null
            cat > "$output_dir/qwen_image21_latents.json" <<'JSON'
      {"format":"qwen-image21-latents-v1","model_id":"Qwen/Qwen-Image-2.1","layout":"tokens_hwc","channels":64,"dtype":"float32-le","scaling":"diffusers_normalized","latent_height":16,"latent_width":16,"image_height":256,"image_width":256,"payload":"qwen_image21_latents.bin","payload_bytes":65536}
      JSON
          fi
          cp "$model_dir/fixture.png" "$image"
          echo denoising_step index=0 seconds=0.01
          echo studio_stage=decoding
          echo 'generation_worker_reply={"vae_cache_hit":false,"metal_bytes":2,"buffer_peak_bytes":4}'
        done
      else
        gguf=$1
        conditioning=$2
        output_dir=$3
        steps=$4
        if [ "${5-}" = "--gpu-resident-to-vae" ]; then
          model_dir=$6
          image=$7
          test -f "$conditioning"
          test -f "$(dirname "$conditioning")/qwen_image21_conditioning.bin"
          echo direct >> "$model_dir/direct-runs"
          job_dir=$(dirname "$(dirname "$image")")
          job_id=$(basename "$job_dir")
          cp "$job_dir/$job_id.log" "$model_dir/last-fallback-log" 2>/dev/null || true
          cp "$model_dir/fixture.png" "$image"
          echo studio_stage=decoding
          exit 0
        fi
        mkdir -p "$output_dir"
        printf '{}\n' > "$output_dir/qwen_image21_latents.json"
      fi
      SH

    executable("qwen_image21_decode_latent", "#!/bin/sh\nexit 0\n")
  end

  def pids : Array(Int64)
    path = File.join(@model, "generation-pids")
    File.exists?(path) ? File.read_lines(path).map(&.to_i64) : [] of Int64
  end

  def fail_next(mode : String) : Nil
    File.write(File.join(@model, "worker-mode"), mode)
  end

  def request(job_id : String) : ML::QwenImage21::Studio::JobInput
    token = ML::QwenImage21::Studio::Store::JobToken.new("doc", job_id, nil, 0_i64,
      "qwen-image21", "generate")
    ML::QwenImage21::Studio::JobInput.new(token, "fixture prompt", 1_i64, 2,
      256, 256, nil, nil, nil, "full")
  end

  def output_dir(job_id : String) : String
    File.join(@root, job_id, "output")
  end

  def setup_ideogram : Nil
    FileUtils.mkdir_p(@ideogram_bf16)
    FileUtils.mkdir_p(@ideogram_packed)
    ML::PNG.write(File.join(@ideogram_bf16, "fixture.png"), Array(UInt8).new(512 * 512 * 4, 90_u8), 512, 512, alpha: true)
    %w[ideogram46-prepare-native-input ideogram46-generate-latents ideogram46_decode_latent].each do |name|
      executable(name, "#!/bin/sh\nexit 0\n")
    end
    File.write(@ideogram_launcher, <<-SH)
      #!/bin/sh
      set -eu
      mkdir -p "$3"
      cp "#{@ideogram_bf16}/fixture.png" "$3/image.png"
      SH
    File.chmod(@ideogram_launcher, 0o755)
  end

  private def executable(name : String, body : String) : String
    path = File.join(@build_dir, name)
    File.write(path, body)
    File.chmod(path, 0o755)
    path
  end
end

private def with_resident_generation_env(&block : ->)
  names = %w[
    COGNI_IMAGE_GPU_RESIDENT_LATENTS QWEN_IMAGE21_STUDIO_RESIDENT_GENERATION
    COGNI_IMAGE_STUDIO_RESIDENT_CONDITIONING QWEN_IMAGE21_STUDIO_RESIDENT_VAE
    QWEN_IMAGE21_STUDIO_TIMING QWEN_IMAGE21_BIN_DIR COGNI_IMAGE_DUMP_GPU_LATENTS
    COGNI_IMAGE_DENOISE_STOP_AFTER COGNI_IMAGE_DENOISE_RESUME_FROM
    QWEN_IMAGE21_SOLVER QWEN_IMAGE21_LATENT_STATE_PRECISION QWEN_IMAGE21_PROFILE
    IDEOGRAM46_BIN_DIR IDEOGRAM46_BF16_MODEL_DIR IDEOGRAM46_PACKED_MODEL_DIR IDEOGRAM46_NATIVE_LAUNCHER
  ]
  previous = names.to_h { |name| {name, ENV[name]?} }
  ENV["COGNI_IMAGE_GPU_RESIDENT_LATENTS"] = "1"
  ENV["QWEN_IMAGE21_STUDIO_RESIDENT_GENERATION"] = "1"
  ENV["COGNI_IMAGE_STUDIO_RESIDENT_CONDITIONING"] = "0"
  ENV["QWEN_IMAGE21_STUDIO_RESIDENT_VAE"] = "0"
  ENV["QWEN_IMAGE21_STUDIO_TIMING"] = "1"
  ENV["QWEN_IMAGE21_SOLVER"] = "euler"
  ENV["QWEN_IMAGE21_LATENT_STATE_PRECISION"] = "float32"
  ENV.delete("QWEN_IMAGE21_PROFILE")
  ENV.delete("COGNI_IMAGE_DUMP_GPU_LATENTS")
  ENV["COGNI_IMAGE_DENOISE_STOP_AFTER"] = "stale-parent-value"
  ENV["COGNI_IMAGE_DENOISE_RESUME_FROM"] = "stale-parent-path"
  yield
ensure
  previous.try &.each do |name, value|
    if value
      ENV[name] = value
    else
      ENV.delete(name)
    end
  end
end

describe ML::QwenImage21::Studio::NativeBackend do
  it "reuses the worker without a latent dump and reloads replaced VAE or GGUF files" do
    with_resident_generation_env do
      fixture = ResidentGenerationFixture.new
      fixture.setup_ideogram
      ENV["QWEN_IMAGE21_BIN_DIR"] = fixture.build_dir
      ENV["IDEOGRAM46_BIN_DIR"] = fixture.build_dir
      ENV["IDEOGRAM46_BF16_MODEL_DIR"] = fixture.ideogram_bf16
      ENV["IDEOGRAM46_PACKED_MODEL_DIR"] = fixture.ideogram_packed
      ENV["IDEOGRAM46_NATIVE_LAUNCHER"] = fixture.ideogram_launcher
      backend = ML::QwenImage21::Studio::NativeBackend.new(fixture.model, fixture.gguf)

      first = backend.run(fixture.request("first"), fixture.output_dir("first")) { |_, _| }
      File.file?(first.path).should be_true
      File.exists?(File.join(fixture.output_dir("first"), "latents", "qwen_image21_latents.json")).should be_false
      first_pid = fixture.pids.last

      second = backend.run(fixture.request("second"), fixture.output_dir("second")) { |_, _| }
      File.file?(second.path).should be_true
      fixture.pids.should eq([first_pid])

      File.write(fixture.vae_weights, "weights-replaced")
      backend.run(fixture.request("third"), fixture.output_dir("third")) { |_, _| }
      fixture.pids.size.should eq(2)
      Process.exists?(first_pid).should be_false
      second_pid = fixture.pids.last

      File.write(fixture.gguf, "replacement gguf")
      backend.run(fixture.request("fourth"), fixture.output_dir("fourth")) { |_, _| }
      fixture.pids.size.should eq(3)
      Process.exists?(second_pid).should be_false

      active_pid = fixture.pids.last
      ENV["QWEN_IMAGE21_STUDIO_RESIDENT_GENERATION"] = "0"
      legacy = backend.run(fixture.request("legacy"), fixture.output_dir("legacy")) { |_, _| }
      File.file?(legacy.path).should be_true
      Process.exists?(active_pid).should be_false
      File.read_lines(File.join(fixture.model, "direct-runs")).size.should eq(1)

      ENV["QWEN_IMAGE21_STUDIO_RESIDENT_GENERATION"] = "1"
      backend.run(fixture.request("restarted"), fixture.output_dir("restarted")) { |_, _| }
      switched_pid = fixture.pids.last
      ideogram_token = ML::QwenImage21::Studio::Store::JobToken.new("doc", "ideogram", nil, 0_i64,
        "ideogram46", "generate")
      ideogram_input = ML::QwenImage21::Studio::JobInput.new(ideogram_token, "fixture", 2_i64, 12,
        512, 512, nil, nil, nil, "full")
      ideogram = backend.run(ideogram_input, fixture.output_dir("ideogram")) { |_, _| }
      ML::PNG.read_rgba(ideogram.path, max_side: 4096)[:width].should eq(512)
      Process.exists?(switched_pid).should be_false
      backend.close
      Process.exists?(fixture.pids.last).should be_false
    ensure
      backend.try(&.close)
      FileUtils.rm_rf(fixture.root) if fixture
    end
  end

  it "falls back once after worker EOF or malformed output and preserves prepared conditioning" do
    with_resident_generation_env do
      fixture = ResidentGenerationFixture.new
      ENV["QWEN_IMAGE21_BIN_DIR"] = fixture.build_dir
      backend = ML::QwenImage21::Studio::NativeBackend.new(fixture.model, fixture.gguf)

      {"eof", "malformed", "no-image"}.each do |mode|
        fixture.fail_next(mode)
        output_dir = fixture.output_dir(mode)
        output = backend.run(fixture.request(mode), output_dir) { |_, _| }
        raster = ML::PNG.read_rgba(output.path, max_side: 4096)
        {raster[:width], raster[:height]}.should eq({256, 256})
        File.exists?(File.join(output_dir, "latents")).should be_false
        File.file?(File.join(output_dir, "conditioning", "qwen_image21_conditioning.json")).should be_true
        log = File.read(File.join(fixture.model, "last-fallback-log"))
        log.should contain("generation_worker_fallback=true")
        log.should contain("generation_worker_failure=")
        log.should contain("studio_stage=denoising")
      end

      File.read_lines(File.join(fixture.model, "direct-runs")).size.should eq(3)
      fixture.pids.each { |pid| Process.exists?(pid).should be_false }
      backend.close
    ensure
      backend.try(&.close)
      FileUtils.rm_rf(fixture.root) if fixture
    end
  end

  it "validates the optional latent dump while keeping it out of the default route" do
    with_resident_generation_env do
      fixture = ResidentGenerationFixture.new
      ENV["QWEN_IMAGE21_BIN_DIR"] = fixture.build_dir
      ENV["COGNI_IMAGE_DUMP_GPU_LATENTS"] = "1"
      backend = ML::QwenImage21::Studio::NativeBackend.new(fixture.model, fixture.gguf)

      output = backend.run(fixture.request("dump"), fixture.output_dir("dump")) { |_, _| }
      File.file?(output.path).should be_true
      payload = File.join(fixture.output_dir("dump"), "latents", "qwen_image21_latents.bin")
      File.size(payload).should eq(65_536)
    ensure
      backend.try(&.close)
      FileUtils.rm_rf(fixture.root) if fixture
    end
  end
end
