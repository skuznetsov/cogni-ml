require "./support/qwen_image21_arm_fixture"
require "./spec_helper"
require "base64"
require "http/client"
require "file_utils"
require "../src/ml/core/png"
require "../src/ml/models/qwen_image21/studio/server"

private class QwenImage21StudioHTTPServer
  getter base : String
  @app : ML::QwenImage21::Studio::App
  @server : HTTP::Server
  @store : ML::QwenImage21::Studio::Store
  @root : String
  @environment : Hash(String, String?)
  getter root : String

  def initialize(fail_launcher : Bool = false, sam3 : String? = nil, ideogram_edit : Bool = false,
                 enhancer : Bool = false, memory : Bool = false, cutout : Bool = false)
    @root = File.tempname("qwen-image21-studio-http")
    FileUtils.mkdir_p(@root)
    bf16 = File.join(@root, "bf16")
    packed = File.join(@root, "packed")
    bin = File.join(@root, "bin")
    FileUtils.mkdir_p(bf16)
    FileUtils.mkdir_p(packed)
    FileUtils.mkdir_p(bin)
    %w[ideogram46-prepare-native-input ideogram46-generate-latents ideogram46_decode_latent].each do |name|
      path = File.join(bin, name)
      File.write(path, "#!/bin/sh\nexit 0\n")
      File.chmod(path, 0o755)
    end

    template = File.join(@root, "template.png")
    ML::PNG.write(template, Array(UInt8).new(512 * 512 * 4, 96_u8), 512, 512, alpha: true)
    launcher = File.join(@root, "fake-ideogram.sh")
    if fail_launcher
      File.write(launcher, "#!/bin/sh\nprintf '%s\\n' 'fatal prompt=local scheduler fixture path=#{@root}' >&2\nexit 2\n")
    else
      File.write(launcher, <<-SH)
        #!/bin/sh
        set -eu
        if [ "${1:-}" = "--prepared-conditioning" ]; then
          shift
          test "$(cat "$3/conditioning/input.safetensors")" = "original fixture"
          test "$(cat "$COGNI_IMAGE_DENOISE_RESUME_FROM/checkpoint.f32")" = "step six fixture"
          test -s "$COGNI_IMAGE_DENOISE_RESUME_FROM/checkpoint.json"
          test "$6" = 17
          test "$7" = "preview fixture"
          if [ ! -f "$QWEN_STUDIO_SMOKE_PNG.no-resume-marker" ]; then
            echo denoise_resume_completed_steps=6
          fi
          echo step=7 seconds=0.1
          cp "$QWEN_STUDIO_SMOKE_PNG" "$3/image.png"
          exit 0
        fi
        if [ "${1:-}" = "--edit" ]; then
          if [ -f "$QWEN_STUDIO_SMOKE_PNG.reference" ]; then
            test "$4" = "--edit-reference-image"
            cmp "$5" "$QWEN_STUDIO_SMOKE_PNG.reference"
            if [ -f "$QWEN_STUDIO_SMOKE_PNG.reference-next" ]; then
              test "$6" = "--edit-reference-image"
              cmp "$7" "$QWEN_STUDIO_SMOKE_PNG.reference-next"
              shift 2
            fi
            test "$6" = "--context-window"
            test "$7" = "auto"
            shift 4
          fi
          out="$7"
          mkdir -p "$out"
          cp "$QWEN_STUDIO_SMOKE_PNG" "$out/image.png"
          exit 0
        fi
        mkdir -p "$3"
        if [ "${COGNI_IMAGE_DENOISE_STOP_AFTER:-}" = 6 ]; then
          mkdir -p "$3/conditioning" "$3/latents"
          printf '%s' 'original fixture' > "$3/conditioning/input.safetensors"
          printf '%s' 'step six fixture' > "$3/latents/checkpoint.f32"
          printf '%s' '{"next_step":6}' > "$3/latents/checkpoint.json"
        fi
        printf 'prompt=%s\\n' "$7"
        echo studio_stage=conditioning
        echo studio_stage=denoising
        echo step=1 seconds=0.1
        sleep 1.5
        echo studio_stage=decoding
        if [ "$4:$5" = 1024:1024 ]; then
          printf '%s %s %s\n' "$4" "$5" "$8" > "$QWEN_STUDIO_SMOKE_PNG.args"
          cp "$QWEN_STUDIO_SMOKE_PNG.1024" "$3/image.png"
        else
          cp "$QWEN_STUDIO_SMOKE_PNG" "$3/image.png"
        fi
        SH
    end
    File.chmod(launcher, 0o755)

    sam3_executable = File.join(bin, "sam3-click")
    sam3_model = File.join(@root, "sam3-test-bundle")
    if sam3
      FileUtils.mkdir_p(sam3_model)
      %w[model.safetensors vocab.json merges.txt].each do |file|
        File.touch(File.join(sam3_model, file))
      end
      ML::PNG.write_gray8(File.join(sam3_model, "mask.png"), Bytes[0, 255, 255, 0, 0, 0], 3, 2)
      File.write(sam3_executable, <<-SH)
        #!/bin/sh
        set -eu
        if [ "$5" != "--point" ] || [ "$6" != "+1,0" ] || [ "$7" != "--point" ] || [ "$8" != "-2,1" ]; then
          exit 11
        fi
        #{sam3 == "invalid" ? "cp \"$4\" \"${10}\"" : "cp \"$2/mask.png\" \"${10}\""}
        SH
      File.chmod(sam3_executable, 0o755)
    end

    if enhancer
      worker = File.join(bin, "qwen4_scene_prompt")
      File.write(worker, <<-'SH')
        #!/bin/sh
        set -eu
        test "$#" = 2
        cat > "$1.tmp"
        mv "$1.tmp" "$1.request"
        i=0
        until test -f "$1.continue"; do
          i=$((i + 1))
          test "$i" -le 500 || exit 1
          sleep 0.01
        done
        if test -f "$1.signal"; then kill -TERM "$$"; fi
        if test -f "$1.fail"; then exit 1; fi
        printf '%s' '{"prompt":"Evening light in the courtyard."}'
        SH
      File.chmod(worker, 0o755)
      File.touch(File.join(@root, "qwen4.gguf"))
      File.touch(File.join(@root, "ple.gguf"))
    end
    @environment = {} of String => String?
    {
      "QWEN_IMAGE21_BIN_DIR"           => bin,
      "COGNI_IMAGE_STUDIO_QWEN4_MODEL" => enhancer ? File.join(@root, "qwen4.gguf") : nil,
      "COGNI_IMAGE_STUDIO_QWEN4_PLE"   => enhancer ? File.join(@root, "ple.gguf") : nil,
      "IDEOGRAM46_BF16_MODEL_DIR"      => bf16,
      "IDEOGRAM46_PACKED_MODEL_DIR"    => packed,
      "IDEOGRAM46_BIN_DIR"             => bin,
      "IDEOGRAM46_NATIVE_LAUNCHER"     => launcher,
      "IDEOGRAM46_ENABLE_EDIT"         => ideogram_edit ? "1" : nil,
      "QWEN_STUDIO_SMOKE_PNG"          => template,
      "SAM3_CLICK_BIN"                 => sam3 ? sam3_executable : nil,
      "SAM3_MODEL_BUNDLE"              => sam3 ? sam3_model : nil,
    }.each do |key, value|
      @environment[key] = ENV[key]?
      if value
        ENV[key] = value
      else
        ENV.delete(key)
      end
    end

    @store = ML::QwenImage21::Studio::Store.new(File.join(@root, "data"))
    backend = ML::QwenImage21::Studio::NativeBackend.new("/missing/qwen-model", "/missing/qwen.gguf")
    app = nil.as(ML::QwenImage21::Studio::App?)
    @server = HTTP::Server.new { |context| app.not_nil!.call(context) }
    address = @server.bind_unused_port("127.0.0.1")
    @base = "http://127.0.0.1:#{address.port}"
    if memory
      %w[qwen ideogram].each do |codec|
        folder = File.join(@root, codec)
        Dir.mkdir(folder)
        stride = codec == "qwen" ? 256 : 512
        if cutout
          %w[ninja-cutout box-cutout shutter slate sand].each do |asset|
            grid = asset.in?({"slate", "sand"}) ? 32 : 12
            File.write(File.join(folder, "#{asset}.f32"), Bytes.new(grid * grid * stride, 2_u8))
            preview = Array(UInt8).new(grid * grid * 256 * 4, 255_u8)
            ArmFixture.apply(preview) if asset == "ninja-cutout"
            ML::PNG.write(File.join(folder, "#{asset}.png"), preview, grid * 16, grid * 16, alpha: true)
          end
        end
        %w[ninja box background].each_with_index do |id, idx|
          grid = id == "background" ? 32 : 12
          File.write(File.join(folder, "#{id}.f32"), Bytes.new(grid * grid * stride, idx.to_u8))
          if grid == 12
            File.write(File.join(folder, "#{id}-context.f32"), Bytes.new(400 * stride, (idx + 4).to_u8))
          end
          ML::PNG.write(File.join(folder, "#{id}.png"), Array(UInt8).new(grid * grid * 16 * 16 * 3, 96_u8), grid * 16, grid * 16)
        end
      end
    end
    @app = app = ML::QwenImage21::Studio::App.new(@store, backend, address.port, scene_adapter_dir: nil, scene_memory_dir: memory ? @root : nil)
    spawn { @server.listen }
  end

  def request(method : String, path : String, body : String = "", type : String = "application/json") : HTTP::Client::Response
    headers = HTTP::Headers{
      "Origin"       => @base,
      "Content-Type" => type,
    }
    HTTP::Client.exec(method, @base + path, headers, body)
  end

  def upload_segmentation_fixture : JSON::Any
    png = File.join(@root, "segmentation-source.png")
    ML::PNG.write(png, Array(UInt8).new(24, 32_u8), 3, 2, alpha: true)
    response = request("POST", "/api/documents", File.read(png), "image/png")
    response.status_code.should eq(201)
    JSON.parse(response.body)
  end

  def upload_edit_fixture : JSON::Any
    png = File.join(@root, "edit-source.png")
    pixels = Bytes.new(512 * 512 * 4, 96_u8)
    (512 * 512).times { |pixel| pixels[pixel * 4 + 3] = 255_u8 }
    ML::PNG.write(png, pixels.to_a, 512, 512, alpha: true)
    response = request("POST", "/api/documents", File.read(png), "image/png")
    response.status_code.should eq(201)
    JSON.parse(response.body)
  end

  def encoded_edit_mask : String
    path = File.join(@root, "edit-mask.png")
    pixels = Bytes.new(512 * 512, 0_u8)
    pixels[0] = 255_u8
    pixels[1] = 128_u8
    ML::PNG.write_gray8(path, pixels, 512, 512)
    Base64.encode(File.read(path).to_slice)
  end

  def wait_for_job(document_id : String) : JSON::Any
    state = nil.as(JSON::Any?)
    1000.times do
      state = JSON.parse(request("GET", "/api/documents/#{document_id}").body)
      break if state.not_nil!["job"]["status"].as_s != "running"
      sleep 10.milliseconds
    end
    state.not_nil!
  end

  def close : Nil
    @app.close
    @server.close
    FileUtils.rm_rf(@root)
    @environment.each do |key, value|
      if value
        ENV[key] = value
      else
        ENV.delete(key)
      end
    end
  end
end

describe ML::QwenImage21::Studio::App do
  it "serves isolated scene previews and validates scene input before projection" do
    server = QwenImage21StudioHTTPServer.new
    server.request("GET", "/scene-lab").body.should contain("scene-canvas")
    %w[js css].each do |ext|
      server.request("GET", "/qwen_image21_studio/scene_lab.#{ext}").status_code.should eq(200)
    end
    pose = {x: 52, y: 88, z: 78, azimuth: 12, elevation: 45.0}
    path = "/api/scene-lab/preview"
    response = server.request("POST", path, pose.to_json)
    response.status_code.should eq(200)
    response.headers["Content-Type"].should eq("application/octet-stream")
    response.headers["X-Scene-Ms"].to_f.should be >= 0
    response.headers["X-Scene-Decoders"].should eq("")
    response.headers["X-Scene-Objects"].should eq("2")
    response.headers["X-Scene-Memory"]?.should be_nil
    server.request("GET", "/api/scene-lab/memory/qwen/ninja.f32").status_code.should eq(503)
    response.body.bytesize.should eq(512 * 512 * 4)
    expected = ML::QwenImage21::Studio::SceneGraph.new.rgba(512)
    response.body.to_slice.should eq(Bytes.new(expected.to_unsafe, expected.size))
    server.request("POST", path, "{}").status_code.should eq(400)
    server.request("POST", path, pose.merge(z: 20).to_json).status_code.should eq(400)
    server.request("POST", path, pose.merge(x: "52").to_json).status_code.should eq(400)
    server.request("POST", path, pose.merge(extra: 0).to_json).status_code.should eq(400)
    server.request("POST", path, " " * 1025 + pose.to_json).status_code.should eq(400)
    server.request("POST", path, pose.to_json, "text/plain").status_code.should eq(400)
    foreign = HTTP::Client.exec("POST", server.base + path,
      HTTP::Headers{"Origin" => "http://example.com", "Content-Type" => "application/json"}, pose.to_json)
    foreign.status_code.should eq(403)
    server.request("POST", "/api/scene-lab/latent/other", pose.to_json).status_code.should eq(404)
    server.request("POST", "/api/scene-lab/latent/qwen", pose.to_json).status_code.should eq(503)
    server.request("POST", "/api/scene-lab/decode/qwen", pose.to_json).status_code.should eq(503)
    server.request("POST", "/api/scene-lab/decode/ideogram", "{}").status_code.should eq(400)
    server.request("POST", "/api/scene-lab/decode/other", pose.to_json).status_code.should eq(404)
  ensure
    server.try(&.close)
  end

  it "exposes only configured observations and bounded poses, independent of document state" do
    server = QwenImage21StudioHTTPServer.new(memory: true)
    server.request("GET", "/scene-lab/memory").body.should contain("memory-canvas")
    %w[js css].each do |ext|
      server.request("GET", "/qwen_image21_studio/scene_memory.#{ext}").status_code.should eq(200)
    end
    base = "/api/scene-lab/memory"
    pose = {ninja: {x: 1, y: 2, z: 1}, box: {x: 1, y: 2, z: 2}}
    server.request("GET", "#{base}/qwen/ninja.f32").body.bytesize.should eq(144 * 256)
    server.request("GET", "#{base}/ideogram/ninja-context.f32").body.bytesize.should eq(400 * 512)
    server.request("GET", "#{base}/qwen/background.png").headers["Content-Type"].should eq("image/png")
    server.request("GET", "#{base}/qwen/background.png").headers["X-Scene-Cutout"]?.should be_nil
    server.request("GET", "#{base}/qwen/slate.png").status_code.should eq(503)
    server.request("POST", "#{base}/qwen/cutout-latent", pose.to_json).status_code.should eq(503)
    server.request("GET", "#{base}/qwen/unknown.f32").status_code.should eq(404)
    server.request("GET", "#{base}/other/ninja.f32").status_code.should eq(404)
    projected = server.request("POST", "#{base}/qwen/latent", pose.to_json)
    projected.status_code.should eq(200)
    projected.body.bytesize.should eq(1024 * 256)
    projected.body.to_slice[65 * 256].should eq(5)
    server.request("POST", "#{base}/qwen/raw-latent", pose.to_json).body.to_slice[65 * 256].should eq(1)
    server.request("POST", "#{base}/qwen/latent", pose.merge(path: "invalid").to_json).status_code.should eq(400)
    server.request("POST", "#{base}/qwen/decode", pose.to_json, "text/plain").status_code.should eq(400)
    server.request("POST", "#{base}/ideogram/latent", " " * 1025 + pose.to_json).status_code.should eq(400)
    server.request("POST", "#{base}/qwen/latent", "{}").status_code.should eq(400)
    foreign = HTTP::Client.exec("GET", server.base + "#{base}/qwen/box.png", HTTP::Headers{"Origin" => "http://example.com"})
    foreign.status_code.should eq(403)
  ensure
    server.try(&.close)
  end

  it "negotiates layered scenes and rejects unregistered plates before a GPU call" do
    server = QwenImage21StudioHTTPServer.new(memory: true, cutout: true)
    pose = {ninja: {x: 2, y: 3, z: 1}, box: {x: 17, y: 4, z: 2}, background: "slate", cover: "box"}
    {"qwen" => 64, "ideogram" => 128}.each do |codec, channels|
      base = "/api/scene-lab/memory/#{codec}"
      server.request("GET", "#{base}/background.png").headers["X-Scene-Affine"].should eq("1")
      headers = server.request("GET", "#{base}/background.png").headers
      headers["X-Scene-Arm"].should eq("1")
      rig = JSON.parse(headers["X-Scene-Arm-Rig"])
      rig["elbow"]["x"].as_f.should be_close(118, 4)
      rig["palm"]["x"].as_f.should be > rig["elbow"]["x"].as_f
      supplied = pose.merge(ninja: pose[:ninja].merge(elbow: {x: 10, y: 20}))
      server.request("POST", "#{base}/cutout-latent", supplied.to_json).status_code.should eq(400)
      raised = pose.merge(ninja: pose[:ninja].merge(bend: -45))
      server.request("POST", "#{base}/cutout-latent", raised.to_json).body.byte_slice(0, 4).should eq("SLM2")
      bad_arm = pose.merge(box: pose[:box].merge(bend: 10))
      server.request("POST", "#{base}/cutout-decode", bad_arm.to_json).status_code.should eq(400)
      transformed = pose.merge(ninja: {x: 1.25, y: 3, z: 2, scale: 1.25, angle: -45})
      affine = server.request("POST", "#{base}/cutout-latent", transformed.to_json)
      affine.status_code.should eq(200)
      affine.body.byte_slice(0, 4).should eq("SLM2")
      server.request("POST", "#{base}/plate-decode", transformed.merge(cover: "none").to_json).status_code.should eq(400)
      server.request("GET", "#{base}/background.png").headers["X-Scene-Cutout"].should eq("1")
      server.request("GET", "#{base}/sand.f32").body.bytesize.should eq(1024 * channels * 4)
      server.request("GET", "#{base}/ninja-cutout.png").headers["Content-Type"].should eq("image/png")
      server.request("GET", "#{base}/unknown.png").status_code.should eq(404)
      packet = server.request("POST", "#{base}/cutout-latent", pose.to_json)
      packet.status_code.should eq(200)
      layer = ML::QwenImage21::Studio::SceneCutout::Packet.new(packet.body.to_slice, channels)
      layer.layer(1).first.should eq(2)
      layer.layer(2).all?(&.zero?).should be_true
      layer.layer(3).first.should eq(2)
      server.request("POST", "#{base}/cutout-decode", pose.merge(background: "../path").to_json).status_code.should eq(400)
      server.request("POST", "#{base}/plate-decode", pose.to_json).status_code.should eq(400)
      server.request("POST", "#{base}/cutout-latent", pose.merge(other: 1).to_json).status_code.should eq(400)
    end
  ensure
    server.try(&.close)
  end

  it "renders independent poses and rejects ambiguous object graphs before dispatch" do
    server = QwenImage21StudioHTTPServer.new
    path = "/api/scene-lab/preview"
    jade = {id: "jade", x: 96, y: 96, z: 84, angle: 0}
    amber = {id: "amber", x: 96, y: 96, z: 50, angle: 0}
    pose = {objects: [jade, amber], azimuth: 0, elevation: 55}
    preview = server.request("POST", path, pose.to_json)
    preview.status_code.should eq(200)
    preview.headers["X-Scene-Objects"].should eq("2")
    preview.headers["X-Scene-Codecs"].should eq("")
    preview.body.bytesize.should eq(512 * 512 * 4)
    server.request("POST", path, pose.merge(objects: [amber, jade]).to_json).body.should eq(preview.body)
    server.request("POST", path, pose.merge(objects: [jade, amber.merge(z: 105)]).to_json).body.should_not eq(preview.body)
    server.request("POST", "/api/scene-lab/latent/qwen", pose.to_json).status_code.should eq(503)
    [pose.merge(objects: [] of String), pose.merge(objects: [jade, jade]),
     pose.merge(objects: [amber.merge(angle: 181)]), pose.merge(objects: [jade.merge(id: "other")]),
     pose.merge(objects: [jade.merge(x: "12")]), pose.merge(objects: [jade.merge(extra: 1)]),
     pose.merge(objects: [jade.merge(z: 39)]), pose.merge(objects: [jade.merge(x: 23)]),
     pose.merge(active: "jade"), pose.merge(objects: [1]), pose.merge(objects: [jade, amber, amber, amber]),
     pose.merge(objects: [{id: "jade", x: 52}])].each do |invalid|
      server.request("POST", path, invalid.to_json).status_code.should eq(400)
    end
  ensure
    server.try(&.close)
  end

  it "validates and publishes a PNG drag against the current revision and epoch" do
    server = QwenImage21StudioHTTPServer.new
    document = server.upload_segmentation_fixture
    path = "/api/documents/#{document["id"].as_s}/drag"
    revision = document["revision"].as_s
    epoch = document["epoch"].as_i64
    query = "?revision=#{revision}&epoch=#{epoch}"
    png = File.read(File.join(server.root, "segmentation-source.png"))
    server.request("POST", path + query, png).status_code.should eq(400)
    server.request("POST", path, png, "image/png").status_code.should eq(400)
    server.request("POST", path + query, "invalid PNG", "image/png").status_code.should eq(400)
    server.request("POST", path + query, png[0, 10], "image/png").status_code.should eq(400)
    server.request("POST", path + query + "&epoch=0", png, "image/png").status_code.should eq(400)
    server.request("POST", path + "?revision=#{revision}&epoch=-1", png, "image/png").status_code.should eq(400)
    server.request("POST", path + "?revision=#{revision}&epoch=#{epoch + 1}", png, "image/png").status_code.should eq(409)
    other = File.join(server.root, "wrong-size.png")
    ML::PNG.write(other, Array(UInt8).new(4 * 4 * 4, 1_u8), 4, 4, alpha: true)
    server.request("POST", path + query, File.read(other), "image/png").status_code.should eq(400)
    foreign = HTTP::Client.exec("POST", server.base + path + query,
      HTTP::Headers{"Origin" => "http://example.com", "Content-Type" => "image/png"}, png)
    foreign.status_code.should eq(403)
    response = server.request("POST", path + query, png, "image/png")
    response.status_code.should eq(200)
    dragged = JSON.parse(response.body)
    dragged["revision"].as_s.should_not eq(revision)
    dragged["epoch"].as_i64.should eq(epoch + 1)
    dragged["can_undo"].as_bool.should be_true
    server.request("GET", dragged["image_url"].as_s).body.should eq(png)
    server.request("POST", path + query, png, "image/png").status_code.should eq(409)
    undone = server.request("POST", "/api/documents/#{document["id"].as_s}/undo",
      {revision: dragged["revision"].as_s}.to_json)
    undone.status_code.should eq(200)
    server.request("POST", path + query, png, "image/png").status_code.should eq(409)
    %w[drag_warp.js drag_tool.js].each do |asset|
      server.request("GET", "/qwen_image21_studio/#{asset}").status_code.should eq(200)
    end
  ensure
    server.try(&.close)
  end

  it "keeps prompt enhancement optional and validates the requested image geometry" do
    server = QwenImage21StudioHTTPServer.new
    path = "/api/enhance-prompt"
    status = JSON.parse(server.request("GET", "/api/status").body)
    status["prompt_enhancer"]["available"].as_bool.should be_false
    input = {model: "ideogram46", prompt: "courtyard", width: 512, height: 512}
    server.request("POST", path, input.to_json).status_code.should eq(503)
    server.request("POST", path, input.merge(width: 320).to_json).status_code.should eq(400)
    server.request("POST", path, input.merge(model: "other").to_json).status_code.should eq(400)
    server.request("POST", path, input.merge(prompt: " ").to_json).status_code.should eq(400)
  ensure
    server.try(&.close)
  end

  it "serializes local Qwen 4 previews with image jobs and releases the slot on failure" do
    server = QwenImage21StudioHTTPServer.new(enhancer: true)
    path = "/api/enhance-prompt"
    status = JSON.parse(server.request("GET", "/api/status").body)
    status["prompt_enhancer"]["available"].as_bool.should be_true
    input = {model: "qwen-image21", prompt: "двор вечером", width: 768, height: 512}
    ready = Channel(HTTP::Client::Response).new(1)
    spawn { ready.send(server.request("POST", path, input.to_json)) }
    handoff = File.join(server.root, "qwen4.gguf.request")
    200.times do
      break if File.exists?(handoff)
      sleep 5.milliseconds
    end
    JSON.parse(File.read(handoff)).should eq(JSON.parse(input.to_json))
    server.request("POST", path, input.to_json).status_code.should eq(409)
    generation = input.merge(model: "ideogram46", width: 512, steps: 12, seed: 7)
    server.request("POST", "/api/generations", generation.to_json).status_code.should eq(409)
    File.touch(File.join(server.root, "qwen4.gguf.continue"))
    result = ready.receive
    result.status_code.should eq(200)
    JSON.parse(result.body)["prompt"].as_s.should eq("Evening light in the courtyard.")
    File.touch(File.join(server.root, "qwen4.gguf.fail"))
    server.request("POST", path, generation.to_json).status_code.should eq(503)
    File.touch(File.join(server.root, "qwen4.gguf.signal"))
    server.request("POST", path, generation.to_json).status_code.should eq(503)
    JSON.parse(server.request("GET", "/api/status").body)["active_job"].as_bool.should be_false
    Dir.children(File.join(server.root, "data", "documents")).should be_empty
  ensure
    server.try(&.close)
  end

  it "advertises tokenizer preview capability and rejects stale or malformed preview inputs" do
    server = QwenImage21StudioHTTPServer.new
    status = JSON.parse(server.request("GET", "/api/status").body)
    qwen = status["models"].as_a.find { |model| model["id"].as_s == "qwen-image21" }.not_nil!
    qwen["can_preview_context"].as_bool.should be_false

    malformed_operation = server.request("POST", "/api/context-preview", {
      model: "qwen-image21", operation: "tokens", prompt: "a prompt",
    }.to_json)
    malformed_operation.status_code.should eq(400)

    unavailable_tokenizer = server.request("POST", "/api/context-preview", {
      model: "qwen-image21", operation: "generate", prompt: "a prompt", width: 512, height: 512,
    }.to_json)
    unavailable_tokenizer.status_code.should eq(503)

    document = server.upload_edit_fixture
    path = "/api/context-preview"
    stale_revision = server.request("POST", path, {
      model: "qwen-image21", operation: "edit", prompt: "replace this",
      document_id: document["id"].as_s, revision: "stale", window: "full", mask: "!",
    }.to_json)
    stale_revision.status_code.should eq(409)

    malformed_mask = server.request("POST", path, {
      model: "qwen-image21", operation: "edit", prompt: "replace this",
      document_id: document["id"].as_s, revision: document["revision"].as_s,
      window: "full", mask: "not-base64!",
    }.to_json)
    malformed_mask.status_code.should eq(400)
  ensure
    server.try(&.close)
  end

  it "accepts long escaped Qwen prompts while retaining the Ideogram byte cap" do
    server = QwenImage21StudioHTTPServer.new
    qwen_prompt = ("\n" * ((64 * 1024) - 1)) + "a"
    qwen_body = {
      model:  "qwen-image21",
      prompt: qwen_prompt,
      width:  512,
      height: 512,
    }.to_json
    qwen_body.bytesize.should be > (128 * 1024)
    response = server.request("POST", "/api/generations", qwen_body)
    # The fixture has no Qwen weights. Reaching the availability check proves
    # the JSON body and 64 KiB prompt passed their request limits.
    response.status_code.should eq(503)

    too_long_qwen = qwen_prompt + "a"
    rejected_qwen = server.request("POST", "/api/generations", {
      model:  "qwen-image21",
      prompt: too_long_qwen,
      width:  512,
      height: 512,
    }.to_json)
    rejected_qwen.status_code.should eq(400)

    rejected_ideogram = server.request("POST", "/api/generations", {
      model:  "ideogram46",
      prompt: "a" * (8 * 1024 + 1),
      width:  512,
      height: 512,
    }.to_json)
    rejected_ideogram.status_code.should eq(400)
  ensure
    server.try(&.close)
  end

  it "generates native 1024 square Ideogram images while retaining the preview and geometry guards" do
    server = QwenImage21StudioHTTPServer.new
    status = JSON.parse(server.request("GET", "/api/status").body)
    model = status["models"].as_a.find { |entry| entry["id"].as_s == "ideogram46" }.not_nil!
    model["generation_sizes"].as_a.map(&.as_i).should eq([512, 1024])
    args = {model: "ideogram46", prompt: "size fixture", width: 1024, height: 1024, seed: 17, steps: 12}
    server.request("POST", "/api/generations", args.merge({height: 512}).to_json).status_code.should eq(400)
    server.request("POST", "/api/generations", args.merge({width: 768, height: 768}).to_json).status_code.should eq(400)
    server.request("POST", "/api/generations", args.merge({steps: 9}).to_json).status_code.should eq(400)
    server.request("POST", "/api/generations", args.merge({preview_at_step: 6}).to_json).status_code.should eq(400)
    template = "#{ENV["QWEN_STUDIO_SMOKE_PNG"]}.1024"
    ML::PNG.write(template, Array(UInt8).new(1024 * 1024 * 4, 96_u8), 1024, 1024, alpha: true)
    response = server.request("POST", "/api/generations", args.to_json)
    response.status_code.should eq(202)
    id = JSON.parse(response.body)["id"].as_s
    result = server.wait_for_job(id)
    result["job"]["status"].as_s.should eq("succeeded")
    result["width"].as_i.should eq(1024)
    result["height"].as_i.should eq(1024)
    File.read("#{ENV["QWEN_STUDIO_SMOKE_PNG"]}.args").strip.should eq("1024 1024 12")
  ensure
    server.try(&.close)
  end

  it "resumes the current preview with the original conditioning and keeps it in history" do
    server = QwenImage21StudioHTTPServer.new
    args = {model: "ideogram46", prompt: "preview fixture", width: 512, height: 512, seed: 17, steps: 12, preview_at_step: 6}
    server.request("POST", "/api/generations", args.merge({preview_at_step: 5}).to_json).status_code.should eq(400)
    server.request("POST", "/api/generations", args.merge({steps: 6}).to_json).status_code.should eq(400)
    generation = server.request("POST", "/api/generations", args.to_json)
    generation.status_code.should eq(202)
    id = JSON.parse(generation.body)["id"].as_s
    document = "/api/documents/#{id}"
    preview = server.wait_for_job(id)
    preview["job"]["status"].as_s.should eq("succeeded")
    preview["preview"]["completed_steps"].as_i.should eq(6)
    preview["preview"]["total_steps"].as_i.should eq(12)
    preview["preview"]["can_resume"].as_bool.should be_true
    revision = preview["revision"].as_s
    preview["preview"]["revision"].as_s.should eq(revision)
    server.request("POST", "#{document}/resume", {revision: UUID.random.to_s}.to_json).status_code.should eq(409)
    resume = {revision: revision}.to_json
    marker = "#{ENV["QWEN_STUDIO_SMOKE_PNG"]}.no-resume-marker"
    File.touch(marker)
    server.request("POST", "#{document}/resume", resume).status_code.should eq(202)
    failed = server.wait_for_job(id)
    failed["job"]["error"].as_s.should contain("did not confirm checkpoint resumption")
    failed["preview"]["can_resume"].as_bool.should be_true
    File.delete(marker)
    server.request("POST", "#{document}/resume", resume).status_code.should eq(202)
    server.request("POST", "#{document}/resume", resume).status_code.should eq(409)
    final = server.wait_for_job(id)
    final["job"]["status"].as_s.should eq("succeeded")
    final["revision"].as_s.should_not eq(revision)
    final["preview"].raw.should be_nil
    undo = server.request("POST", "#{document}/undo", {revision: final["revision"].as_s}.to_json)
    undone = JSON.parse(undo.body)
    undone["revision"].as_s.should eq(revision)
    undone["preview"].raw.should be_nil
    server.request("POST", "#{document}/resume", resume).status_code.should eq(409)
  ensure
    server.try(&.close)
  end

  it "keeps edits without matte compatible and applies supplied hair references before snapshotting" do
    server = QwenImage21StudioHTTPServer.new(ideogram_edit: true)
    asset = server.request("GET", "/qwen_image21_studio/hair_matting.js")
    asset.status_code.should eq(200)
    asset.headers["Content-Type"].should eq("text/javascript; charset=utf-8")
    candidate_path = File.join(server.root, "native-candidate.png")
    candidate = Bytes.new(512 * 512 * 4, 0_u8)
    (512 * 512).times do |pixel|
      offset = pixel * 4
      candidate[offset, 4].copy_from(Bytes[99_u8, 98_u8, 97_u8, 255_u8])
    end
    candidate[0, 4].copy_from(Bytes[210_u8, 120_u8, 0_u8, 64_u8])
    candidate[4, 4].copy_from(Bytes[1_u8, 2_u8, 3_u8, 44_u8])
    ML::PNG.write(candidate_path, candidate.to_a, 512, 512, alpha: true)
    ENV["QWEN_STUDIO_SMOKE_PNG"] = candidate_path
    mask = server.encoded_edit_mask

    compatible_source = server.upload_edit_fixture
    compatible = server.request("POST", "/api/documents/#{compatible_source["id"].as_s}/edit", {
      revision: compatible_source["revision"].as_s,
      model:    "ideogram46",
      prompt:   "keep existing edit clients working",
      seed:     1,
      steps:    12,
      window:   "full",
      mask:     mask,
    }.to_json)
    compatible.status_code.should eq(202)
    compatible_state = server.wait_for_job(compatible_source["id"].as_s)
    compatible_state["job"]["status"].as_s.should eq("succeeded")
    compatible_png = File.join(server.root, "compatible-result.png")
    compatible_response = server.request("GET", compatible_state["image_url"].as_s)
    File.write(compatible_png, compatible_response.body)
    compatible_raster = ML::PNG.read_rgba(compatible_png)
    compatible_raster[:pixels][4, 4].should eq(Bytes[1_u8, 2_u8, 3_u8, 44_u8])

    matte_source = server.upload_edit_fixture
    references = IO::Memory.new
    references.write_bytes(1_u32, IO::ByteFormat::LittleEndian)
    references.write_bytes(0_u32, IO::ByteFormat::LittleEndian)
    matte = server.request("POST", "/api/documents/#{matte_source["id"].as_s}/edit", {
      revision: matte_source["revision"].as_s,
      model:    "ideogram46",
      prompt:   "recompose mixed hair",
      seed:     2,
      steps:    12,
      window:   "full",
      mask:     mask,
      matte:    Base64.encode(references.to_slice),
    }.to_json)
    matte.status_code.should eq(202)
    matte_state = server.wait_for_job(matte_source["id"].as_s)
    matte_state["job"]["status"].as_s.should eq("succeeded")
    matte_png = File.join(server.root, "matte-result.png")
    matte_response = server.request("GET", matte_state["image_url"].as_s)
    File.write(matte_png, matte_response.body)
    matte_raster = ML::PNG.read_rgba(matte_png)
    matte_raster[:pixels][0, 4].should eq(Bytes[210_u8, 120_u8, 0_u8, 64_u8])
    matte_raster[:pixels][4, 4].should eq(Bytes[153_u8, 108_u8, 48_u8, 255_u8])
    matte_raster[:pixels][8, 4].should eq(Bytes[99_u8, 98_u8, 97_u8, 255_u8])
  ensure
    server.try(&.close)
  end

  it "rejects malformed matte records before starting an edit" do
    server = QwenImage21StudioHTTPServer.new(ideogram_edit: true)
    source = server.upload_edit_fixture
    response = server.request("POST", "/api/documents/#{source["id"].as_s}/edit", {
      revision: source["revision"].as_s,
      model:    "ideogram46",
      prompt:   "invalid matte",
      seed:     2,
      steps:    12,
      window:   "full",
      mask:     server.encoded_edit_mask,
      matte:    Base64.encode(Bytes[1_u8, 2_u8]),
    }.to_json)
    response.status_code.should eq(400)
    JSON.parse(server.request("GET", "/api/status").body)["active_job"].as_bool.should be_false
  ensure
    server.try(&.close)
  end

  it "validates and forwards an optional reference PNG alongside the existing context argument" do
    server = QwenImage21StudioHTTPServer.new(ideogram_edit: true)
    source = server.upload_edit_fixture
    document = "/api/documents/#{source["id"].as_s}"
    revision = source["revision"].as_s
    donor = ENV["QWEN_STUDIO_SMOKE_PNG"] + ".reference"
    ML::PNG.write(donor, Array(UInt8).new(512 * 512 * 4, 200_u8), 512, 512, alpha: true)
    request = {
      revision:        revision,
      model:           "ideogram46",
      prompt:          "Use the color in image 2",
      steps:           12,
      window:          "auto",
      mask:            server.encoded_edit_mask,
      reference_image: Base64.encode(File.read(donor)),
    }
    invalid = server.request("POST", "#{document}/edit", request.merge(reference_image: Base64.encode("invalid PNG")).to_json)
    invalid.status_code.should eq(400)
    JSON.parse(server.request("GET", document).body)["revision"].as_s.should eq(revision)
    tmp = File.join(server.root, "data", "tmp")
    Dir.children(tmp).should be_empty

    small = File.join(server.root, "small-reference.png")
    ML::PNG.write(small, [100_u8, 100_u8, 100_u8], 1, 1)
    wrong_size = server.request("POST", "#{document}/edit", request.merge(reference_image: Base64.encode(File.read(small))).to_json)
    wrong_size.status_code.should eq(400)
    Dir.children(tmp).should be_empty

    response = server.request("POST", "#{document}/edit", request.to_json)
    response.status_code.should eq(202)
    result = server.wait_for_job(source["id"].as_s)
    result["job"]["status"].as_s.should eq("succeeded")
    result["revision"].as_s.should_not eq(revision)
    Dir.children(tmp).should be_empty
  ensure
    server.try(&.close)
  end

  it "forwards two donors in prompt order and rejects an invalid second donor without starting a job" do
    server = QwenImage21StudioHTTPServer.new(ideogram_edit: true)
    source = server.upload_edit_fixture
    document = "/api/documents/#{source["id"].as_s}"
    revision = source["revision"].as_s
    fixture = ENV["QWEN_STUDIO_SMOKE_PNG"]
    donors = [".reference", ".reference-next"].map_with_index do |suffix, index|
      path = fixture + suffix
      ML::PNG.write(path, Array(UInt8).new(512 * 512 * 4, (150 + index).to_u8), 512, 512, alpha: true)
      Base64.strict_encode(File.read(path))
    end
    request = {
      revision: revision,
      model:    "ideogram46",
      prompt:   "Use the face from image 2 and the jacket from image 3",
      steps:    12,
      window:   "auto",
      mask:     server.encoded_edit_mask,
    }
    [
      request.merge(reference_images: [donors[0], "aW52YWxpZCBQTkc="]).to_json,
      request.merge(reference_images: donors + [donors[0]]).to_json,
      request.merge(reference_images: donors, reference_image: donors[0]).to_json,
    ].each do |body|
      server.request("POST", "#{document}/edit", body).status_code.should eq(400)
      Dir.children(File.join(server.root, "data", "tmp")).should be_empty
      JSON.parse(server.request("GET", document).body)["revision"].as_s.should eq(revision)
      JSON.parse(server.request("GET", "/api/status").body)["active_job"].as_bool.should be_false
    end
    response = server.request("POST", "#{document}/edit", request.merge(reference_images: donors).to_json)
    response.status_code.should eq(202)
    result = server.wait_for_job(source["id"].as_s)
    result["job"]["status"].as_s.should eq("succeeded")
    result["revision"].as_s.should_not eq(revision)
    Dir.children(File.join(server.root, "data", "tmp")).should be_empty
  ensure
    server.try(&.close)
  end

  it "reports when the optional SAM 3 runtime is absent" do
    server = QwenImage21StudioHTTPServer.new
    response = server.request("GET", "/api/segmentation")
    response.status_code.should eq(200)
    JSON.parse(response.body)["available"].as_bool.should be_false
  ensure
    server.try(&.close)
  end

  it "previews positive and negative clicks without adding an image revision" do
    server = QwenImage21StudioHTTPServer.new(sam3: "valid")
    document = server.upload_segmentation_fixture
    id = document["id"].as_s
    endpoint = "/api/documents/#{id}/segment"
    points = [{x: 1, y: 0, label: 1}, {x: 2, y: 1, label: 0}]
    args = {base_revision_id: document["revision"].as_s, points: points}

    response = server.request("POST", endpoint, args.to_json)
    response.status_code.should eq(200)
    response.headers["Content-Type"].should eq("image/png")
    response.body.to_slice.should eq(File.read(File.join(server.root, "sam3-test-bundle", "mask.png")).to_slice)
    JSON.parse(server.request("GET", "/api/documents/#{id}").body).should eq(document)
    JSON.parse(server.request("GET", "/api/status").body)["active_job"].as_bool.should be_false

    stale = args.merge({base_revision_id: "00000000-0000-0000-0000-000000000001"})
    server.request("POST", endpoint, stale.to_json).status_code.should eq(409)
    server.request("POST", endpoint, args.merge({points: [{x: 3, y: 1, label: 1}]}).to_json).status_code.should eq(400)
    server.request("POST", endpoint, args.merge({points: [{x: 0, y: 1, label: 0}]}).to_json).status_code.should eq(400)
    server.request("POST", endpoint, args.merge({points: [{x: 0, y: 1, label: 2}]}).to_json).status_code.should eq(400)
  ensure
    server.try(&.close)
  end

  it "rejects an invalid native mask and releases the image slot" do
    server = QwenImage21StudioHTTPServer.new(sam3: "invalid")
    document = server.upload_segmentation_fixture
    response = server.request("POST", "/api/documents/#{document["id"].as_s}/segment", {
      base_revision_id: document["revision"].as_s,
      points:           [{x: 1, y: 0, label: 1}, {x: 2, y: 1, label: 0}],
    }.to_json)
    response.status_code.should eq(500)
    JSON.parse(server.request("GET", "/api/status").body)["active_job"].as_bool.should be_false
  ensure
    server.try(&.close)
  end

  it "keeps HTTP responsive while a native launcher process is waiting" do
    server = QwenImage21StudioHTTPServer.new
    response = server.request("POST", "/api/generations", {
      model:  "ideogram46",
      prompt: "user text includes studio_stage=decoding",
      width:  512,
      height: 512,
      seed:   1,
    }.to_json)
    response.status_code.should eq(202)
    pending = JSON.parse(response.body)
    id = pending["id"].as_s
    pending["revision"].raw.should be_nil
    pending["job"]["status"].as_s.should eq("running")

    sleep 100.milliseconds
    status_response = server.request("GET", "/api/status")
    status_response.status_code.should eq(200)
    JSON.parse(status_response.body)["active_job"].as_bool.should be_true
    progress = JSON.parse(server.request("GET", "/api/documents/#{id}").body)["job"]
    20.times do
      break if progress["stage"].as_s == "denoising"
      sleep 50.milliseconds
      progress = JSON.parse(server.request("GET", "/api/documents/#{id}").body)["job"]
    end
    progress["stage"].as_s.should eq("denoising")
    progress["step"].as_i.should eq(1)
    progress["steps"].as_i.should eq(12)

    state = pending
    200.times do
      state = JSON.parse(server.request("GET", "/api/documents/#{id}").body)
      break if state["job"]["status"].as_s != "running"
      sleep 20.milliseconds
    end
    state["job"]["status"].as_s.should eq("succeeded")
    state["width"].as_i.should eq(512)
    state["height"].as_i.should eq(512)
    state["revision"].as_s.should_not be_empty
    server.request("GET", state["image_url"].as_s).status_code.should eq(200)
  ensure
    server.try(&.close)
  end

  it "keeps child output out of job errors while retaining a safe failure summary" do
    server = QwenImage21StudioHTTPServer.new(fail_launcher: true)
    response = server.request("POST", "/api/generations", {
      model:  "ideogram46",
      prompt: "local scheduler fixture",
      width:  512,
      height: 512,
      seed:   2,
      steps:  12,
    }.to_json)
    response.status_code.should eq(202)
    id = JSON.parse(response.body)["id"].as_s
    state = nil.as(JSON::Any?)
    100.times do
      state = JSON.parse(server.request("GET", "/api/documents/#{id}").body)
      break if state.not_nil!["job"]["status"].as_s != "running"
      sleep 20.milliseconds
    end

    job = state.not_nil!["job"]
    job["status"].as_s.should eq("failed")
    job["error"].as_s.should contain("exit status 2")
    job["error"].as_s.should_not contain("local scheduler fixture")
    job["error"].as_s.should_not contain(server.root)
  ensure
    server.try(&.close)
  end
end
