require "./spec_helper"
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

  def initialize(fail_launcher : Bool = false, sam3 : String? = nil)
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
      File.write(launcher, "#!/bin/sh\nset -eu\nmkdir -p \"$3\"\nprintf 'prompt=%s\\n' \"$7\"\necho studio_stage=conditioning\necho studio_stage=denoising\necho step=1 seconds=0.1\nsleep 1.5\necho studio_stage=decoding\ncp \"$QWEN_STUDIO_SMOKE_PNG\" \"$3/image.png\"\n")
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

    @environment = {} of String => String?
    {
      "IDEOGRAM46_BF16_MODEL_DIR"   => bf16,
      "IDEOGRAM46_PACKED_MODEL_DIR" => packed,
      "IDEOGRAM46_BIN_DIR"          => bin,
      "IDEOGRAM46_NATIVE_LAUNCHER"  => launcher,
      "IDEOGRAM46_ENABLE_EDIT"      => nil,
      "QWEN_STUDIO_SMOKE_PNG"       => template,
      "SAM3_CLICK_BIN"              => sam3 ? sam3_executable : nil,
      "SAM3_MODEL_BUNDLE"           => sam3 ? sam3_model : nil,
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
    @app = app = ML::QwenImage21::Studio::App.new(@store, backend, address.port)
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
