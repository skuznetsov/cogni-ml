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

  def initialize(fail_launcher : Bool = false)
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

    @environment = {} of String => String?
    {
      "IDEOGRAM46_BF16_MODEL_DIR"   => bf16,
      "IDEOGRAM46_PACKED_MODEL_DIR" => packed,
      "IDEOGRAM46_BIN_DIR"          => bin,
      "IDEOGRAM46_NATIVE_LAUNCHER"  => launcher,
      "IDEOGRAM46_ENABLE_EDIT"      => nil,
      "QWEN_STUDIO_SMOKE_PNG"       => template,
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

  def request(method : String, path : String, body : String = "") : HTTP::Client::Response
    headers = HTTP::Headers{
      "Origin"       => @base,
      "Content-Type" => "application/json",
    }
    HTTP::Client.exec(method, @base + path, headers, body)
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
