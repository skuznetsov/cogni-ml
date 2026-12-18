require "./spec_helper"
require "file_utils"
require "json"
require "../src/ml/models/qwen_image21/studio/sam3_backend"

private class SAM3ResidentFixture
  getter root : String
  getter backend : ML::QwenImage21::Studio::SAM3Backend

  def initialize(deadline = 2.seconds, idle_timeout = 30.seconds, resident = "1")
    @root = File.tempname("sam3-resident")
    FileUtils.mkdir_p(@root)
    model = File.join(@root, "model")
    FileUtils.mkdir_p(model)
    %w[model.safetensors vocab.json merges.txt].each { |name| File.touch(File.join(model, name)) }
    ML::PNG.write_gray8(File.join(model, "mask.png"), Bytes[0, 255, 255, 0, 0, 0], 3, 2)
    %w[revision-a.png revision-b.png].each { |name| File.touch(File.join(@root, name)) }
    executable = File.join(@root, "sam3-click")
    File.write(executable, <<-'SH')
      #!/bin/sh
      set -eu
      test "$1" = "--model"
      model=$2
      if [ "${3:-}" != "--worker" ]; then
        echo legacy >> "$model/legacy"
        while [ "$#" -gt 0 ]; do
          if [ "$1" = "--output" ]; then output=$2; fi
          shift 2
        done
        cp "$model/mask.png" "$output"
        exit 0
      fi
      echo "$$" >> "$model/pids"
      while IFS= read -r line; do
        printf '%s\n' "$line" >> "$model/requests"
        id=$(printf '%s' "$line" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p')
        output=$(printf '%s' "$line" | sed -n 's/.*"output":"\([^"]*\)".*/\1/p')
        mode=ok
        if [ -f "$model/mode" ]; then
          mode=$(cat "$model/mode")
          rm "$model/mode"
        fi
        case "$mode" in
          exit) exit 17 ;;
          timeout) exec sleep 10 ;;
          wrong-id) id=stale ;;
          invalid) printf 'invalid' > "$output" ;;
        esac
        if [ "$mode" != invalid ]; then cp "$model/mask.png" "$output"; fi
        printf '{"id":"%s","ok":true,"hit":true,"load_us":123,"encode_us":123,"decode_us":123}\n' "$id"
      done
      SH
    File.chmod(executable, 0o755)
    @old_env = {} of String => String?
    {
      "SAM3_CLICK_BIN"    => executable,
      "SAM3_MODEL_BUNDLE" => model,
      "SAM3_RESIDENT"     => resident,
    }.each do |key, value|
      @old_env[key] = ENV[key]?
      ENV[key] = value
    end
    @backend = ML::QwenImage21::Studio::SAM3Backend.new(deadline: deadline, idle_timeout: idle_timeout)
  end

  def preview(revision = "a")
    source = ML::QwenImage21::Studio::Store::SelectionSource.new(File.join(@root, "revision-#{revision}.png"), 3, 2)
    points = [ML::QwenImage21::Studio::SAM3Backend::Point.new(1, 0, 1),
              ML::QwenImage21::Studio::SAM3Backend::Point.new(2, 1, 0)]
    @backend.preview(source, points, File.join(@root, "selection"))
  end

  def model_file(name)
    File.join(@root, "model", name)
  end

  def pids
    File.read_lines(model_file("pids"))
  end

  def requests
    File.read_lines(model_file("requests")).map { |line| JSON.parse(line) }
  end

  def cleanup
    @backend.close
    @old_env.each do |key, value|
      if value
        ENV[key] = value
      else
        ENV.delete(key)
      end
    end
    FileUtils.rm_rf(@root)
  end
end

describe ML::QwenImage21::Studio::SAM3Backend do
  it "reuses a worker while sending fresh IDs, revision paths and points" do
    fixture = SAM3ResidentFixture.new
    begin
      fixture.preview.should eq(File.read(fixture.model_file("mask.png")).to_slice)
      fixture.preview("b").should eq(File.read(fixture.model_file("mask.png")).to_slice)
      fixture.pids.size.should eq(1)
      requests = fixture.requests
      requests.size.should eq(2)
      requests[0]["id"].as_s.should_not eq(requests[1]["id"].as_s)
      requests[0]["image"].as_s.should eq(File.join(fixture.root, "revision-a.png"))
      requests[1]["image"].as_s.should eq(File.join(fixture.root, "revision-b.png"))
      requests.each { |request| request["points"].as_a.map(&.as_s).should eq(["+1,0", "-2,1"]) }
      File.exists?(File.join(fixture.root, "selection")).should be_false
    ensure
      fixture.cleanup
    end
  end

  it "reloads the worker if a model bundle file changes" do
    fixture = SAM3ResidentFixture.new
    begin
      fixture.preview
      File.write(fixture.model_file("model.safetensors"), "replacement")
      fixture.preview
      fixture.pids.size.should eq(2)
      fixture.pids[0].should_not eq(fixture.pids[1])
    ensure
      fixture.cleanup
    end
  end

  it "releases cached embeddings before the next selection" do
    fixture = SAM3ResidentFixture.new
    begin
      fixture.preview
      fixture.backend.release
      fixture.preview
      fixture.pids.size.should eq(2)
      fixture.pids[0].should_not eq(fixture.pids[1])
    ensure
      fixture.cleanup
    end
  end

  %w[wrong-id invalid exit timeout].each do |mode|
    it "fails the current request on #{mode} and starts a new worker on retry" do
      fixture = SAM3ResidentFixture.new(deadline: 2.seconds)
      begin
        fixture.preview
        File.write(fixture.model_file("mode"), mode)
        expect_raises(Exception) { fixture.preview }
        File.exists?(File.join(fixture.root, "selection")).should be_false
        fixture.preview
        File.exists?(fixture.model_file("legacy")).should be_false
        fixture.pids.size.should eq(2)
      ensure
        fixture.cleanup
      end
    end
  end

  it "releases an idle worker and starts a fresh one on demand" do
    fixture = SAM3ResidentFixture.new(idle_timeout: 100.milliseconds)
    begin
      fixture.preview
      pid = fixture.pids.first.to_i
      limit = Time.instant + 5.seconds
      while Process.exists?(pid) && Time.instant < limit
        sleep 10.milliseconds
      end
      Process.exists?(pid).should be_false
      fixture.preview
      fixture.pids.size.should eq(2)
    ensure
      fixture.cleanup
    end
  end

  it "forces the legacy path when resident mode is disabled" do
    fixture = SAM3ResidentFixture.new(resident: "0")
    begin
      fixture.preview
      fixture.preview
      File.read_lines(fixture.model_file("legacy")).size.should eq(2)
      File.exists?(fixture.model_file("pids")).should be_false
    ensure
      fixture.cleanup
    end
  end

  it "rejects selection after close" do
    fixture = SAM3ResidentFixture.new
    begin
      fixture.preview
      fixture.backend.close
      expect_raises(Exception) { fixture.preview }
      fixture.pids.size.should eq(1)
    ensure
      fixture.cleanup
    end
  end
end
