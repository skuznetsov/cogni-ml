require "spec"
require "file_utils"

private def qwen_image21_native_driver_make_executable(path : String) : Nil
  Process.run("chmod", ["755", path]).success?.should be_true
end

describe "Qwen-Image 2.1 native shell driver" do
  it "preserves base-only edits and forwards up to two donor paths in order" do
    root = File.tempname("qwen-image21-native-driver")
    bin = File.join(root, "bin")
    model = File.join(root, "model")
    gguf = File.join(root, "model.gguf")
    capture = File.join(root, "prepare-args")
    script = File.expand_path("../scripts/qwen_image21_generate_native.sh", __DIR__)
    FileUtils.mkdir_p(bin)
    Dir.mkdir(model)
    File.touch(gguf)

    prepare = File.join(bin, "qwen_image21_prepare_native_edit")
    File.write(prepare, "#!/bin/bash\nprintf '%s\\n' \"$@\" > \"$QWEN_IMAGE21_CAPTURE\"\n")
    qwen_image21_native_driver_make_executable(prepare)
    %w[qwen_image21_generate_latents qwen_image21_decode_latent].each do |name|
      path = File.join(bin, name)
      File.write(path, "#!/bin/bash\nexit 0\n")
      qwen_image21_native_driver_make_executable(path)
    end

    source = File.join(root, "base.png")
    donor_one = File.join(root, "donor-one.png")
    donor_two = File.join(root, "donor-two.png")
    {source, donor_one, donor_two}.each { |path| File.write(path, "stub") }

    output = IO::Memory.new
    error = IO::Memory.new
    base_output = File.join(root, "base-output")
    status = Process.run("/bin/bash", [script, "--edit", model, gguf, source, base_output, "23", "base only"],
      env: {"QWEN_IMAGE21_BIN_DIR" => bin, "QWEN_IMAGE21_CAPTURE" => capture},
      output: output, error: error)
    status.success?.should be_true, error.to_s
    File.read(capture).lines.map(&.chomp).should eq([
      model, File.join(base_output, "conditioning"), source, "23", "base only",
    ])

    output.clear
    error.clear
    one_output = File.join(root, "one-donor-output")
    status = Process.run("/bin/bash", [script, "--edit", "--edit-reference-image", donor_one,
                                       model, gguf, source, one_output, "29", "one donor"],
      env: {"QWEN_IMAGE21_BIN_DIR" => bin, "QWEN_IMAGE21_CAPTURE" => capture},
      output: output, error: error)
    status.success?.should be_true, error.to_s
    File.read(capture).lines.map(&.chomp).should eq([
      model, File.join(one_output, "conditioning"), source, "29", "one donor",
      "--edit-reference-image", donor_one,
    ])

    output.clear
    error.clear
    two_output = File.join(root, "two-donor-output")
    status = Process.run("/bin/bash", [script, "--edit", "--edit-reference-image", donor_one,
                                       "--edit-reference-image", donor_two,
                                       model, gguf, source, two_output, "31", "two donors"],
      env: {"QWEN_IMAGE21_BIN_DIR" => bin, "QWEN_IMAGE21_CAPTURE" => capture},
      output: output, error: error)
    status.success?.should be_true, error.to_s
    File.read(capture).lines.map(&.chomp).should eq([
      model, File.join(two_output, "conditioning"), source, "31", "two donors",
      "--edit-reference-image", donor_one,
      "--edit-reference-image", donor_two,
    ])
  ensure
    FileUtils.rm_rf(root) if root && Dir.exists?(root)
  end

  it "rejects a third donor before starting native stages" do
    root = File.tempname("qwen-image21-native-driver-invalid")
    bin = File.join(root, "bin")
    model = File.join(root, "model")
    gguf = File.join(root, "model.gguf")
    capture = File.join(root, "prepare-args")
    script = File.expand_path("../scripts/qwen_image21_generate_native.sh", __DIR__)
    FileUtils.mkdir_p(bin)
    Dir.mkdir(model)
    File.touch(gguf)
    %w[qwen_image21_prepare_native_edit qwen_image21_generate_latents qwen_image21_decode_latent].each do |name|
      path = File.join(bin, name)
      File.write(path, "#!/bin/bash\nprintf invoked > \"$QWEN_IMAGE21_CAPTURE\"\n")
      qwen_image21_native_driver_make_executable(path)
    end
    source = File.join(root, "base.png")
    donors = (1..3).map { |index| File.join(root, "donor-#{index}.png") }
    ([source] + donors).each { |path| File.write(path, "stub") }

    output = IO::Memory.new
    error = IO::Memory.new
    args = [script, "--edit"] of String
    donors.each do |donor|
      args.concat(["--edit-reference-image", donor])
    end
    args.concat([model, gguf, source, File.join(root, "output"), "7", "three donors"])
    status = Process.run("/bin/bash", args, env: {"QWEN_IMAGE21_BIN_DIR" => bin, "QWEN_IMAGE21_CAPTURE" => capture},
      output: output, error: error)

    status.success?.should be_false
    error.to_s.should contain("At most two local prepared PNGs")
    File.exists?(capture).should be_false
  ensure
    FileUtils.rm_rf(root) if root && Dir.exists?(root)
  end
end
