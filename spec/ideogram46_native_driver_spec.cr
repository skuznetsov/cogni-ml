require "spec"
require "file_utils"

private def ideogram46_native_driver_make_executable(path : String) : Nil
  Process.run("chmod", ["755", path]).success?.should be_true
end

describe "Ideogram 4.6 native shell driver" do
  it "preserves base-only preparation arguments and appends donor arguments in order" do
    root = File.tempname("ideogram46-native-driver")
    bin = File.join(root, "bin")
    bf16 = File.join(root, "bf16")
    packed = File.join(root, "packed")
    capture = File.join(root, "prepare-args")
    script = File.expand_path("../scripts/ideogram46_generate_native.sh", __DIR__)
    FileUtils.mkdir_p(bin)
    Dir.mkdir(bf16)
    Dir.mkdir(packed)

    prepare = File.join(bin, "ideogram46-prepare-native-input")
    File.write(prepare, "#!/bin/bash\nprintf '%s\\n' \"$@\" > \"$IDEOGRAM46_CAPTURE\"\n")
    ideogram46_native_driver_make_executable(prepare)
    %w[ideogram46-generate-latents ideogram46_decode_latent].each do |name|
      path = File.join(bin, name)
      File.write(path, "#!/bin/bash\nexit 0\n")
      ideogram46_native_driver_make_executable(path)
    end

    source = File.join(root, "base.png")
    mask = File.join(root, "mask.png")
    donor = File.join(root, "donor.png")
    donor_two = File.join(root, "donor-two.png")
    donor_three = File.join(root, "donor-three.png")
    {source, mask, donor, donor_two, donor_three}.each { |path| File.write(path, "stub") }

    base_output = File.join(root, "base-output")
    output = IO::Memory.new
    error = IO::Memory.new
    status = Process.run("/bin/bash", [script, "--edit", "--mask", mask, bf16, packed, source,
                                       base_output, "23", "base-only"],
      env: {"IDEOGRAM46_BIN_DIR" => bin, "IDEOGRAM46_CAPTURE" => capture},
      output: output, error: error)
    status.success?.should be_true, error.to_s
    File.read(capture).lines.map(&.chomp).should eq([
      bf16, File.join(base_output, "conditioning"), "512", "512", "23", "base-only",
      "--edit", source, mask, "full",
    ])

    donor_output = File.join(root, "donor-output")
    output.clear
    error.clear
    status = Process.run("/bin/bash", [script, "--edit", "--mask", mask,
                                       "--context-window", "0,0,512,512",
                                       "--edit-reference-image", donor,
                                       bf16, packed, source, donor_output, "29", "use donor"],
      env: {"IDEOGRAM46_BIN_DIR" => bin, "IDEOGRAM46_CAPTURE" => capture},
      output: output, error: error)
    status.success?.should be_true, error.to_s
    File.read(capture).lines.map(&.chomp).should eq([
      bf16, File.join(donor_output, "conditioning"), "512", "512", "29", "use donor",
      "--edit", source, mask, "0,0,512,512", "--edit-reference-image", donor,
    ])

    two_donor_output = File.join(root, "two-donor-output")
    output.clear
    error.clear
    status = Process.run("/bin/bash", [script, "--edit", "--mask", mask,
                                       "--edit-reference-image", donor,
                                       "--context-window", "0,0,512,512",
                                       "--edit-reference-image", donor_two,
                                       bf16, packed, source, two_donor_output, "31", "use both donors"],
      env: {"IDEOGRAM46_BIN_DIR" => bin, "IDEOGRAM46_CAPTURE" => capture},
      output: output, error: error)
    status.success?.should be_true, error.to_s
    File.read(capture).lines.map(&.chomp).should eq([
      bf16, File.join(two_donor_output, "conditioning"), "512", "512", "31", "use both donors",
      "--edit", source, mask, "0,0,512,512",
      "--edit-reference-image", donor, "--edit-reference-image", donor_two,
    ])

    output.clear
    error.clear
    status = Process.run("/bin/bash", [script, "--edit", "--mask", mask,
                                       "--edit-reference-image", donor,
                                       "--edit-reference-image", donor_two,
                                       "--edit-reference-image", donor_three,
                                       bf16, packed, source, File.join(root, "too-many"), "37", "reject third donor"],
      env: {"IDEOGRAM46_BIN_DIR" => bin, "IDEOGRAM46_CAPTURE" => capture},
      output: output, error: error)
    status.success?.should be_false
    error.to_s.should contain("at most two ordered donor images")
  ensure
    FileUtils.rm_rf(root) if root && Dir.exists?(root)
  end

  it "rejects a missing donor path before starting native stages" do
    root = File.tempname("ideogram46-native-driver-invalid")
    bin = File.join(root, "bin")
    bf16 = File.join(root, "bf16")
    packed = File.join(root, "packed")
    script = File.expand_path("../scripts/ideogram46_generate_native.sh", __DIR__)
    FileUtils.mkdir_p(bin)
    Dir.mkdir(bf16)
    Dir.mkdir(packed)
    %w[ideogram46-prepare-native-input ideogram46-generate-latents ideogram46_decode_latent].each do |name|
      path = File.join(bin, name)
      File.write(path, "#!/bin/bash\nexit 0\n")
      ideogram46_native_driver_make_executable(path)
    end
    source = File.join(root, "base.png")
    mask = File.join(root, "mask.png")
    File.write(source, "stub")
    File.write(mask, "stub")

    output = IO::Memory.new
    error = IO::Memory.new
    status = Process.run("bash", [script, "--edit", "--mask", mask,
                                  "--edit-reference-image", File.join(root, "missing.png"),
                                  bf16, packed, source, File.join(root, "output"), "1", "edit"],
      env: {"IDEOGRAM46_BIN_DIR" => bin}, output: output, error: error)
    status.success?.should be_false
    error.to_s.should contain("Expected a local prepared PNG")
  ensure
    FileUtils.rm_rf(root) if root && Dir.exists?(root)
  end

  it "opts into the resident denoise-to-VAE path only after a successful bundle probe" do
    root = File.tempname("ideogram46-native-resident")
    bin = File.join(root, "bin")
    bf16 = File.join(root, "bf16")
    packed = File.join(root, "packed")
    capture = File.join(root, "denoise-args")
    decode_capture = File.join(root, "decode-called")
    script = File.expand_path("../scripts/ideogram46_generate_native.sh", __DIR__)
    FileUtils.mkdir_p(bin)
    Dir.mkdir(bf16)
    Dir.mkdir(packed)

    prepare = File.join(bin, "ideogram46-prepare-native-input")
    File.write(prepare, "#!/bin/bash\nexit 0\n")
    ideogram46_native_driver_make_executable(prepare)
    denoise = File.join(bin, "ideogram46-generate-latents")
    File.write(denoise, <<-'SH')
      #!/bin/bash
      if [[ ${1-} == --gpu-resident-eligible ]]; then
        exit "${IDEOGRAM46_PROBE_STATUS:-0}"
      fi
      printf '%s\n' "$@" > "$IDEOGRAM46_DENOISE_CAPTURE"
    SH
    ideogram46_native_driver_make_executable(denoise)
    decode = File.join(bin, "ideogram46_decode_latent")
    File.write(decode, "#!/bin/bash\nprintf called > \"$IDEOGRAM46_DECODE_CAPTURE\"\n")
    ideogram46_native_driver_make_executable(decode)

    output = File.join(root, "output")
    stdout = IO::Memory.new
    stderr = IO::Memory.new
    status = Process.run("/bin/bash", [script, bf16, packed, output, "512", "512", "23", "resident prompt"],
      env: {
        "COGNI_IMAGE_GPU_RESIDENT_LATENTS" => "1",
        "IDEOGRAM46_BIN_DIR"               => bin,
        "IDEOGRAM46_DENOISE_CAPTURE"       => capture,
        "IDEOGRAM46_DECODE_CAPTURE"        => decode_capture,
      }, output: stdout, error: stderr)
    status.success?.should be_true, stderr.to_s
    File.read(capture).lines.map(&.chomp).should eq([
      packed, File.join(output, "conditioning", "input.safetensors"), File.join(output, "latents"),
      "512", "512", "--gpu-resident-to-vae", bf16, File.join(output, "image.png"),
    ])
    File.exists?(decode_capture).should be_false

    prepared_output = File.join(root, "prepared-output")
    FileUtils.mkdir_p(File.join(prepared_output, "conditioning"))
    File.write(File.join(prepared_output, "conditioning", "input.safetensors"), "fixture")
    fallback_stdout = IO::Memory.new
    fallback_stderr = IO::Memory.new
    fallback_status = Process.run("/bin/bash", [script, "--prepared-conditioning", bf16, packed,
                                                prepared_output, "512", "512", "23", "reference prompt"],
      env: {
        "COGNI_IMAGE_GPU_RESIDENT_LATENTS" => "1",
        "IDEOGRAM46_BIN_DIR"               => bin,
        "IDEOGRAM46_DENOISE_CAPTURE"       => capture,
        "IDEOGRAM46_DECODE_CAPTURE"        => decode_capture,
        "IDEOGRAM46_PROBE_STATUS"          => "3",
      }, output: fallback_stdout, error: fallback_stderr)
    fallback_status.success?.should be_true, fallback_stderr.to_s
    File.read(capture).lines.map(&.chomp).should eq([
      packed, File.join(prepared_output, "conditioning", "input.safetensors"),
      File.join(prepared_output, "latents"), "512", "512",
    ])
    File.exists?(decode_capture).should be_true
  ensure
    FileUtils.rm_rf(root) if root && Dir.exists?(root)
  end
end
