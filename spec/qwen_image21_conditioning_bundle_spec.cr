require "./spec_helper"
require "file_utils"
require "json"
require "../src/ml/gguf/qwen_image21_conditioning_bundle"
require "../src/ml/models/qwen_image21/native_conditioning"

private def qwen_image21_test_conditioning(*, edit = false, image_mask = Bytes[1, 1]) : {String, Bytes}
  states = Array(Float32).new(2 * 4096, 0.0_f32)
  states[0] = 0.25_f32
  latents = Array(Float32).new(4 * 64, 0.0_f32)
  latents[0] = 1.0_f32
  latents[63] = -2.0_f32
  latents[64] = 3.0_f32

  io = IO::Memory.new
  states.each { |value| io.write_bytes(value, IO::ByteFormat::LittleEndian) }
  io.write(Bytes[1, 1])
  io.write(edit ? image_mask : Bytes[0, 0])
  latents.each { |value| io.write_bytes(value, IO::ByteFormat::LittleEndian) }
  states_bytes = states.size * 4
  noise_offset = states_bytes + 4
  reference_descriptor = ""
  if edit
    reference_offset = io.size
    (8 * 64).times { |index| io.write_bytes(-(index + 4).to_f32, IO::ByteFormat::LittleEndian) }
    reference_descriptor = %q(,"reference_latents":{"dtype":"float32-le","shape":[8,64],) +
                           %("offset_bytes":#{reference_offset},"nbytes":#{8 * 64 * 4}})
  end
  payload = io.to_slice
  payload_sha256 = Digest::SHA256.hexdigest(payload)
  manifest = <<-JSON
  {
    "schema":"qwen-image21-conditioning","schema_version":#{edit ? 2 : 1},
    "model":{"repo":"Qwen/Qwen-Image-2.1","revision":"test-revision"},
    "prompt":"a red cube","noise":{"seed":7},
    "image":{"width":32,"height":32,"vae_scale_factor":16,
      "latent_height":2,"latent_width":2,"img_shapes":#{edit ? "[[1,2,4],[1,2,2]]" : "[[1,2,2]]"}},
    "payload_file":"qwen_image21_conditioning.bin",
    "payload_nbytes":#{payload.size},"payload_sha256":"#{payload_sha256}",
    "tensors":{
      "encoder_hidden_states":{"dtype":"float32-le","shape":[2,4096],"offset_bytes":0,"nbytes":#{states_bytes}},
      "encoder_hidden_states_mask":{"dtype":"uint8","shape":[2],"offset_bytes":#{states_bytes},"nbytes":2},
      "encoder_img_mask":{"dtype":"uint8","shape":[2],"offset_bytes":#{states_bytes + 2},"nbytes":2},
      "initial_target_latents":{"dtype":"float32-le","shape":[4,64],"offset_bytes":#{noise_offset},"nbytes":#{latents.size * 4}}
      #{reference_descriptor}
    }
  }
  JSON
  {manifest, payload}
end

describe ML::GGUF::QwenImage21ConditioningBundle do
  it "retains the validated conditioning payload SHA-256" do
    manifest, payload = qwen_image21_test_conditioning
    bundle = ML::GGUF::QwenImage21ConditioningBundle.parse(manifest, payload)

    bundle.conditioning_payload_sha256.should eq(Digest::SHA256.hexdigest(payload))
  end

  it "round-trips native bundles above the former 1024-row ceiling" do
    rows = 1025
    hidden = Array(Float32).new(rows * 4096, 0_f32)
    hidden[-1] = 0.125_f32
    directory = File.tempname("qwen21-long-bundle")
    begin
      manifest = ML::QwenImage21::NativeConditioning.write_bundle(
        directory, "Long conditioning", 32, 32, 7_i64, rows, hidden,
        Array(Float32).new(4 * 64, 0_f32), "float32", "test",
      )
      bundle = ML::GGUF::QwenImage21ConditioningBundle.load(manifest)
      bundle.encoder_hidden_states_mask.size.should eq(rows)
      bundle.encoder_hidden_states.should eq(hidden)
    ensure
      FileUtils.rm_rf(directory)
    end
  end

  it "loads the official unpatched 64-channel text-to-image tensor layout" do
    manifest, payload = qwen_image21_test_conditioning
    bundle = ML::GGUF::QwenImage21ConditioningBundle.parse(manifest, payload)

    bundle.image_width.should eq(32)
    bundle.image_height.should eq(32)
    bundle.latent_height.should eq(2)
    bundle.latent_width.should eq(2)
    bundle.img_shapes.should eq([StaticArray[1, 2, 2]])
    bundle.encoder_hidden_states.size.should eq(2 * 4096)
    bundle.encoder_hidden_states[0].should eq(0.25_f32)
    bundle.encoder_hidden_states_mask.should eq([true, true])
    bundle.encoder_img_mask.should eq([false, false])
    bundle.initial_target_latents.size.should eq(4 * 64)
    bundle.initial_target_latents[0].should eq(1.0_f32)
    bundle.initial_target_latents[63].should eq(-2.0_f32)
    bundle.initial_target_latents[64].should eq(3.0_f32)
    bundle.reference_latents.should be_empty
  end

  it "keeps normalized reference tokens separate from target noise for editing" do
    manifest, payload = qwen_image21_test_conditioning(edit: true)
    bundle = ML::GGUF::QwenImage21ConditioningBundle.parse(manifest, payload)

    bundle.img_shapes.should eq([StaticArray[1, 2, 4], StaticArray[1, 2, 2]])
    bundle.encoder_img_mask.should eq([true, true])
    bundle.initial_target_latents[0].should eq(1.0_f32)
    bundle.reference_latents.size.should eq(8 * 64)
    bundle.reference_latents[0].should eq(-4.0_f32)
  end

  it "round-trips ordered base and donor latent blocks with independent img_shapes" do
    output_dir = File.join(Dir.tempdir, "qwen-image21-conditioning-v3-#{Process.pid}-#{Random.rand(1_000_000_000)}")
    reference_shapes = [StaticArray[1, 2, 4], StaticArray[1, 2, 2]]
    target = Array(Float32).new(8 * 64, 0.25_f32)
    references = Array(Float32).new(8 * 64, -4.0_f32) + Array(Float32).new(4 * 64, -5.0_f32)
    begin
      manifest_path = ML::QwenImage21::NativeConditioning.write_bundle(
        output_dir, "keep the base composition; use the donor texture", 64, 32,
        7_i64, 4, Array(Float32).new(4 * 4096, 0.0_f32), target,
        "float32", "native-pcg32-box-muller",
        valid_mask: Array(Bool).new(4, true),
        image_mask: [true, true, false, true],
        reference_latents: references,
        reference_shapes: reference_shapes,
      )
      bundle = ML::GGUF::QwenImage21ConditioningBundle.load(manifest_path)

      JSON.parse(File.read(manifest_path))["schema_version"].as_i.should eq(3)
      bundle.image_width.should eq(64)
      bundle.image_height.should eq(32)
      bundle.img_shapes.should eq([
        StaticArray[1, 2, 4], StaticArray[1, 2, 2], StaticArray[1, 2, 4],
      ])
      bundle.encoder_img_mask.should eq([true, true, false, true])
      bundle.initial_target_latents.should eq(target)
      bundle.reference_latents.size.should eq(12 * 64)
      bundle.reference_latents[0].should eq(-4.0_f32)
      bundle.reference_latents[8 * 64].should eq(-5.0_f32)
    ensure
      if Dir.exists?(output_dir)
        Dir.each_child(output_dir) { |path| File.delete(File.join(output_dir, path)) }
        Dir.delete(output_dir)
      end
    end
  end

  it "round-trips two ordered donors as schema v4 while retaining separate latent blocks" do
    output_dir = File.join(Dir.tempdir, "qwen-image21-conditioning-v4-#{Process.pid}-#{Random.rand(1_000_000_000)}")
    reference_shapes = [StaticArray[1, 2, 4], StaticArray[1, 2, 2], StaticArray[1, 4, 2]]
    target = Array(Float32).new(4 * 64, 0.25_f32)
    base_latents = Array(Float32).new(8 * 64, -4.0_f32)
    first_donor = Array(Float32).new(4 * 64, -5.0_f32)
    second_donor = Array(Float32).new(8 * 64, -6.0_f32)
    references = base_latents + first_donor + second_donor
    begin
      manifest_path = ML::QwenImage21::NativeConditioning.write_bundle(
        output_dir, "keep composition and use both ordered donors", 32, 32,
        11_i64, 8, Array(Float32).new(8 * 4096, 0.0_f32), target,
        "float32", "native-pcg32-box-muller",
        valid_mask: Array(Bool).new(8, true),
        image_mask: [true, true, false, true, false, true, true, false],
        reference_latents: references,
        reference_shapes: reference_shapes,
      )
      bundle = ML::GGUF::QwenImage21ConditioningBundle.load(manifest_path)

      JSON.parse(File.read(manifest_path))["schema_version"].as_i.should eq(4)
      bundle.img_shapes.should eq([
        StaticArray[1, 2, 4], StaticArray[1, 2, 2], StaticArray[1, 4, 2], StaticArray[1, 2, 2],
      ])
      bundle.encoder_img_mask.should eq([true, true, false, true, false, true, true, false])
      bundle.initial_target_latents.should eq(target)
      bundle.reference_latents.size.should eq(20 * 64)
      bundle.reference_latents[0].should eq(-4.0_f32)
      bundle.reference_latents[8 * 64].should eq(-5.0_f32)
      bundle.reference_latents[12 * 64].should eq(-6.0_f32)
    ensure
      if Dir.exists?(output_dir)
        Dir.each_child(output_dir) { |path| File.delete(File.join(output_dir, path)) }
        Dir.delete(output_dir)
      end
    end
  end

  it "rejects more than three condition reference shapes when writing a bundle" do
    reference_shapes = Array(StaticArray(Int32, 3)).new(4, StaticArray[1, 2, 2])
    expect_raises(ArgumentError, /at most three valid reference image shapes/) do
      ML::QwenImage21::NativeConditioning.write_bundle(
        File.join(Dir.tempdir, "qwen-image21-conditioning-too-many-#{Process.pid}"),
        "too many images", 32, 32, 1_i64, 1, Array(Float32).new(4096, 0.0_f32),
        Array(Float32).new(4 * 64, 0.0_f32), "float32", "test",
        image_mask: Array(Bool).new(1, true),
        reference_latents: Array(Float32).new(16 * 64, 0.0_f32),
        reference_shapes: reference_shapes,
      )
    end
  end

  it "rejects a reference grid without four latent tokens per placeholder" do
    manifest, payload = qwen_image21_test_conditioning(edit: true, image_mask: Bytes[0, 1])
    expect_raises(ArgumentError, /placeholder count/) do
      ML::GGUF::QwenImage21ConditioningBundle.parse(manifest, payload)
    end
  end

  it "rejects the older Qwen-Image 2x2-packed geometry" do
    manifest, payload = qwen_image21_test_conditioning
    packed = manifest.gsub("\"latent_height\":2", "\"latent_height\":1")
    expect_raises(ArgumentError) do
      ML::GGUF::QwenImage21ConditioningBundle.parse(packed, payload)
    end
  end

  it "rejects truncated and non-finite payloads before denoising" do
    manifest, payload = qwen_image21_test_conditioning
    expect_raises(ArgumentError) do
      ML::GGUF::QwenImage21ConditioningBundle.parse(manifest, payload[0, payload.size - 1])
    end
    corrupt = payload.dup
    IO::ByteFormat::LittleEndian.encode(Float32::NAN, corrupt[0, 4])
    expect_raises(ArgumentError) do
      ML::GGUF::QwenImage21ConditioningBundle.parse(manifest, corrupt)
    end
  end
end

baseline_ab_manifest = ENV["QWEN_IMAGE21_AB_BASELINE_MANIFEST"]?
native_ab_manifest = ENV["QWEN_IMAGE21_AB_NATIVE_MANIFEST"]?
raise ArgumentError.new("set both QWEN_IMAGE21_AB_*_MANIFEST variables") if baseline_ab_manifest.nil? != native_ab_manifest.nil?

if baseline_ab_manifest && native_ab_manifest
  describe "optional real Qwen-Image 2.1 conditioning A/B handoff" do
    it "loads both bundles with identical masks and initial latents" do
      baseline = ML::GGUF::QwenImage21ConditioningBundle.load(baseline_ab_manifest)
      native = ML::GGUF::QwenImage21ConditioningBundle.load(native_ab_manifest)

      native.prompt.should eq(baseline.prompt)
      native.seed.should eq(baseline.seed)
      native.model_revision.should eq(baseline.model_revision)
      native.image_width.should eq(baseline.image_width)
      native.image_height.should eq(baseline.image_height)
      native.img_shapes.should eq(baseline.img_shapes)
      native.encoder_hidden_states_mask.should eq(baseline.encoder_hidden_states_mask)
      native.encoder_img_mask.should eq(baseline.encoder_img_mask)
      native.initial_target_latents.should eq(baseline.initial_target_latents)
      native.encoder_hidden_states.size.should eq(10 * 4096)
      native.encoder_hidden_states.should_not eq(baseline.encoder_hidden_states)
    end
  end
end
