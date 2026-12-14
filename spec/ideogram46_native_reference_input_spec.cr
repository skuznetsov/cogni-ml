require "spec"
require "../src/ml/core/png"
require "../src/ml/models/ideogram46/native_reference_input"

describe ML::Ideogram46::NativeReferenceInput do
  it "packs the base clean block before the optional donor clean block" do
    base = Array(Float32).new(ML::Ideogram46::NativeReferenceInput::FEATURES_PER_REFERENCE, 0_f32)
    donor = Array(Float32).new(ML::Ideogram46::NativeReferenceInput::FEATURES_PER_REFERENCE, 0_f32)
    base[0] = 1_f32
    base[-1] = 2_f32
    donor[0] = 3_f32
    donor[-1] = 4_f32

    packed = ML::Ideogram46::NativeReferenceInput.pack_features(base, donor).not_nil!
    packed.size.should eq(2 * ML::Ideogram46::NativeReferenceInput::FEATURES_PER_REFERENCE)
    packed[0].should eq(1_f32)
    packed[ML::Ideogram46::NativeReferenceInput::FEATURES_PER_REFERENCE - 1].should eq(2_f32)
    packed[ML::Ideogram46::NativeReferenceInput::FEATURES_PER_REFERENCE].should eq(3_f32)
    packed[-1].should eq(4_f32)
  end

  it "packs two ordered donors after the base clean block" do
    block = ML::Ideogram46::NativeReferenceInput::FEATURES_PER_REFERENCE
    base = Array(Float32).new(block, 1_f32)
    first = Array(Float32).new(block, 2_f32)
    second = Array(Float32).new(block, 3_f32)

    packed = ML::Ideogram46::NativeReferenceInput.pack_features(base, [first, second]).not_nil!
    packed.size.should eq(3 * block)
    packed[0].should eq(1_f32)
    packed[block - 1].should eq(1_f32)
    packed[block].should eq(2_f32)
    packed[2 * block - 1].should eq(2_f32)
    packed[2 * block].should eq(3_f32)
    packed[-1].should eq(3_f32)
  end

  it "rejects more than two donor blocks" do
    block = ML::Ideogram46::NativeReferenceInput::FEATURES_PER_REFERENCE
    base = Array(Float32).new(block, 0_f32)
    donors = Array.new(3) { Array(Float32).new(block, 0_f32) }
    expect_raises(ArgumentError, "at most two donor") do
      ML::Ideogram46::NativeReferenceInput.pack_features(base, donors)
    end
  end

  it "keeps the base-only block unchanged" do
    base = Array(Float32).new(ML::Ideogram46::NativeReferenceInput::FEATURES_PER_REFERENCE, 0_f32)
    base[7] = 0.25_f32
    ML::Ideogram46::NativeReferenceInput.pack_features(base, nil).should be(base)
  end

  it "rejects a donor block without a base block" do
    donor = Array(Float32).new(ML::Ideogram46::NativeReferenceInput::FEATURES_PER_REFERENCE, 0_f32)
    expect_raises(ArgumentError, "base edit reference") do
      ML::Ideogram46::NativeReferenceInput.pack_features(nil, donor)
    end
  end

  it "reads a prepared 512-square donor as RGBA without changing its pixels" do
    path = File.tempname("ideogram46-donor")
    begin
      pixels = Array(UInt8).new(512 * 512 * 3) do |index|
        case index % 3
        when 0 then 31_u8
        when 1 then 79_u8
        else        127_u8
        end
      end
      ML::PNG.write(path, pixels, 512, 512)

      rgba = ML::Ideogram46::NativeReferenceInput.read_donor_png(path)
      rgba.size.should eq(512 * 512 * 4)
      rgba[0, 4].should eq(Bytes[31_u8, 79_u8, 127_u8, 255_u8])
    ensure
      File.delete(path) if File.exists?(path)
    end
  end

  it "rejects donor geometry outside 512 square" do
    path = File.tempname("ideogram46-donor-invalid")
    begin
      ML::PNG.write(path, [1_u8, 2_u8, 3_u8], 1, 1)
      expect_raises(ArgumentError, "512×512") do
        ML::Ideogram46::NativeReferenceInput.read_donor_png(path)
      end
    ensure
      File.delete(path) if File.exists?(path)
    end
  end
end
