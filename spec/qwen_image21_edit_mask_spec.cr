require "./spec_helper"
require "../src/ml/models/qwen_image21/edit_mask"

describe "Grayscale PNG masks" do
  it "round-trips coverage samples and rejects color samples" do
    mask = Bytes[0, 64, 192, 255, 1, 254]
    File.tempfile("edit-mask", ".png") do |file|
      ML::PNG.write_gray8(file.path, mask, 3, 2)
      ML::PNG.read_gray8(file.path).should eq({pixels: mask, width: 3, height: 2})
      expect_raises(ArgumentError, /RGB or RGBA/) { ML::PNG.read_rgba(file.path) }
      ML::PNG.write(file.path, [1_u8, 2_u8, 3_u8], 1, 1)
      expect_raises(ArgumentError, /grayscale/) { ML::PNG.read_gray8(file.path) }
    end
  end
end

describe ML::QwenImage21::EditMask do
  it "preserves zero-coverage RGBA, replaces full coverage, and blends fractional coverage" do
    source = Bytes[17, 91, 203, 0, 19, 37, 205, 17, 0, 255, 32, 0, 7, 9, 11, 13]
    mask = Bytes[0, 255, 128, 0]
    edit = ML::QwenImage21::EditMask.new({pixels: source, width: 2, height: 2},
      {pixels: mask, width: 2, height: 2})
    candidate = Bytes[9, 10, 11, 255, 7, 6, 5, 4, 255, 0, 192, 201, 2, 3, 4, 0].to_a

    directory = File.tempname("qwen-image21-edit-mask")
    Dir.mkdir(directory)
    begin
      edit.save(directory)
      loaded = ML::QwenImage21::EditMask.load(directory)
      loaded.check_output_geometry!(2, 2)
      expect_raises(ArgumentError, /decoded output/) { loaded.check_output_geometry!(1, 4) }
      expect_raises(ArgumentError, /RGBA byte count/) { loaded.apply!([1_u8]) }
      loaded.apply!(candidate)
    ensure
      File.delete?(File.join(directory, "edit-source.png"))
      File.delete?(File.join(directory, "edit-mask.png"))
      Dir.delete(directory)
    end

    candidate.should eq(Bytes[17, 91, 203, 0, 7, 6, 5, 4, 128, 127, 112, 101, 7, 9, 11, 13].to_a)
  end

  it "rejects a mask with different geometry even when the pixel counts agree" do
    expect_raises(ArgumentError, /dimensions must match the source/) do
      ML::QwenImage21::EditMask.new({pixels: Bytes.new(16), width: 2, height: 2},
        {pixels: Bytes.new(4), width: 4, height: 1})
    end
  end
end
