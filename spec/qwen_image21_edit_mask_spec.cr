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
      expect_raises(ArgumentError, /RGBA byte count/) { loaded.compose([1_u8]) }
      candidate = loaded.compose(candidate)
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

describe "Native edit context windows" do
  it "crops the condition and pastes the result at odd offsets without changing any zero-mask bytes" do
    width, height = 289, 319
    source = Bytes.new(width * height * 4) { |i| (i % 251).to_u8 }
    mask = Bytes.new(width * height)
    full_pixel = 19 * width + 13
    soft_pixel = (19 + 255) * width + 13 + 255
    mask[full_pixel] = 255_u8
    mask[soft_pixel] = 128_u8
    edit = ML::QwenImage21::EditMask.new({pixels: source, width: width, height: height},
      {pixels: mask, width: width, height: height}, "13,19,256,256")
    directory = File.tempname("qwen-edit-window")
    Dir.mkdir(directory)
    begin
      edit.save(directory)
      loaded = ML::QwenImage21::EditMask.load(directory)
      cropped = loaded.source_for_conditioning
      cropped[:width].should eq(256)
      cropped[:height].should eq(256)
      cropped[:pixels][0, 4].should eq(source[full_pixel * 4, 4])
      cropped[:pixels][-4, 4].should eq(source[soft_pixel * 4, 4])
      expect_raises(ArgumentError, /decoded output/) { loaded.check_output_geometry!(width, height) }
      loaded.check_output_geometry!(256, 256)
      candidate = Array(UInt8).new(256 * 256 * 4, 242_u8)
      output = loaded.compose(candidate)
      expected = source.dup
      4.times do |channel|
        expected[4 * full_pixel + channel] = 242_u8
        index = 4 * soft_pixel + channel
        expected[index] = ((source[index].to_i32 * 127 + 242 * 128 + 127) // 255).to_u8
      end
      output.should eq(expected.to_a)
    ensure
      Dir.children(directory).each { |name| File.delete(File.join(directory, name)) }
      Dir.delete(directory)
    end
  end

  it "moves auto against source edges and keeps soft mask samples inside" do
    width, height = 641, 385
    source = Bytes.new(width * height * 4)
    mask = Bytes.new(width * height)
    mask[(height - 1) * width + width - 1] = 1_u8
    mask[(height - 100) * width + width - 101] = 255_u8
    edit = ML::QwenImage21::EditMask.new({pixels: source, width: width, height: height},
      {pixels: mask, width: width, height: height}, "auto")
    edit.window.to_s.should eq("385,129,256,256")
  end

  it "rejects a clipped mask, malformed windows and an empty auto selection" do
    source = {pixels: Bytes.new(320 * 320 * 4), width: 320, height: 320}
    mask = {pixels: Bytes.new(320 * 320), width: 320, height: 320}
    expect_raises(ArgumentError, /nonempty mask/) { ML::QwenImage21::EditMask.new(source, mask, "auto") }
    mask[:pixels][0] = 1_u8
    expect_raises(ArgumentError, /mask must fit/) { ML::QwenImage21::EditMask.new(source, mask, "1,0,256,256") }
    expect_raises(ArgumentError, /divisible by 32/) { ML::QwenImage21::EditMask.new(source, mask, "0,0,255,256") }
    expect_raises(ArgumentError, /must fit inside/) { ML::QwenImage21::EditMask.new(source, mask, "2147483647,0,256,256") }
    expect_raises(ArgumentError, /x,y,width,height/) { ML::QwenImage21::EditMask.new(source, mask, "0xA,0,256,256") }
  end
end
