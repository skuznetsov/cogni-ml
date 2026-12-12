require "./spec_helper"
require "../src/ml/core/png_decode"
require "../src/ml/models/qwen_image21/studio/hair_matte"

private def hair_matte_records(pairs : Array(Tuple(UInt32, UInt32))) : Bytes
  io = IO::Memory.new
  pairs.each do |mixed, selected|
    io.write_bytes(mixed, IO::ByteFormat::LittleEndian)
    io.write_bytes(selected, IO::ByteFormat::LittleEndian)
  end
  io.to_slice.dup
end

private def hair_matte_raster(width : Int32, height : Int32, value : UInt8 = 0_u8) : ML::PNG::Raster
  {pixels: Bytes.new(width * height * 4, value), width: width, height: height}
end

describe ML::QwenImage21::Studio::HairMatteReferences do
  it "transfers signed native color shifts and preserves every unreferenced byte" do
    source_pixels = Bytes.new(4 * 2 * 4, 0_u8)
    8.times do |pixel|
      offset = pixel * 4
      source_pixels[offset, 4].copy_from(Bytes[40_u8, 50_u8, 60_u8, 255_u8])
    end
    source_pixels[0, 4].copy_from(Bytes[10_u8, 20_u8, 30_u8, 255_u8])
    source_pixels[4, 4].copy_from(Bytes[100_u8, 120_u8, 140_u8, 255_u8])
    source_pixels[8, 4].copy_from(Bytes[7_u8, 8_u8, 9_u8, 0_u8]) # hidden transparent RGB
    source_pixels[16, 4].copy_from(Bytes[255_u8, 100_u8, 80_u8, 255_u8])
    source_pixels[20, 4].copy_from(Bytes[5_u8, 120_u8, 140_u8, 255_u8])
    source = {pixels: source_pixels, width: 4, height: 2}

    mask_pixels = Bytes.new(8, 0_u8)
    mask_pixels[0] = 255_u8
    mask_pixels[1] = 128_u8
    mask_pixels[4] = 255_u8
    mask_pixels[5] = 128_u8
    mask = {pixels: mask_pixels, width: 4, height: 2}

    output_pixels = Bytes.new(4 * 2 * 4) { |index| (index * 7).to_u8 }
    output_pixels[0, 4].copy_from(Bytes[210_u8, 120_u8, 0_u8, 33_u8])
    output_pixels[4, 4].copy_from(Bytes[1_u8, 2_u8, 3_u8, 44_u8])
    output_pixels[8, 4].copy_from(Bytes[200_u8, 201_u8, 202_u8, 203_u8])
    output_pixels[16, 4].copy_from(Bytes[0_u8, 100_u8, 255_u8, 77_u8])
    output_pixels[20, 4].copy_from(Bytes[220_u8, 221_u8, 222_u8, 223_u8])
    original_output = output_pixels.dup
    output = {pixels: output_pixels, width: 4, height: 2}

    matte = ML::QwenImage21::Studio::HairMatteReferences.new(
      hair_matte_records([{1_u32, 0_u32}, {5_u32, 4_u32}]), source, mask)
    matte.apply!(source, mask, output)

    # 128/255 of the selected RGB delta is rounded with its sign preserved.
    output_pixels[4, 4].should eq(Bytes[200_u8, 170_u8, 125_u8, 255_u8])
    # The negative red shift reaches below zero and is clamped.
    output_pixels[20].should eq(0_u8)
    output_pixels[23].should eq(255_u8)
    expected = original_output.dup
    expected[4, 4].copy_from(output_pixels[4, 4])
    expected[20, 4].copy_from(output_pixels[20, 4])
    output_pixels.should eq(expected)
  end

  it "rejects incomplete records, out of bounds indexes, and unsorted or duplicate mixed pixels" do
    source = hair_matte_raster(40, 1, 255_u8)
    mask = {pixels: Bytes.new(40, 0_u8), width: 40, height: 1}
    mask[:pixels][0] = 255_u8
    mask[:pixels][1] = 128_u8
    mask[:pixels][2] = 128_u8
    mask[:pixels][33] = 128_u8

    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(Bytes[1_u8], source, mask)
    end
    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(hair_matte_records([{40_u32, 0_u32}]), source, mask)
    end
    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(hair_matte_records([{1_u32, 40_u32}]), source, mask)
    end
    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(hair_matte_records([{2_u32, 0_u32}, {1_u32, 0_u32}]), source, mask)
    end
    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(hair_matte_records([{1_u32, 0_u32}, {1_u32, 0_u32}]), source, mask)
    end
    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(hair_matte_records([{33_u32, 0_u32}]), source, mask)
    end
  end

  it "requires partial mixed coverage, a fully selected opaque neighbor, and opaque source pixels" do
    source = hair_matte_raster(4, 1, 20_u8)
    source[:pixels][3] = 255_u8
    source[:pixels][7] = 255_u8
    source[:pixels][11] = 255_u8
    source[:pixels][15] = 255_u8
    mask = {pixels: Bytes[255_u8, 128_u8, 0_u8, 255_u8], width: 4, height: 1}

    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(hair_matte_records([{0_u32, 3_u32}]), source, mask)
    end
    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(hair_matte_records([{2_u32, 0_u32}]), source, mask)
    end
    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(hair_matte_records([{1_u32, 2_u32}]), source, mask)
    end

    source[:pixels][7] = 0_u8
    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(hair_matte_records([{1_u32, 0_u32}]), source, mask)
    end
    source[:pixels][7] = 255_u8
    source[:pixels][3] = 0_u8
    expect_raises(ArgumentError) do
      ML::QwenImage21::Studio::HairMatteReferences.new(hair_matte_records([{1_u32, 0_u32}]), source, mask)
    end
  end
end
