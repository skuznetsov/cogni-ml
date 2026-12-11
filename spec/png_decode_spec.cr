require "./spec_helper"
require "../src/ml/core/png_decode"

private def write_test_png_chunk(file : IO, kind : String, data : Bytes)
  file.write_bytes(data.size.to_u32, IO::ByteFormat::BigEndian)
  file.write(kind.to_slice)
  file.write(data)
  file.write_bytes(Digest::CRC32.checksum(kind.to_slice + data), IO::ByteFormat::BigEndian)
end

describe ML::PNG do
  it "preserves straight RGBA through all scanline filters and split IDAT chunks" do
    scanlines = Bytes[
      0, 10, 20, 30, 40, 50, 60, 70, 80,
      1, 11, 21, 31, 41, 40, 40, 40, 40,
      2, 1, 1, 1, 1, 1, 1, 1, 1,
      3, 7, 12, 17, 22, 21, 21, 21, 21,
      4, 243, 233, 223, 213, 203, 233, 223, 213,
    ]
    compressed = IO::Memory.new
    Compress::Zlib::Writer.open(compressed) { |writer| writer.write(scanlines) }
    data = compressed.to_slice
    file = File.tempfile("png-decode", ".png")
    begin
      file.write(Bytes[137, 80, 78, 71, 13, 10, 26, 10])
      write_test_png_chunk(file, "IHDR", Bytes[0, 0, 0, 2, 0, 0, 0, 5, 8, 6, 0, 0, 0])
      write_test_png_chunk(file, "IDAT", data[0, 5])
      write_test_png_chunk(file, "IDAT", data[5..])
      write_test_png_chunk(file, "IEND", Bytes.empty)
      file.flush
      decoded = ML::PNG.read_rgba(file.path)
      {decoded[:width], decoded[:height]}.should eq({2, 5})
      decoded[:pixels].should eq(Bytes[
        10, 20, 30, 40, 50, 60, 70, 80,
        11, 21, 31, 41, 51, 61, 71, 81,
        12, 22, 32, 42, 52, 62, 72, 82,
        13, 23, 33, 43, 53, 63, 73, 83,
        0, 0, 0, 0, 0, 0, 0, 0,
      ])
    ensure
      file.delete
    end
  end

  it "adds opaque alpha when reading an RGB PNG" do
    file = File.tempfile("png-rgb", ".png")
    begin
      ML::PNG.write(file.path, [21_u8, 63_u8, 210_u8, 65_u8, 199_u8, 103_u8], 2, 1)
      ML::PNG.read_rgba(file.path)[:pixels].should eq(Bytes[21, 63, 210, 255, 65, 199, 103, 255])
    ensure
      file.delete
    end
  end
end
