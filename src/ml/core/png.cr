require "compress/zlib"
require "digest/crc32"

module ML::PNG
  extend self

  # Write interleaved 8-bit RGB or RGBA pixels in top-to-bottom row order.
  def write(path : String, pixels : Array(UInt8), width : Int32, height : Int32, *, alpha : Bool = false) : Nil
    write_samples(path, pixels.to_unsafe.to_slice(pixels.size), width, height, alpha ? 4 : 3, alpha ? 6_u8 : 2_u8)
  end

  def write_gray8(path : String, pixels : Bytes, width : Int32, height : Int32) : Nil
    write_samples(path, pixels, width, height, 1, 0_u8)
  end

  private def write_samples(path : String, pixels : Bytes, width : Int32, height : Int32,
                            channels : Int32, color_type : UInt8) : Nil
    unless width > 0 && height > 0
      raise ArgumentError.new("PNG dimensions must be positive")
    end

    stride = width.to_i64 * channels + 1
    if stride > Int32::MAX // height || pixels.size.to_i64 != (stride - 1) * height
      raise ArgumentError.new("PNG pixel count does not match its dimensions and color type")
    end

    row_bytes = stride.to_i32 - 1
    filtered = Bytes.new(stride.to_i32 * height)
    height.times do |row|
      destination = row * stride.to_i32 + 1 # PNG filter None
      (filtered.to_unsafe + destination).copy_from(pixels.to_unsafe + row * row_bytes, row_bytes)
    end

    compressed = IO::Memory.new
    Compress::Zlib::Writer.open(compressed, level: Compress::Zlib::BEST_SPEED) do |writer|
      writer.write(filtered)
    end

    header = IO::Memory.new
    header.write_bytes(width.to_u32, IO::ByteFormat::BigEndian)
    header.write_bytes(height.to_u32, IO::ByteFormat::BigEndian)
    header.write(Bytes[8_u8, color_type, 0_u8, 0_u8, 0_u8])
    File.open(path, "wb") do |file|
      file.write(Bytes[137_u8, 80_u8, 78_u8, 71_u8, 13_u8, 10_u8, 26_u8, 10_u8])
      write_chunk(file, "IHDR", header.to_slice)
      write_chunk(file, "IDAT", compressed.to_slice)
      write_chunk(file, "IEND", Bytes.empty)
    end
  end

  private def write_chunk(file : File, kind : String, data : Bytes) : Nil
    file.write_bytes(data.size.to_u32, IO::ByteFormat::BigEndian)
    kind_bytes = kind.to_slice
    file.write(kind_bytes)
    file.write(data)
    checksum = Digest::CRC32.update(kind_bytes, Digest::CRC32.initial)
    checksum = Digest::CRC32.update(data, checksum) unless data.empty?
    file.write_bytes(checksum, IO::ByteFormat::BigEndian)
  end
end
