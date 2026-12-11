require "./png"

module ML::PNG
  private SIGNATURE = Bytes[137_u8, 80_u8, 78_u8, 71_u8, 13_u8, 10_u8, 26_u8, 10_u8]
  alias Raster = NamedTuple(pixels: Bytes, width: Int32, height: Int32)

  # Preserve straight alpha and unmodified color samples for model input.
  def read_rgba(path : String, *, max_side : Int32 = 4096) : Raster
    read_samples(path, max_side, grayscale: false)
  end

  # Read grayscale values directly, without alpha or color conversion.
  def read_gray8(path : String, *, max_side : Int32 = 4096) : Raster
    read_samples(path, max_side, grayscale: true)
  end

  private def read_samples(path : String, max_side : Int32, *, grayscale : Bool) : Raster
    width = height = channels = 0
    compressed = IO::Memory.new
    File.open(path, "rb") do |file|
      # Bound allocations even for invalid chunks in a small declared image.
      if file.size > 128 * 1024 * 1024
        raise ArgumentError.new("PNG file is too large")
      end
      signature = Bytes.new(SIGNATURE.size)
      file.read_fully(signature)
      raise ArgumentError.new("invalid PNG signature") unless signature == SIGNATURE

      kind, header = read_chunk(file)
      unless kind == "IHDR" && header.size == 13
        raise ArgumentError.new("PNG must begin with a valid IHDR chunk")
      end
      raw_width = IO::ByteFormat::BigEndian.decode(UInt32, header[0, 4])
      raw_height = IO::ByteFormat::BigEndian.decode(UInt32, header[4, 4])
      unless raw_width.in?(1..max_side) && raw_height.in?(1..max_side)
        raise ArgumentError.new("PNG dimensions exceed the supported range")
      end
      width, height = raw_width.to_i32, raw_height.to_i32
      color_type = header[9]
      valid_color = grayscale ? color_type == 0 : color_type.in?({2, 6})
      unless header[8] == 8 && valid_color && header[10, 3] == Bytes[0, 0, 0]
        color_label = grayscale ? "grayscale" : "RGB or RGBA"
        raise ArgumentError.new("expected non-interlaced 8-bit #{color_label} PNG")
      end
      channels = grayscale ? 1 : (color_type == 6 ? 4 : 3)

      loop do
        kind, data = read_chunk(file)
        case kind
        when "IDAT"
          compressed.write(data)
        when "PLTE"
          # PNG permits an optional suggested palette for truecolor images.
        when "IEND"
          unless data.empty? && file.read_byte.nil?
            raise ArgumentError.new("invalid PNG end")
          end
          break
        when "tRNS"
          raise ArgumentError.new("PNG transparency chunks are unsupported")
        else
          unless kind.to_slice[0].bit(5) == 1
            raise ArgumentError.new("unsupported PNG critical chunk")
          end
        end
      end
    end

    row_bytes = width * channels
    stride = row_bytes + 1
    filtered = Bytes.new(height * stride)
    compressed.rewind
    Compress::Zlib::Reader.open(compressed) do |reader|
      reader.read_fully(filtered)
      raise ArgumentError.new("PNG decoded data exceeds its dimensions") unless reader.read_byte.nil?
    end
    height.times do |row|
      offset = row * stride
      filter = filtered[offset]
      raise ArgumentError.new("invalid PNG scanline filter") unless filter <= 4
      next if filter == 0

      row_bytes.times do |column|
        index = offset + 1 + column
        left = column >= channels ? filtered[index - channels].to_i32 : 0
        up = row > 0 ? filtered[index - stride].to_i32 : 0
        upper_left = row > 0 && column >= channels ? filtered[index - stride - channels].to_i32 : 0
        predictor = case filter
                    when 1 then left
                    when 2 then up
                    when 3 then (left + up) // 2
                    else        paeth(left, up, upper_left)
                    end
        filtered[index] &+= predictor.to_u8
      end
    end

    output_channels = grayscale ? 1 : 4
    pixels = Bytes.new(width * height * output_channels, 255_u8)
    height.times do |row|
      scanline = filtered[row * stride + 1, row_bytes]
      if channels == output_channels
        pixels[row * row_bytes, row_bytes].copy_from(scanline)
      else
        width.times do |column|
          pixels[(row * width + column) * 4, 3].copy_from(scanline[column * 3, 3])
        end
      end
    end
    {pixels: pixels, width: width, height: height}
  end

  private def read_chunk(file : File) : {String, Bytes}
    length = file.read_bytes(UInt32, IO::ByteFormat::BigEndian)
    if length.to_i64 + 8 > file.size - file.pos
      raise ArgumentError.new("truncated PNG chunk")
    end
    kind = Bytes.new(4)
    file.read_fully(kind)
    data = Bytes.new(length.to_i32)
    file.read_fully(data)
    expected = file.read_bytes(UInt32, IO::ByteFormat::BigEndian)
    checksum = Digest::CRC32.update(kind, Digest::CRC32.initial)
    checksum = Digest::CRC32.update(data, checksum) unless data.empty?
    raise ArgumentError.new("PNG chunk checksum mismatch") unless expected == checksum
    {String.new(kind), data}
  end

  private def paeth(left : Int32, up : Int32, upper_left : Int32) : Int32
    estimate = left + up - upper_left
    left_distance = (estimate - left).abs
    up_distance = (estimate - up).abs
    upper_left_distance = (estimate - upper_left).abs
    return left if left_distance <= up_distance && left_distance <= upper_left_distance
    up_distance <= upper_left_distance ? up : upper_left
  end
end
