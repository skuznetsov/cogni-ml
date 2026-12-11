require "../../core/png_decode"

module ML::QwenImage21
  class EditMask
    private SOURCE_FILE = "edit-source.png"
    private MASK_FILE   = "edit-mask.png"

    def initialize(@source : ML::PNG::Raster, @mask : ML::PNG::Raster)
      unless @mask[:width] == @source[:width] && @mask[:height] == @source[:height]
        raise ArgumentError.new("edit mask dimensions must match the source image")
      end
      pixel_count = @source[:width].to_i64 * @source[:height]
      unless @source[:width] > 0 && @source[:height] > 0 &&
             @source[:pixels].size.to_i64 // 4 == pixel_count && @source[:pixels].size % 4 == 0 &&
             @mask[:pixels].size == pixel_count
        raise ArgumentError.new("invalid edit mask or source byte count")
      end
    end

    def self.load(directory : String) : self
      new(ML::PNG.read_rgba(File.join(directory, SOURCE_FILE)),
        ML::PNG.read_gray8(File.join(directory, MASK_FILE)))
    end

    def save(directory : String) : Nil
      ML::PNG.write(File.join(directory, SOURCE_FILE), @source[:pixels].to_a, @source[:width], @source[:height], alpha: true)
      ML::PNG.write_gray8(File.join(directory, MASK_FILE), @mask[:pixels], @mask[:width], @mask[:height])
    end

    def check_output_geometry!(width : Int32, height : Int32) : Nil
      unless width == @source[:width] && height == @source[:height]
        raise ArgumentError.new("edit mask dimensions must match the decoded output")
      end
    end

    # Composite straight RGBA samples. Zero coverage copies complete pixels,
    # including RGB values hidden by a zero source alpha.
    def apply!(candidate : Array(UInt8)) : Nil
      source = @source[:pixels]
      unless candidate.size == source.size
        raise ArgumentError.new("decoded RGBA byte count does not match the edit source")
      end
      candidate_pixels = candidate.to_unsafe.to_slice(candidate.size)
      @mask[:pixels].each_with_index do |coverage, pixel|
        next if coverage == 255_u8
        offset = pixel * 4
        if coverage == 0_u8
          candidate_pixels[offset, 4].copy_from(source[offset, 4])
          next
        end

        weight = coverage.to_i32
        4.times do |channel|
          index = offset + channel
          original = source[index].to_i32
          edited = candidate[index].to_i32
          candidate[index] = ((original * (255 - weight) + edited * weight + 127) // 255).to_u8
        end
      end
    end
  end
end
