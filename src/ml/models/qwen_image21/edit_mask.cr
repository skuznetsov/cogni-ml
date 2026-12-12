require "../../core/png_decode"

module ML::QwenImage21
  record EditWindow, x : Int32, y : Int32, width : Int32, height : Int32 do
    def to_s(io : IO) : Nil
      io << x << ',' << y << ',' << width << ',' << height
    end
  end

  class EditMask
    private SOURCE_FILE     = "edit-source.png"
    private MASK_FILE       = "edit-mask.png"
    private WINDOW_FILE     = "edit-window.txt"
    private GRID            =     32
    private MIN_PIXELS      = 65_536
    private AUTO_MARGIN     =     64
    private AUTO_TARGET_MIN =    256

    getter window : EditWindow

    def initialize(@source : ML::PNG::Raster, @mask : ML::PNG::Raster, window_arg : String? = nil, *, auto_size : Int32? = nil)
      unless @mask[:width] == width && @mask[:height] == height
        raise ArgumentError.new("edit mask dimensions must match the source image")
      end
      pixel_count = width.to_i64 * height
      unless width > 0 && height > 0 && @source[:pixels].size == pixel_count * 4 && @mask[:pixels].size == pixel_count
        raise ArgumentError.new("invalid edit mask or source byte count")
      end

      @window = if window_arg
                  bounds = mask_bounds
                  resolved = window_arg == "auto" ? automatic_window(bounds, auto_size) : parse_window(window_arg)
                  validate_window!(resolved, bounds)
                  resolved
                else
                  EditWindow.new(0, 0, width, height)
                end
    end

    def self.load(directory : String) : self
      path = File.join(directory, WINDOW_FILE)
      window = File.file?(path) ? File.read(path).strip : nil
      new(ML::PNG.read_rgba(File.join(directory, SOURCE_FILE)),
        ML::PNG.read_gray8(File.join(directory, MASK_FILE)), window)
    end

    def width : Int32
      @source[:width]
    end

    def height : Int32
      @source[:height]
    end

    def source_for_conditioning : ML::PNG::Raster
      return @source if full_frame?

      pixels = Bytes.new(@window.width * @window.height * 4)
      row_bytes = @window.width * 4
      @window.height.times do |y|
        offset = ((@window.y + y) * width + @window.x) * 4
        pixels[y * row_bytes, row_bytes].copy_from(@source[:pixels][offset, row_bytes])
      end
      {pixels: pixels, width: @window.width, height: @window.height}
    end

    def save(directory : String) : Nil
      ML::PNG.write(File.join(directory, SOURCE_FILE), @source[:pixels].to_a, width, height, alpha: true)
      ML::PNG.write_gray8(File.join(directory, MASK_FILE), @mask[:pixels], width, height)
      File.write(File.join(directory, WINDOW_FILE), @window.to_s + "\n") unless full_frame?
    end

    def check_output_geometry!(width : Int32, height : Int32) : Nil
      unless width == @window.width && height == @window.height
        raise ArgumentError.new("edit context dimensions must match the decoded output")
      end
    end

    # Begin with the original straight RGBA samples, including RGB values
    # hidden by zero alpha. Only pixels with nonzero coverage are written.
    def compose(candidate : Array(UInt8)) : Array(UInt8)
      unless candidate.size == @window.width * @window.height * 4
        raise ArgumentError.new("decoded RGBA byte count does not match the edit context")
      end

      output = @source[:pixels].to_a
      @window.height.times do |y|
        full_row = (@window.y + y) * width + @window.x
        crop_row = y * @window.width
        @window.width.times do |x|
          coverage = @mask[:pixels][full_row + x].to_i32
          next if coverage == 0

          original = (full_row + x) * 4
          edited = (crop_row + x) * 4
          4.times do |channel|
            source_value = output[original + channel].to_i32
            edited_value = candidate[edited + channel].to_i32
            output[original + channel] = ((source_value * (255 - coverage) + edited_value * coverage + 127) // 255).to_u8
          end
        end
      end
      output
    end

    private def full_frame? : Bool
      @window.width == width && @window.height == height
    end

    private def mask_bounds : EditWindow?
      left, top, right, bottom = width, height, -1, -1
      @mask[:pixels].each_with_index do |value, pixel|
        next if value == 0
        y, x = pixel.divmod(width)
        left = Math.min(left, x)
        top = Math.min(top, y)
        right = Math.max(right, x)
        bottom = Math.max(bottom, y)
      end
      return nil if right < 0
      EditWindow.new(left, top, right - left + 1, bottom - top + 1)
    end

    private def parse_window(argument : String) : EditWindow
      fields = argument.split(',')
      unless fields.size == 4 && fields.all? { |field| /\A[0-9]+\z/.matches?(field) && field.to_i? }
        raise ArgumentError.new("context window must be auto or x,y,width,height")
      end
      EditWindow.new(fields[0].to_i, fields[1].to_i, fields[2].to_i, fields[3].to_i)
    end

    private def automatic_window(bounds : EditWindow?, fixed_size : Int32?) : EditWindow
      raise ArgumentError.new("auto context window requires a nonempty mask") unless bounds

      if fixed_size
        unless fixed_size > 0 && fixed_size <= width && fixed_size <= height
          raise ArgumentError.new("source must contain the #{fixed_size}x#{fixed_size} native context window")
        end
        return centered_window(bounds, fixed_size, fixed_size)
      end

      max_width, max_height = width // GRID * GRID, height // GRID * GRID
      crop_width = Math.min(max_width, align(Math.max(AUTO_TARGET_MIN, bounds.width + AUTO_MARGIN * 2)))
      crop_height = Math.min(max_height, align(Math.max(AUTO_TARGET_MIN, bounds.height + AUTO_MARGIN * 2)))
      if crop_width == 0 || crop_height == 0 || max_width * max_height < MIN_PIXELS
        raise ArgumentError.new("source cannot fit the minimum native context window")
      end
      if crop_width * crop_height < MIN_PIXELS
        crop_width = Math.min(max_width, align((MIN_PIXELS + crop_height - 1) // crop_height))
        crop_height = Math.max(crop_height, align((MIN_PIXELS + crop_width - 1) // crop_width))
      end

      centered_window(bounds, crop_width, crop_height)
    end

    private def centered_window(bounds : EditWindow, crop_width : Int32, crop_height : Int32) : EditWindow
      x = (bounds.x + (bounds.width - crop_width) // 2).clamp(0, width - crop_width)
      y = (bounds.y + (bounds.height - crop_height) // 2).clamp(0, height - crop_height)
      EditWindow.new(x, y, crop_width, crop_height)
    end

    private def align(size : Int32) : Int32
      (size + GRID - 1) // GRID * GRID
    end

    private def validate_window!(window : EditWindow, bounds : EditWindow?) : Nil
      right = window.x.to_i64 + window.width
      bottom = window.y.to_i64 + window.height
      unless right <= width && bottom <= height
        raise ArgumentError.new("context window must fit inside the source image")
      end
      unless window.width.divisible_by?(GRID) && window.height.divisible_by?(GRID) &&
             window.width.to_i64 * window.height >= MIN_PIXELS
        raise ArgumentError.new("context window must have sides divisible by #{GRID} and at least #{MIN_PIXELS} pixels")
      end
      if bounds && (bounds.x < window.x || bounds.y < window.y ||
         bounds.x + bounds.width > right || bounds.y + bounds.height > bottom)
        raise ArgumentError.new("the entire nonzero mask must fit in the context window")
      end
    end
  end
end
