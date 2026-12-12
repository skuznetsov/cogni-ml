module ML::QwenImage21::Studio
  # Sparse references from a mixed hair pixel to a fully selected nearby
  # pixel whose native color shift should be transferred to the hair.
  class HairMatteReferences
    RECORD_BYTES = 8
    MAX_BYTES    = 16 * 1024 * 1024
    MAX_DISTANCE = 32

    @records : Bytes

    def initialize(records : Bytes, source : ML::PNG::Raster, mask : ML::PNG::Raster)
      raise ArgumentError.new("hair matte references are too large") if records.size > MAX_BYTES
      raise ArgumentError.new("hair matte references must contain 8-byte records") unless records.size % RECORD_BYTES == 0

      @records = records.dup
      validate!(source, mask)
    end

    # Apply the selected-pixel RGB delta to each mixed pixel. All unreferenced
    # output bytes remain exactly as decoded from the native PNG.
    def apply!(source : ML::PNG::Raster, mask : ML::PNG::Raster, output : ML::PNG::Raster) : Nil
      validate!(source, mask)
      unless output[:width] == source[:width] && output[:height] == source[:height] &&
             output[:pixels].size == source[:pixels].size
        raise ArgumentError.new("native matte output dimensions do not match the source image")
      end

      each_record do |mixed, selected|
        mixed_pixel = mixed.to_i32
        selected_pixel = selected.to_i32
        coverage = mask[:pixels][mixed_pixel].to_i32
        mixed_offset = mixed_pixel * 4
        selected_offset = selected_pixel * 4

        3.times do |channel|
          source_mixed = source[:pixels][mixed_offset + channel].to_i32
          source_selected = source[:pixels][selected_offset + channel].to_i32
          native_selected = output[:pixels][selected_offset + channel].to_i32
          delta = coverage * (native_selected - source_selected)
          rounded_delta = delta >= 0 ? (delta + 127) // 255 : -((-delta + 127) // 255)
          output[:pixels][mixed_offset + channel] = (source_mixed + rounded_delta).clamp(0, 255).to_u8
        end

        # Valid mixed pixels are opaque. Preserve the source alpha explicitly.
        output[:pixels][mixed_offset + 3] = source[:pixels][mixed_offset + 3]
      end
    end

    private def validate!(source : ML::PNG::Raster, mask : ML::PNG::Raster) : Nil
      width = source[:width]
      height = source[:height]
      pixel_count = width.to_i64 * height
      unless width > 0 && height > 0 && mask[:width] == width && mask[:height] == height &&
             source[:pixels].size.to_i64 == pixel_count * 4 && mask[:pixels].size.to_i64 == pixel_count
        raise ArgumentError.new("hair matte source and mask dimensions do not match")
      end

      previous = nil.as(UInt32?)
      each_record do |mixed, selected|
        if prior = previous
          raise ArgumentError.new("hair matte references must be sorted with unique mixed pixels") unless mixed > prior
        end
        previous = mixed

        if mixed.to_i64 >= pixel_count || selected.to_i64 >= pixel_count
          raise ArgumentError.new("hair matte reference pixel is out of bounds")
        end

        mixed_pixel = mixed.to_i32
        selected_pixel = selected.to_i32
        coverage = mask[:pixels][mixed_pixel]
        unless coverage.in?(1_u8..254_u8)
          raise ArgumentError.new("hair matte mixed pixels must have partial mask coverage")
        end
        unless mask[:pixels][selected_pixel] == 255_u8
          raise ArgumentError.new("hair matte references must point to fully selected pixels")
        end

        mixed_offset = mixed_pixel * 4
        selected_offset = selected_pixel * 4
        unless source[:pixels][mixed_offset + 3] == 255_u8 && source[:pixels][selected_offset + 3] == 255_u8
          raise ArgumentError.new("hair matte mixed and selected pixels must be opaque")
        end

        mixed_y, mixed_x = mixed_pixel.divmod(width)
        selected_y, selected_x = selected_pixel.divmod(width)
        unless (mixed_x - selected_x).abs <= MAX_DISTANCE && (mixed_y - selected_y).abs <= MAX_DISTANCE
          raise ArgumentError.new("hair matte reference must be within 32 pixels on each axis")
        end
      end
    end

    private def each_record(&block : UInt32, UInt32 ->) : Nil
      offset = 0
      while offset < @records.size
        mixed = IO::ByteFormat::LittleEndian.decode(UInt32, @records[offset, 4])
        selected = IO::ByteFormat::LittleEndian.decode(UInt32, @records[offset + 4, 4])
        yield mixed, selected
        offset += RECORD_BYTES
      end
    end
  end
end
